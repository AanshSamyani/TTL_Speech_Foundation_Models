"""Dataset loading and preprocessing for TTL-ASR experiments.

Loads audio datasets from HuggingFace and wraps them into a torch Dataset
that yields dicts with 'audio', 'sample_rate', 'text'.
"""

import torch
from torch.utils.data import Dataset
from datasets import load_dataset, Audio
import numpy as np

from .noise import add_noise


# Map short names to HuggingFace dataset configs
DATASET_CONFIGS = {
    "librispeech_test_clean": {
        "path": "librispeech_asr",
        "split": "test.clean",
        "name": "all",
    },
    "librispeech_test_other": {
        "path": "librispeech_asr",
        "split": "test.other",
        "name": "all",
    },
    "tedlium": {
        "path": "LIUM/tedlium",
        "split": "test",
        "name": "release3",
    },
    "common_voice_en": {
        "path": "mozilla-foundation/common_voice_17_0",
        "split": "test",
        "name": "en",
    },
    "fleurs_de": {
        "path": "google/fleurs",
        "split": "test",
        "name": "de_de",
    },
    "fleurs_fr": {
        "path": "google/fleurs",
        "split": "test",
        "name": "fr_fr",
    },
    "fleurs_zh": {
        "path": "google/fleurs",
        "split": "test",
        "name": "cmn_hans_cn",
    },
}


class ASRDataset(Dataset):
    """Wraps a HuggingFace audio dataset for TTL experiments."""

    def __init__(
        self,
        dataset_name: str = "librispeech_test_other",
        noise_type: str = "none",
        noise_snr: float = 10.0,
        max_samples: int = -1,
        target_sr: int = 16000,
    ):
        self.noise_type = noise_type
        self.noise_snr = noise_snr
        self.target_sr = target_sr

        if dataset_name in DATASET_CONFIGS:
            cfg = DATASET_CONFIGS[dataset_name]
            raw = load_dataset(
                cfg["path"],
                name=cfg.get("name"),
                split=cfg["split"],
                trust_remote_code=True,
            )
        else:
            # Allow arbitrary HuggingFace dataset paths
            # Format: "path::split" or "path::name::split"
            parts = dataset_name.split("::")
            if len(parts) == 2:
                raw = load_dataset(parts[0], split=parts[1], trust_remote_code=True)
            elif len(parts) == 3:
                raw = load_dataset(parts[0], name=parts[1], split=parts[2], trust_remote_code=True)
            else:
                raise ValueError(f"Unknown dataset: {dataset_name}")

        # Resample to target sample rate
        raw = raw.cast_column("audio", Audio(sampling_rate=target_sr))

        if max_samples > 0:
            raw = raw.select(range(min(max_samples, len(raw))))

        self.data = raw

        # Determine the text column name
        if "text" in raw.column_names:
            self.text_col = "text"
        elif "sentence" in raw.column_names:
            self.text_col = "sentence"
        elif "transcription" in raw.column_names:
            self.text_col = "transcription"
        else:
            raise ValueError(f"Cannot find text column in {raw.column_names}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        audio_array = np.array(item["audio"]["array"], dtype=np.float32)
        sample_rate = item["audio"]["sampling_rate"]
        text = item[self.text_col]

        # Apply noise if configured
        if self.noise_type != "none":
            audio_array = add_noise(audio_array, self.noise_type, self.noise_snr)

        return {
            "audio": audio_array,
            "sample_rate": sample_rate,
            "text": text,
        }


def build_collate_fn(model_wrapper):
    """Build a collate function that preprocesses audio for the given model.

    Returns a function that takes a list of dataset items and returns a
    model-ready batch dict (with 'input_features' etc.).
    """
    def collate_fn(items: list[dict]) -> dict:
        audio_arrays = [item["audio"] for item in items]
        sample_rates = [item["sample_rate"] for item in items]
        texts = [item["text"] for item in items]

        batch = model_wrapper.preprocess_audio(audio_arrays, sample_rates)
        batch["texts"] = texts
        return batch

    return collate_fn
