import torch
import torch.nn as nn

from .base import ASRModelWrapper

_QWEN3_LORA_TARGETS = {
    "encoder": [
        "thinker.audio_tower.encoder.layers.*.self_attn.q_proj",
        "thinker.audio_tower.encoder.layers.*.self_attn.v_proj",
    ],
    "decoder": [
        "thinker.model.layers.*.self_attn.q_proj",
        "thinker.model.layers.*.self_attn.v_proj",
    ],
}


class Qwen3ASRWrapper(ASRModelWrapper):
    """Wrapper for Qwen3-ASR models (encoder-projector-LLM architecture).

    Requires the `qwen-asr` package: pip install qwen-asr
    """

    def load_model(self, model_name: str, dtype: torch.dtype, device: str) -> None:
        from qwen_asr import Qwen3ASRModel

        self.qwen_model = Qwen3ASRModel.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=device,
        )
        # The inner thinker is the actual nn.Module we wrap with LoRA
        self.model = self.qwen_model.model.thinker
        self.processor = self.qwen_model.processor
        self.tokenizer = self.qwen_model.tokenizer
        self.model.eval()
        self.device = device
        self.dtype = dtype
        self.pad_token_id = self.tokenizer.pad_token_id
        self._model_name = model_name

    def transcribe(self, batch: dict, max_new_tokens: int = 256, language: str = "en") -> list[str]:
        # qwen-asr provides a high-level transcribe API
        # For batch processing, we use the underlying model
        audio_arrays = batch["audio_arrays"]
        sample_rate = batch["sample_rate"]
        results = []
        for audio in audio_arrays:
            text = self.qwen_model.transcribe(audio, sr=sample_rate)
            results.append(text)
        return results

    def compute_decoder_logits(
        self, batch: dict, labels: torch.Tensor
    ) -> torch.Tensor:
        """Teacher-forced forward through the thinker model.

        For Qwen3-ASR, we need to:
        1. Process audio through the audio tower to get audio embeddings
        2. Build input_ids with audio placeholder tokens
        3. Forward through the LLM decoder with teacher-forced labels
        """
        audio_features = batch["audio_features"].to(self.device, dtype=self.dtype)
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        labels = labels.to(self.device)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            audio_features=audio_features,
            labels=labels,
        )
        return outputs.logits

    def get_lora_target_modules(self, component: str) -> list[str]:
        if component == "both":
            return (
                _QWEN3_LORA_TARGETS["encoder"]
                + _QWEN3_LORA_TARGETS["decoder"]
            )
        # cross_attn not applicable for Qwen3-ASR (no explicit cross-attention)
        if component == "cross_attn":
            return _QWEN3_LORA_TARGETS["decoder"]
        return _QWEN3_LORA_TARGETS[component]

    def get_base_model(self) -> nn.Module:
        return self.model

    def tokenize_text(self, texts: list[str]) -> torch.Tensor:
        tokenized = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        return tokenized["input_ids"]

    def preprocess_audio(
        self, audio_arrays: list, sample_rates: list[int]
    ) -> dict:
        """Preprocess audio for Qwen3-ASR.

        This builds the chat-template input with audio placeholders and
        processes the audio through the feature extractor.
        """
        processed = self.processor(
            audios=audio_arrays,
            sampling_rate=sample_rates[0],
            return_tensors="pt",
            padding=True,
        )
        return {
            "audio_features": processed.get("audio_features", processed.get("input_features")),
            "input_ids": processed["input_ids"],
            "attention_mask": processed["attention_mask"],
            "audio_arrays": audio_arrays,
            "sample_rate": sample_rates[0],
        }

    def get_task_type(self) -> str:
        return "CAUSAL_LM"
