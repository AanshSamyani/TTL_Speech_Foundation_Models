import torch
from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    GenerationConfig,
)

from .base import ASRModelWrapper

# LoRA target modules per component for Whisper
_WHISPER_LORA_TARGETS = {
    "encoder": [
        "model.encoder.layers.*.self_attn.q_proj",
        "model.encoder.layers.*.self_attn.v_proj",
    ],
    "decoder": [
        "model.decoder.layers.*.self_attn.q_proj",
        "model.decoder.layers.*.self_attn.v_proj",
    ],
    "cross_attn": [
        "model.decoder.layers.*.encoder_attn.q_proj",
        "model.decoder.layers.*.encoder_attn.v_proj",
    ],
}


class WhisperWrapper(ASRModelWrapper):
    """Wrapper for OpenAI Whisper models via HuggingFace transformers."""

    def load_model(self, model_name: str, dtype: torch.dtype, device: str) -> None:
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_name,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(device)
        self.model.eval()
        self.device = device
        self.dtype = dtype
        self.pad_token_id = self.processor.tokenizer.pad_token_id
        self._model_name = model_name

    def transcribe(self, batch: dict, max_new_tokens: int = 256, language: str = "en") -> list[str]:
        input_features = batch["input_features"].to(self.device, dtype=self.dtype)
        gen_config = GenerationConfig.from_pretrained(self._model_name)
        gen_config.max_new_tokens = max_new_tokens
        gen_config.language = language
        gen_config.do_sample = False
        gen_config.num_beams = 1

        with torch.no_grad():
            generated_ids = self.model.generate(
                input_features=input_features,
                generation_config=gen_config,
            )
        texts = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
        return texts

    def compute_decoder_logits(
        self, batch: dict, labels: torch.Tensor
    ) -> torch.Tensor:
        input_features = batch["input_features"].to(self.device, dtype=self.dtype)
        labels = labels.to(self.device)

        # Whisper expects decoder_input_ids shifted right.
        # When labels are passed, the model shifts internally.
        # We pass labels and retrieve logits.
        outputs = self.model(
            input_features=input_features,
            labels=labels,
        )
        return outputs.logits  # [B, T, vocab]

    def get_lora_target_modules(self, component: str) -> list[str]:
        if component == "both":
            return (
                _WHISPER_LORA_TARGETS["encoder"]
                + _WHISPER_LORA_TARGETS["decoder"]
            )
        if component == "cross_attn":
            return (
                _WHISPER_LORA_TARGETS["decoder"]
                + _WHISPER_LORA_TARGETS["cross_attn"]
            )
        return _WHISPER_LORA_TARGETS[component]

    def get_base_model(self) -> torch.nn.Module:
        return self.model

    def tokenize_text(self, texts: list[str]) -> torch.Tensor:
        tokenized = self.processor.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        return tokenized["input_ids"]

    def preprocess_audio(
        self, audio_arrays: list, sample_rates: list[int]
    ) -> dict:
        inputs = self.processor(
            audio_arrays,
            sampling_rate=sample_rates[0],  # Whisper expects 16kHz
            return_tensors="pt",
            padding=True,
        )
        return {"input_features": inputs.input_features}

    def get_task_type(self) -> str:
        return "SEQ_2_SEQ_LM"
