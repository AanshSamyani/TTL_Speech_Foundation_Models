from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class ASRModelWrapper(ABC):
    """Abstract base class wrapping any ASR model for TTL."""

    model: nn.Module
    pad_token_id: int

    @abstractmethod
    def load_model(self, model_name: str, dtype: torch.dtype, device: str) -> None:
        """Load the pretrained model and processor."""

    @abstractmethod
    def transcribe(self, batch: dict, **kwargs) -> list[str]:
        """Greedy-decode transcriptions from preprocessed audio batch."""

    @abstractmethod
    def compute_decoder_logits(
        self, batch: dict, labels: torch.Tensor
    ) -> torch.Tensor:
        """Teacher-forced forward pass returning decoder logits.

        Args:
            batch: preprocessed audio features (from preprocess_audio)
            labels: token ids for teacher forcing [B, T_text]

        Returns:
            logits: [B, T_text, vocab_size]
        """

    @abstractmethod
    def get_lora_target_modules(self, component: str) -> list[str]:
        """Return module name patterns for LoRA injection.

        Args:
            component: 'encoder', 'decoder', 'both', or 'cross_attn'
        """

    @abstractmethod
    def get_base_model(self) -> nn.Module:
        """Return the underlying nn.Module for PEFT wrapping."""

    @abstractmethod
    def tokenize_text(self, texts: list[str]) -> torch.Tensor:
        """Tokenize text strings into token ids for teacher forcing."""

    @abstractmethod
    def preprocess_audio(
        self, audio_arrays: list, sample_rates: list[int]
    ) -> dict:
        """Preprocess raw audio arrays into model-ready input dict."""

    @abstractmethod
    def get_task_type(self) -> str:
        """Return PEFT task type string: 'SEQ_2_SEQ_LM' or 'CAUSAL_LM'."""
