"""Base class for TTA baselines.

All TTA methods share a common interface:
  1. configure_model() — freeze most params, unfreeze the adaptation targets
  2. adapt_and_predict(batch) — adapt on a single batch/utterance, return predictions
  3. reset() — restore model to pretrained weights (episodic reset)
"""

import copy
from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from ..models.base import ASRModelWrapper


class BaseTTA(ABC):
    """Abstract base for test-time adaptation methods."""

    def __init__(self, model_wrapper: ASRModelWrapper, config):
        self.model = model_wrapper
        self.config = config
        self.device = config.device

        # Save a copy of initial parameters for episodic reset
        self._initial_state = copy.deepcopy(
            model_wrapper.get_base_model().state_dict()
        )

    @abstractmethod
    def configure_model(self) -> None:
        """Set model to adaptation mode: freeze most params, unfreeze targets."""

    @abstractmethod
    def adapt_and_predict(self, batch: dict) -> list[str]:
        """Adapt on a single batch and return transcriptions.

        For episodic methods, this adapts on the batch, predicts, then resets.
        """

    def reset(self) -> None:
        """Restore model to pretrained weights."""
        self.model.get_base_model().load_state_dict(self._initial_state)

    def collect_layernorm_params(self, model: nn.Module) -> list[nn.Parameter]:
        """Collect LayerNorm affine parameters (Tent/SUTA/SGEM standard)."""
        params = []
        for m in model.modules():
            if isinstance(m, nn.LayerNorm):
                for p in m.parameters():
                    p.requires_grad = True
                    params.append(p)
        return params

    def freeze_all(self, model: nn.Module) -> None:
        """Freeze all parameters."""
        for p in model.parameters():
            p.requires_grad = False

    def run(self, dataset, collate_fn) -> dict:
        """Run TTA on entire dataset and return predictions + references."""
        from torch.utils.data import DataLoader
        from tqdm import tqdm

        self.configure_model()

        loader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0,
        )

        all_predictions = []
        all_references = []

        for batch in tqdm(loader, desc=f"{self.__class__.__name__}"):
            predictions = self.adapt_and_predict(batch)
            all_predictions.extend(predictions)
            all_references.extend(batch["texts"])

        references = [dataset[i]["text"] for i in range(len(dataset))]

        return {
            "predictions": all_predictions,
            "references": references,
        }
