"""Tent: Fully Test-Time Adaptation by Entropy Minimization.

Wang et al., ICLR 2021. https://arxiv.org/abs/2006.10726

Adapts LayerNorm affine parameters by minimizing the Shannon entropy
of decoder predictions. Single gradient step per batch.

Key differences from TLM:
  - Updates LayerNorm params (not LoRA)
  - Shannon entropy loss (not perplexity on pseudo-labels)
  - No sample selection/weighting
  - 1 step per batch (no epoch-level training)
"""

import torch
import torch.nn.functional as F

from .base import BaseTTA


class TentTTA(BaseTTA):
    """Tent test-time adaptation for ASR."""

    def __init__(self, model_wrapper, config):
        super().__init__(model_wrapper, config)
        self.lr = getattr(config, "tent_lr", 1e-3)
        self.episodic = getattr(config, "tent_episodic", True)

    def configure_model(self) -> None:
        model = self.model.get_base_model()
        model.train()
        self.freeze_all(model)
        self.params = self.collect_layernorm_params(model)
        self.optimizer = torch.optim.Adam(self.params, lr=self.lr)

    def adapt_and_predict(self, batch: dict) -> list[str]:
        if self.episodic:
            self.reset()
            self.configure_model()

        # Step 1: Generate pseudo-labels with current model (no grad)
        with torch.no_grad():
            pseudo_texts = self.model.transcribe(
                batch,
                max_new_tokens=self.config.max_new_tokens,
                language=self.config.language,
            )
        pseudo_labels = self.model.tokenize_text(pseudo_texts).to(self.device)

        # Step 2: Teacher-forced forward pass -> entropy loss -> 1 gradient step
        logits = self.model.compute_decoder_logits(batch, pseudo_labels)
        loss = _entropy_loss(logits, pseudo_labels, self.model.pad_token_id)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Step 3: Re-decode with adapted model
        with torch.no_grad():
            predictions = self.model.transcribe(
                batch,
                max_new_tokens=self.config.max_new_tokens,
                language=self.config.language,
            )

        return predictions


def _entropy_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    pad_token_id: int,
) -> torch.Tensor:
    """Shannon entropy of decoder output distribution (no temperature)."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    probs = F.softmax(shift_logits, dim=-1)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1)  # [B, T]

    mask = (shift_labels != pad_token_id).float()
    return (entropy * mask).sum() / mask.sum().clamp(min=1)
