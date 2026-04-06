"""SUTA: Source-free Single-utterance Test-time Adaptation for ASR.

Lin et al., INTERSPEECH 2022. https://arxiv.org/abs/2203.14222
DSUTA (continual variant): Lin et al., EMNLP 2024.

Adapts LayerNorm params using entropy minimization + diversity
regularization over N steps per utterance. Uses temperature-scaled
logits (T=2.5).

Key differences from TLM:
  - Updates LayerNorm params (not LoRA)
  - Entropy + diversity loss (not perplexity on pseudo-labels)
  - No sample selection/weighting
  - Multi-step per utterance (N=10), episodic reset
  - Temperature scaling (T=2.5)
"""

import torch
import torch.nn.functional as F

from .base import BaseTTA


class SUTATTA(BaseTTA):
    """SUTA test-time adaptation for ASR."""

    def __init__(self, model_wrapper, config):
        super().__init__(model_wrapper, config)
        self.lr = getattr(config, "suta_lr", 1e-4)
        self.num_steps = getattr(config, "suta_steps", 10)
        self.temperature = getattr(config, "suta_temperature", 2.5)
        self.em_coef = getattr(config, "suta_em_coef", 0.9)
        self.div_coef = getattr(config, "suta_div_coef", 0.1)
        self.episodic = getattr(config, "suta_episodic", True)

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

        # Step 1: Generate pseudo-labels for teacher forcing
        with torch.no_grad():
            pseudo_texts = self.model.transcribe(
                batch,
                max_new_tokens=self.config.max_new_tokens,
                language=self.config.language,
            )
        pseudo_labels = self.model.tokenize_text(pseudo_texts).to(self.device)

        # Step 2: N adaptation steps on the same batch
        for step in range(self.num_steps):
            logits = self.model.compute_decoder_logits(batch, pseudo_labels)
            loss = _suta_loss(
                logits,
                pseudo_labels,
                self.model.pad_token_id,
                temperature=self.temperature,
                em_coef=self.em_coef,
                div_coef=self.div_coef,
            )

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        # Step 3: Final inference with adapted model
        with torch.no_grad():
            predictions = self.model.transcribe(
                batch,
                max_new_tokens=self.config.max_new_tokens,
                language=self.config.language,
            )

        return predictions


def _suta_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    pad_token_id: int,
    temperature: float = 2.5,
    em_coef: float = 0.9,
    div_coef: float = 0.1,
) -> torch.Tensor:
    """SUTA combined loss: entropy minimization + diversity regularization.

    L = em_coef * L_entropy + div_coef * L_diversity

    Diversity loss prevents collapse by maximizing entropy of the marginal
    class distribution (mean prediction across time). This is used instead
    of MCC which is O(V^2) and prohibitive for large ASR vocabularies.
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    mask = (shift_labels != pad_token_id).float()

    # Temperature-scaled logits
    scaled = shift_logits / temperature

    # --- Entropy minimization (L_em) ---
    probs = F.softmax(scaled, dim=-1)
    log_probs = F.log_softmax(scaled, dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1)  # [B, T]
    l_entropy = (entropy * mask).sum() / mask.sum().clamp(min=1)

    loss = em_coef * l_entropy

    # --- Diversity loss (L_div): maximize marginal entropy ---
    if div_coef > 0:
        # Average prediction across non-padding timesteps
        # mask: [B, T], probs: [B, T, V]
        masked_probs = probs * mask.unsqueeze(-1)  # zero out padding
        marginal = masked_probs.sum(dim=(0, 1)) / mask.sum().clamp(min=1)  # [V]
        marginal = marginal.clamp(min=1e-8)
        l_div = (marginal * torch.log(marginal)).sum()  # negative = maximize H
        loss += div_coef * l_div

    return loss
