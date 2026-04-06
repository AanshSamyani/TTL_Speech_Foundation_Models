"""SGEM: Sequential-level Generalized Entropy Minimization for TTA.

Kim et al., INTERSPEECH 2023. https://arxiv.org/abs/2306.01981

Adapts LayerNorm params using Renyi entropy + negative sampling loss
over N steps per utterance, with temperature-scaled logits.

Key differences from TLM:
  - Updates LayerNorm params (not LoRA)
  - Renyi entropy (not perplexity on pseudo-labels)
  - Negative sampling loss as anti-collapse regularizer
  - Multi-step per utterance (N=10), episodic reset
  - Temperature scaling (T=2.5)
"""

import torch
import torch.nn.functional as F

from .base import BaseTTA


class SGEMTTA(BaseTTA):
    """SGEM test-time adaptation for ASR."""

    def __init__(self, model_wrapper, config):
        super().__init__(model_wrapper, config)
        self.lr = getattr(config, "sgem_lr", 4e-5)
        self.lr_min = getattr(config, "sgem_lr_min", 2e-5)
        self.num_steps = getattr(config, "sgem_steps", 10)
        self.temperature = getattr(config, "sgem_temperature", 2.5)
        self.renyi_alpha = getattr(config, "sgem_renyi_alpha", 1.25)
        self.ns_lambda = getattr(config, "sgem_ns_lambda", 1.0)
        self.ns_tau_factor = getattr(config, "sgem_ns_tau_factor", 0.4)
        self.episodic = getattr(config, "sgem_episodic", True)

    def configure_model(self) -> None:
        model = self.model.get_base_model()
        model.train()
        self.freeze_all(model)
        self.params = self.collect_layernorm_params(model)
        self.optimizer = torch.optim.Adam(self.params, lr=self.lr)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.num_steps, eta_min=self.lr_min
        )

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

        # Step 2: N adaptation steps
        for step in range(self.num_steps):
            logits = self.model.compute_decoder_logits(batch, pseudo_labels)
            loss = _sgem_loss(
                logits,
                pseudo_labels,
                self.model.pad_token_id,
                temperature=self.temperature,
                renyi_alpha=self.renyi_alpha,
                ns_lambda=self.ns_lambda,
                ns_tau_factor=self.ns_tau_factor,
            )

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

        # Step 3: Final inference with adapted model
        with torch.no_grad():
            predictions = self.model.transcribe(
                batch,
                max_new_tokens=self.config.max_new_tokens,
                language=self.config.language,
            )

        return predictions


def _renyi_entropy(
    logits: torch.Tensor,
    mask: torch.Tensor,
    alpha: float = 1.25,
) -> torch.Tensor:
    """Renyi entropy of order alpha.

    H_alpha = 1/(1-alpha) * log(sum p^alpha)

    When alpha -> 1, reduces to Shannon entropy.
    alpha > 1 places more weight on dominant class probability.
    """
    if abs(alpha - 1.0) < 1e-6:
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1)
    else:
        probs = F.softmax(logits, dim=-1)
        # sum of p^alpha per timestep
        p_alpha = probs.pow(alpha).sum(dim=-1)  # [B, T]
        entropy = torch.log(p_alpha.clamp(min=1e-8)) / (1 - alpha)

    return (entropy * mask).sum() / mask.sum().clamp(min=1)


def _negative_sampling_loss(
    logits: torch.Tensor,
    mask: torch.Tensor,
    temperature: float = 2.5,
    tau_factor: float = 0.4,
) -> torch.Tensor:
    """Negative sampling loss: penalize probability assigned to unlikely classes.

    L_NS = -log(1 - sum_{j: p'_j < tau} p_j)

    where p is tempered, p' is raw (for thresholding).
    """
    V = logits.shape[-1]
    tau = tau_factor / V

    probs_tempered = F.softmax(logits / temperature, dim=-1)
    probs_raw = F.softmax(logits, dim=-1).detach()  # no-grad for mask

    # Negative mask: classes with low raw probability
    neg_mask = (probs_raw < tau).float()

    # Sum of tempered probabilities on negative classes
    neg_prob_sum = (neg_mask * probs_tempered).sum(dim=-1)  # [B, T]

    # Clamp to avoid log(0)
    loss_per_step = -torch.log((1 - neg_prob_sum).clamp(min=1e-7))

    return (loss_per_step * mask).sum() / mask.sum().clamp(min=1)


def _sgem_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    pad_token_id: int,
    temperature: float = 2.5,
    renyi_alpha: float = 1.25,
    ns_lambda: float = 1.0,
    ns_tau_factor: float = 0.4,
) -> torch.Tensor:
    """SGEM total loss: Renyi entropy + lambda * negative sampling."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    mask = (shift_labels != pad_token_id).float()

    # Temperature-scaled logits for Renyi entropy
    scaled = shift_logits / temperature

    l_gem = _renyi_entropy(scaled, mask, alpha=renyi_alpha)
    l_ns = _negative_sampling_loss(shift_logits, mask, temperature, ns_tau_factor)

    return l_gem + ns_lambda * l_ns
