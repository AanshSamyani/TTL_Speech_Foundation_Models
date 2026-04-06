"""Sample selection and weighting for TTL.

Implements TLM Equation 6:
    S(x) = lambda * exp(CE(x) - threshold) * I[CE(x) > threshold]

High-perplexity samples are selected and given exponentially higher weight.
Low-perplexity samples are filtered out (weight=0), reducing compute.
"""

import torch


class SampleSelector:
    """Perplexity-based sample selection and weighting."""

    def __init__(self, threshold: float = 3.0, lam: float = 0.1):
        """
        Args:
            threshold: CE threshold. Samples with CE > threshold are selected.
                       In the TLM paper, P0 = e^threshold ≈ 20.09 for threshold=3.
                       ASR may need different values — calibrate empirically.
            lam: Scaling factor for exponential weights.
        """
        self.threshold = threshold
        self.lam = lam

    def compute_weights(self, per_sample_ce: torch.Tensor) -> torch.Tensor:
        """Compute sample weights from per-sample cross-entropy.

        Args:
            per_sample_ce: [B] mean CE per sample (from base model).

        Returns:
            weights: [B] tensor. Zero for filtered samples, exponentially
                     increasing for high-CE samples.
        """
        mask = (per_sample_ce > self.threshold).float()
        weights = self.lam * torch.exp(per_sample_ce - self.threshold) * mask
        return weights

    def get_stats(self, per_sample_ce: torch.Tensor) -> dict:
        """Return selection statistics for logging."""
        mask = per_sample_ce > self.threshold
        return {
            "num_selected": mask.sum().item(),
            "num_total": len(per_sample_ce),
            "frac_selected": mask.float().mean().item(),
            "mean_ce": per_sample_ce.mean().item(),
            "mean_ce_selected": per_sample_ce[mask].mean().item() if mask.any() else 0.0,
            "threshold": self.threshold,
        }
