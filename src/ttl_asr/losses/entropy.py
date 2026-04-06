"""Entropy minimization loss — SUTA/DSUTA-style baseline.

Minimizes the entropy of decoder output distributions:
    H = -sum_v p(v) log p(v)

This is the standard TTA approach for ASR (used in DSUTA, E-BATS).
We include it as a baseline to compare against perplexity-based TTL.
"""

import torch
import torch.nn.functional as F


def compute_entropy_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    pad_token_id: int,
) -> torch.Tensor:
    """Minimize entropy of decoder predictions.

    Args:
        logits: [B, T, V] decoder logits
        labels: [B, T] token ids (used only for padding mask)
        pad_token_id: padding token id

    Returns:
        loss: scalar mean entropy
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    probs = F.softmax(shift_logits, dim=-1)
    log_probs = F.log_softmax(shift_logits, dim=-1)

    # Per-token entropy: H = -sum p log p
    entropy = -(probs * log_probs).sum(dim=-1)  # [B, T]

    mask = (shift_labels != pad_token_id).float()
    loss = (entropy * mask).sum() / mask.sum().clamp(min=1)
    return loss
