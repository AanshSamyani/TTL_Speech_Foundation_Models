"""Consistency regularization loss.

Enforces that predictions on original and augmented audio are similar
via KL divergence. The idea: if the model is robust to noise/perturbation,
its predictions should be consistent across augmented versions.
"""

import torch
import torch.nn.functional as F


def compute_consistency_loss(
    logits_original: torch.Tensor,
    logits_augmented: torch.Tensor,
    labels: torch.Tensor,
    pad_token_id: int,
) -> torch.Tensor:
    """KL divergence between original and augmented audio predictions.

    Args:
        logits_original: [B, T, V] from original audio
        logits_augmented: [B, T, V] from augmented audio
        labels: [B, T] for padding mask
        pad_token_id: padding token id

    Returns:
        loss: scalar KL divergence
    """
    shift_orig = logits_original[:, :-1, :].contiguous()
    shift_aug = logits_augmented[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    # KL(augmented || original) — original is the "target" distribution
    log_probs_aug = F.log_softmax(shift_aug, dim=-1)
    probs_orig = F.softmax(shift_orig.detach(), dim=-1)

    kl = F.kl_div(log_probs_aug, probs_orig, reduction="none").sum(dim=-1)  # [B, T]

    mask = (shift_labels != pad_token_id).float()
    loss = (kl * mask).sum() / mask.sum().clamp(min=1)
    return loss
