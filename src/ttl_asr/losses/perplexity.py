"""Decoder perplexity on pseudo-labels — the primary TTL loss for ASR.

This is the ASR analog of TLM's input perplexity minimization (Eq. 7):
    min_{delta_theta} S(x) * PPL(y_hat; audio, theta + delta_theta)

where y_hat is the pseudo-label (base model's own greedy transcription).
"""

import torch
import torch.nn.functional as F


@torch.no_grad()
def compute_per_sample_ce(
    logits: torch.Tensor,
    labels: torch.Tensor,
    pad_token_id: int,
) -> torch.Tensor:
    """Compute per-sample mean cross-entropy (= log-perplexity).

    Used for sample scoring/selection with the base model (no gradients).

    Args:
        logits: [B, T, V] decoder logits from teacher-forced forward pass
        labels: [B, T] token ids
        pad_token_id: padding token id to mask

    Returns:
        per_sample_ce: [B] mean CE per sample (higher = harder = more informative)
    """
    # Shift: predict token t from position t-1
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    B, T, V = shift_logits.shape

    # Per-token CE
    ce_per_token = F.cross_entropy(
        shift_logits.view(B * T, V),
        shift_labels.view(B * T),
        reduction="none",
        ignore_index=pad_token_id,
    ).view(B, T)

    # Mask padding
    mask = (shift_labels != pad_token_id).float()
    per_sample_ce = (ce_per_token * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)

    return per_sample_ce


def compute_ttl_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    sample_weights: torch.Tensor,
    pad_token_id: int,
) -> torch.Tensor:
    """Weighted cross-entropy of adapted model on pseudo-labels.

    This IS the training loss — gradients flow through this.

    Args:
        logits: [B, T, V] decoder logits from adapted model (LoRA enabled)
        labels: [B, T] pseudo-label token ids
        sample_weights: [B] weights from SampleSelector (0 for filtered samples)
        pad_token_id: padding token id

    Returns:
        loss: scalar, weighted mean CE
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    B, T, V = shift_logits.shape

    ce_per_token = F.cross_entropy(
        shift_logits.view(B * T, V),
        shift_labels.view(B * T),
        reduction="none",
        ignore_index=pad_token_id,
    ).view(B, T)

    mask = (shift_labels != pad_token_id).float()
    per_sample_ce = (ce_per_token * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)

    # Weight by sample selection coefficients
    active = sample_weights > 0
    if active.sum() == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)

    loss = (sample_weights[active] * per_sample_ce[active]).sum() / active.sum()
    return loss
