"""Cross-gradient inner product computation.

Verifies the TLM theoretical assumption for ASR:
    <grad_pseudo, grad_true> >= 0

If this holds for most samples, then minimizing decoder perplexity on
pseudo-labels (self-supervised) also improves perplexity on ground-truth
transcriptions (supervised), justifying the TTL approach.
"""

import torch
import torch.nn.functional as F
from tqdm import tqdm


def compute_cross_gradient_inner_product(
    model_wrapper,
    batch: dict,
    pseudo_labels: torch.Tensor,
    true_labels: torch.Tensor,
    trainable_params: list,
) -> dict:
    """Compute inner product of gradients w.r.t. pseudo vs true labels.

    Args:
        model_wrapper: ASR model wrapper
        batch: preprocessed audio batch
        pseudo_labels: [B, T1] model's own greedy transcription tokens
        true_labels: [B, T2] ground-truth transcription tokens
        trainable_params: list of LoRA parameters

    Returns:
        dict with per-sample inner products and statistics
    """
    device = model_wrapper.device
    pad_id = model_wrapper.pad_token_id
    results = []

    B = pseudo_labels.shape[0]

    for i in range(B):
        # Single-sample batches for per-sample gradients
        single_batch = _slice_batch(batch, i)
        pl = pseudo_labels[i : i + 1].to(device)
        tl = true_labels[i : i + 1].to(device)

        # Gradient on pseudo-label
        grad_pseudo = _compute_grad(model_wrapper, single_batch, pl, pad_id, trainable_params)

        # Gradient on true label
        grad_true = _compute_grad(model_wrapper, single_batch, tl, pad_id, trainable_params)

        # Inner product
        inner = sum(
            (gp * gt).sum().item() for gp, gt in zip(grad_pseudo, grad_true)
        )

        # Norms for cosine similarity
        norm_pseudo = sum((gp ** 2).sum().item() for gp in grad_pseudo) ** 0.5
        norm_true = sum((gt ** 2).sum().item() for gt in grad_true) ** 0.5

        cosine = inner / max(norm_pseudo * norm_true, 1e-8)

        results.append({
            "inner_product": inner,
            "cosine_similarity": cosine,
            "norm_pseudo": norm_pseudo,
            "norm_true": norm_true,
            "is_non_negative": inner >= 0,
        })

    num_non_negative = sum(1 for r in results if r["is_non_negative"])
    return {
        "per_sample": results,
        "frac_non_negative": num_non_negative / max(len(results), 1),
        "mean_inner_product": sum(r["inner_product"] for r in results) / max(len(results), 1),
        "mean_cosine": sum(r["cosine_similarity"] for r in results) / max(len(results), 1),
    }


def _compute_grad(model_wrapper, batch, labels, pad_id, trainable_params):
    """Compute gradient of CE loss w.r.t. trainable params."""
    for p in trainable_params:
        if p.grad is not None:
            p.grad.zero_()

    logits = model_wrapper.compute_decoder_logits(batch, labels)

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    B, T, V = shift_logits.shape

    ce = F.cross_entropy(
        shift_logits.view(B * T, V),
        shift_labels.view(B * T),
        reduction="mean",
        ignore_index=pad_id,
    )
    ce.backward()

    grads = [p.grad.detach().clone() for p in trainable_params if p.grad is not None]
    return grads


def _slice_batch(batch: dict, idx: int) -> dict:
    """Extract single sample from a batch dict."""
    sliced = {}
    for k, v in batch.items():
        if hasattr(v, "__getitem__") and hasattr(v, "shape"):
            sliced[k] = v[idx : idx + 1]
        elif isinstance(v, list):
            sliced[k] = [v[idx]]
        else:
            sliced[k] = v
    return sliced
