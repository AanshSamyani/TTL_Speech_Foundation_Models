"""WER/CER evaluation metrics."""

import re
import jiwer


class TextNormalizer:
    """Simple text normalizer for WER evaluation."""

    def __call__(self, text: str) -> str:
        text = text.lower()
        # Remove punctuation
        text = re.sub(r"[^\w\s']", "", text)
        # Collapse whitespace
        text = re.sub(r"\s+", " ", text).strip()
        return text


def compute_wer(
    predictions: list[str],
    references: list[str],
    normalize: bool = True,
) -> dict:
    """Compute Word Error Rate and related metrics.

    Args:
        predictions: list of predicted transcriptions
        references: list of ground-truth transcriptions
        normalize: whether to apply text normalization

    Returns:
        dict with 'wer', 'cer', 'num_samples', 'per_sample_wer'
    """
    normalizer = TextNormalizer()

    if normalize:
        preds = [normalizer(p) for p in predictions]
        refs = [normalizer(r) for r in references]
    else:
        preds = predictions
        refs = references

    # Filter empty references
    valid = [(p, r) for p, r in zip(preds, refs) if len(r.strip()) > 0]
    if not valid:
        return {"wer": 0.0, "cer": 0.0, "num_samples": 0, "per_sample_wer": []}

    preds, refs = zip(*valid)
    preds, refs = list(preds), list(refs)

    # Corpus-level WER
    wer = jiwer.wer(refs, preds)
    cer = jiwer.cer(refs, preds)

    # Per-sample WER
    per_sample = []
    for p, r in zip(preds, refs):
        if len(r.strip()) > 0:
            per_sample.append(jiwer.wer(r, p))
        else:
            per_sample.append(0.0)

    return {
        "wer": wer,
        "cer": cer,
        "num_samples": len(preds),
        "per_sample_wer": per_sample,
    }
