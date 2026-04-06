"""Verify the cross-gradient inner product hypothesis for ASR.

Tests whether <grad_pseudo, grad_true> >= 0 holds for ASR models,
validating that minimizing decoder perplexity on pseudo-labels also
improves perplexity on ground-truth transcriptions.

Usage:
    python scripts/compute_cross_gradient.py --config configs/whisper_offline.yaml --gpu 0 --max_samples 200
"""

import os
import sys
import json
import argparse

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ttl_asr.config.schema import TTLConfig
from src.ttl_asr.models import build_model
from src.ttl_asr.lora.manager import LoRAManager
from src.ttl_asr.data.loader import ASRDataset, build_collate_fn
from src.ttl_asr.utils.gradient import compute_cross_gradient_inner_product


def main():
    parser = argparse.ArgumentParser(description="Cross-gradient verification for ASR TTL")
    parser.add_argument("--config", type=str, default="configs/whisper_offline.yaml")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index (0-3)")
    parser.add_argument("--max_samples", type=int, default=200, help="Number of samples to test")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    yaml_cfg = OmegaConf.load(args.config)
    config = TTLConfig(**OmegaConf.to_container(yaml_cfg, resolve=True))
    config.max_samples = args.max_samples

    print(f"Cross-gradient verification for {config.model_name}")
    print(f"Dataset: {config.dataset}, samples: {config.max_samples}")

    # Load model and inject LoRA
    model = build_model(config)
    lora_manager = LoRAManager(config)
    peft_model = lora_manager.inject_lora(model.get_base_model())
    model.model = peft_model

    lora_manager.enable_lora()
    trainable_params = lora_manager.get_trainable_params()

    # Load dataset (need ground truth for this experiment)
    dataset = ASRDataset(
        dataset_name=config.dataset,
        noise_type=config.noise_type,
        noise_snr=config.noise_snr,
        max_samples=config.max_samples,
    )
    collate_fn = build_collate_fn(model)

    # Process sample by sample for clean gradient computation
    all_results = []
    for i in tqdm(range(len(dataset)), desc="Computing cross-gradients"):
        item = dataset[i]
        batch = collate_fn([item])

        # Generate pseudo-label
        with torch.no_grad():
            pseudo_text = model.transcribe(
                batch, max_new_tokens=config.max_new_tokens, language=config.language
            )
        pseudo_labels = model.tokenize_text(pseudo_text).to(config.device)
        true_labels = model.tokenize_text([item["text"]]).to(config.device)

        result = compute_cross_gradient_inner_product(
            model, batch, pseudo_labels, true_labels, trainable_params
        )
        all_results.append(result["per_sample"][0])

        if (i + 1) % 50 == 0:
            frac = sum(1 for r in all_results if r["is_non_negative"]) / len(all_results)
            print(f"  [{i+1}/{len(dataset)}] Non-negative fraction: {frac:.4f}")

    # Summary
    frac_non_neg = sum(1 for r in all_results if r["is_non_negative"]) / len(all_results)
    mean_cosine = sum(r["cosine_similarity"] for r in all_results) / len(all_results)
    mean_inner = sum(r["inner_product"] for r in all_results) / len(all_results)

    print(f"\n{'='*60}")
    print(f"Cross-gradient verification results")
    print(f"{'='*60}")
    print(f"  Samples tested: {len(all_results)}")
    print(f"  Non-negative inner product: {frac_non_neg:.4f} ({frac_non_neg*100:.1f}%)")
    print(f"  Mean cosine similarity: {mean_cosine:.4f}")
    print(f"  Mean inner product: {mean_inner:.6f}")
    print(f"  (TLM paper reports 98.75% for LLMs)")

    # Save
    output_path = args.output or os.path.join(
        config.output_dir,
        f"cross_gradient_{config.model_type}_{config.dataset}.json",
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    output = {
        "config": {
            "model_name": config.model_name,
            "dataset": config.dataset,
            "noise_type": config.noise_type,
            "num_samples": len(all_results),
            "lora_target": config.lora_target,
            "lora_rank": config.lora_rank,
        },
        "summary": {
            "frac_non_negative": frac_non_neg,
            "mean_cosine_similarity": mean_cosine,
            "mean_inner_product": mean_inner,
        },
        "per_sample": all_results,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
