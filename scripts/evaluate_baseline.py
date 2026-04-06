"""Evaluate base ASR model without any TTL adaptation.

Usage:
    python scripts/evaluate_baseline.py --config configs/whisper_offline.yaml --gpu 0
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
from src.ttl_asr.data.loader import ASRDataset, build_collate_fn
from src.ttl_asr.evaluation.metrics import compute_wer


def main():
    parser = argparse.ArgumentParser(description="Evaluate baseline ASR model (no TTL)")
    parser.add_argument("--config", type=str, default="configs/whisper_offline.yaml")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index (0-3)")
    parser.add_argument("--dataset", type=str, default=None, help="Override dataset name")
    parser.add_argument("--noise_type", type=str, default=None, help="Override noise type")
    parser.add_argument("--noise_snr", type=float, default=None, help="Override noise SNR")
    parser.add_argument("--max_samples", type=int, default=None, help="Override max samples")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    # GPU selection
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    # Load config
    yaml_cfg = OmegaConf.load(args.config)
    config = TTLConfig(**OmegaConf.to_container(yaml_cfg, resolve=True))

    # Apply CLI overrides
    if args.dataset is not None:
        config.dataset = args.dataset
    if args.noise_type is not None:
        config.noise_type = args.noise_type
    if args.noise_snr is not None:
        config.noise_snr = args.noise_snr
    if args.max_samples is not None:
        config.max_samples = args.max_samples

    print(f"Model: {config.model_name}")
    print(f"Dataset: {config.dataset}")
    print(f"Noise: {config.noise_type} (SNR={config.noise_snr})")
    print(f"GPU: {args.gpu}")

    # Load model
    model = build_model(config)

    # Load dataset
    dataset = ASRDataset(
        dataset_name=config.dataset,
        noise_type=config.noise_type,
        noise_snr=config.noise_snr,
        max_samples=config.max_samples,
    )
    print(f"Dataset size: {len(dataset)} samples")

    collate_fn = build_collate_fn(model)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    # Transcribe
    all_predictions = []
    all_references = []
    for batch in tqdm(loader, desc="Transcribing"):
        with torch.no_grad():
            texts = model.transcribe(
                batch,
                max_new_tokens=config.max_new_tokens,
                language=config.language,
            )
        all_predictions.extend(texts)
        all_references.extend(batch["texts"])

    # Evaluate
    results = compute_wer(all_predictions, all_references)
    print(f"\nResults:")
    print(f"  WER: {results['wer']:.4f} ({results['wer']*100:.2f}%)")
    print(f"  CER: {results['cer']:.4f} ({results['cer']*100:.2f}%)")
    print(f"  Samples: {results['num_samples']}")

    # Save results
    output_path = args.output or os.path.join(
        config.output_dir,
        f"baseline_{config.model_type}_{config.dataset}_{config.noise_type}.json",
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    output = {
        "config": {
            "model_name": config.model_name,
            "model_type": config.model_type,
            "dataset": config.dataset,
            "noise_type": config.noise_type,
            "noise_snr": config.noise_snr,
            "max_samples": config.max_samples,
        },
        "results": {k: v for k, v in results.items() if k != "per_sample_wer"},
        "predictions": all_predictions[:10],  # save first 10 for inspection
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
