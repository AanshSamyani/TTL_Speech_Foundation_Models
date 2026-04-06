"""Run offline Test-Time Learning for ASR.

Usage:
    python scripts/run_offline_ttl.py --config configs/whisper_offline.yaml --gpu 0
"""

import os
import sys
import json
import argparse

import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ttl_asr.config.schema import TTLConfig
from src.ttl_asr.models import build_model
from src.ttl_asr.lora.manager import LoRAManager
from src.ttl_asr.ttl.sample_selector import SampleSelector
from src.ttl_asr.ttl.offline import OfflineTTL
from src.ttl_asr.data.loader import ASRDataset, build_collate_fn
from src.ttl_asr.evaluation.metrics import compute_wer


def main():
    parser = argparse.ArgumentParser(description="Offline TTL for ASR")
    parser.add_argument("--config", type=str, default="configs/whisper_offline.yaml")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index (0-3)")
    # Override any config field from CLI
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--noise_type", type=str, default=None)
    parser.add_argument("--noise_snr", type=float, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--lam", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lora_target", type=str, default=None)
    parser.add_argument("--lora_rank", type=int, default=None)
    parser.add_argument("--loss_type", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    # GPU selection
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    # Load config
    yaml_cfg = OmegaConf.load(args.config)
    config = TTLConfig(**OmegaConf.to_container(yaml_cfg, resolve=True))

    # Apply CLI overrides
    for field in ["dataset", "noise_type", "noise_snr", "max_samples", "threshold",
                  "lam", "lr", "lora_target", "lora_rank", "loss_type", "batch_size", "seed"]:
        val = getattr(args, field)
        if val is not None:
            setattr(config, field, val)

    # Set seed
    torch.manual_seed(config.seed)

    print("=" * 60)
    print("Offline TTL for ASR")
    print("=" * 60)
    print(f"Model: {config.model_name}")
    print(f"Dataset: {config.dataset}, noise: {config.noise_type} (SNR={config.noise_snr})")
    print(f"LoRA: target={config.lora_target}, rank={config.lora_rank}, alpha={config.lora_alpha}")
    print(f"TTL: threshold={config.threshold}, lambda={config.lam}, lr={config.lr}")
    print(f"Loss: {config.loss_type}")
    print(f"GPU: {args.gpu}")

    # Wandb
    if config.use_wandb:
        import wandb
        run_name = config.wandb_run_name or f"offline_{config.model_type}_{config.dataset}_{config.noise_type}"
        wandb.init(project=config.wandb_project, name=run_name, config=vars(config))

    # Load model
    model = build_model(config)

    # Inject LoRA
    lora_manager = LoRAManager(config)
    peft_model = lora_manager.inject_lora(model.get_base_model())
    # Update the model wrapper's reference to the PEFT-wrapped model
    model.model = peft_model

    # Build sample selector
    selector = SampleSelector(threshold=config.threshold, lam=config.lam)

    # Load dataset
    dataset = ASRDataset(
        dataset_name=config.dataset,
        noise_type=config.noise_type,
        noise_snr=config.noise_snr,
        max_samples=config.max_samples,
    )
    print(f"Dataset size: {len(dataset)} samples")

    collate_fn = build_collate_fn(model)

    # Run offline TTL
    ttl = OfflineTTL(model, lora_manager, selector, config)
    results = ttl.run(dataset, collate_fn)

    # Evaluate
    wer_results = compute_wer(results["predictions"], results["references"])
    print(f"\nFinal Results:")
    print(f"  WER: {wer_results['wer']:.4f} ({wer_results['wer']*100:.2f}%)")
    print(f"  CER: {wer_results['cer']:.4f} ({wer_results['cer']*100:.2f}%)")
    print(f"  Samples: {wer_results['num_samples']}")
    print(f"  Selection: {results['selection_stats']}")

    # Save results
    output_path = args.output or os.path.join(
        config.output_dir,
        f"offline_{config.model_type}_{config.dataset}_{config.noise_type}"
        f"_t{config.threshold}_l{config.lam}_lr{config.lr}"
        f"_{config.lora_target}_r{config.lora_rank}_{config.loss_type}.json",
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    output = {
        "config": vars(config),
        "results": {k: v for k, v in wer_results.items() if k != "per_sample_wer"},
        "selection_stats": results["selection_stats"],
        "ce_scores_summary": {
            "mean": sum(results["ce_scores"]) / len(results["ce_scores"]),
            "min": min(results["ce_scores"]),
            "max": max(results["ce_scores"]),
        },
        "predictions_sample": results["predictions"][:10],
        "references_sample": results["references"][:10],
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"Results saved to {output_path}")

    if config.use_wandb:
        import wandb
        wandb.log({"wer": wer_results["wer"], "cer": wer_results["cer"]})
        wandb.finish()


if __name__ == "__main__":
    main()
