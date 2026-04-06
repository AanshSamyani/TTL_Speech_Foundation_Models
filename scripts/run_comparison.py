"""Run all methods (baseline, Tent, SUTA, SGEM, TTL) on the same dataset
and produce a comparison table.

Usage:
    # Run all methods on noisy LibriSpeech
    python scripts/run_comparison.py \
        --config configs/whisper_offline.yaml \
        --gpu 0 \
        --dataset librispeech_test_clean \
        --noise_type gaussian --noise_snr 10

    # Run specific methods only
    python scripts/run_comparison.py \
        --config configs/whisper_offline.yaml \
        --gpu 0 \
        --methods baseline,tent,ttl

    # Quick test with few samples
    python scripts/run_comparison.py \
        --config configs/whisper_offline.yaml \
        --gpu 0 \
        --max_samples 50
"""

import os
import sys
import json
import argparse
import time

import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ttl_asr.config.schema import TTLConfig
from src.ttl_asr.models import build_model
from src.ttl_asr.lora.manager import LoRAManager
from src.ttl_asr.ttl.sample_selector import SampleSelector
from src.ttl_asr.ttl.offline import OfflineTTL
from src.ttl_asr.baselines import build_tta
from src.ttl_asr.data.loader import ASRDataset, build_collate_fn
from src.ttl_asr.evaluation.metrics import compute_wer


ALL_METHODS = ["baseline", "tent", "suta", "sgem", "ttl"]


def run_baseline(model, dataset, collate_fn, config):
    """Evaluate base model without any adaptation."""
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    loader = DataLoader(
        dataset, batch_size=config.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )
    predictions = []
    for batch in tqdm(loader, desc="Baseline"):
        with torch.no_grad():
            texts = model.transcribe(
                batch, max_new_tokens=config.max_new_tokens, language=config.language,
            )
        predictions.extend(texts)
    references = [dataset[i]["text"] for i in range(len(dataset))]
    return predictions, references


def run_tta_method(method_name, model, dataset, collate_fn, config):
    """Run a TTA baseline (Tent, SUTA, or SGEM)."""
    tta = build_tta(method_name, model, config)
    results = tta.run(dataset, collate_fn)
    return results["predictions"], results["references"]


def run_ttl(model, dataset, collate_fn, config):
    """Run our TTL method (perplexity min + LoRA)."""
    lora_manager = LoRAManager(config)
    peft_model = lora_manager.inject_lora(model.get_base_model())
    model.model = peft_model

    selector = SampleSelector(threshold=config.threshold, lam=config.lam)
    ttl = OfflineTTL(model, lora_manager, selector, config)
    results = ttl.run(dataset, collate_fn)
    return results["predictions"], results["references"]


def main():
    parser = argparse.ArgumentParser(description="Compare all TTA methods on the same dataset")
    parser.add_argument("--config", type=str, default="configs/whisper_offline.yaml")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index (0-3)")
    parser.add_argument("--methods", type=str, default="baseline,tent,suta,sgem,ttl",
                        help="Comma-separated list of methods to run")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--noise_type", type=str, default=None)
    parser.add_argument("--noise_snr", type=float, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    # TTA baseline hyperparams
    parser.add_argument("--tent_lr", type=float, default=1e-3)
    parser.add_argument("--suta_lr", type=float, default=1e-4)
    parser.add_argument("--suta_steps", type=int, default=10)
    parser.add_argument("--sgem_lr", type=float, default=4e-5)
    parser.add_argument("--sgem_steps", type=int, default=10)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    # Load config
    yaml_cfg = OmegaConf.load(args.config)
    config = TTLConfig(**OmegaConf.to_container(yaml_cfg, resolve=True))

    for field in ["dataset", "noise_type", "noise_snr", "max_samples", "seed"]:
        val = getattr(args, field, None)
        if val is not None:
            setattr(config, field, val)

    # Pass TTA hyperparams through config
    config.tent_lr = args.tent_lr
    config.suta_lr = args.suta_lr
    config.suta_steps = args.suta_steps
    config.sgem_lr = args.sgem_lr
    config.sgem_steps = args.sgem_steps

    if config.seed:
        torch.manual_seed(config.seed)

    methods = [m.strip() for m in args.methods.split(",")]
    for m in methods:
        if m not in ALL_METHODS:
            print(f"Unknown method: {m}. Available: {ALL_METHODS}")
            return

    print("=" * 70)
    print("TTL-ASR Method Comparison")
    print("=" * 70)
    print(f"Model:   {config.model_name}")
    print(f"Dataset: {config.dataset}")
    print(f"Noise:   {config.noise_type} (SNR={config.noise_snr})")
    print(f"Methods: {methods}")
    print(f"GPU:     {args.gpu}")
    print()

    # Load dataset once
    dataset = ASRDataset(
        dataset_name=config.dataset,
        noise_type=config.noise_type,
        noise_snr=config.noise_snr,
        max_samples=config.max_samples,
    )
    print(f"Dataset size: {len(dataset)} samples\n")

    # Results table
    all_results = {}

    for method in methods:
        print(f"\n{'='*70}")
        print(f"Running: {method.upper()}")
        print(f"{'='*70}")

        # Reload model fresh for each method to avoid cross-contamination
        model = build_model(config)
        collate_fn = build_collate_fn(model)

        t0 = time.time()

        if method == "baseline":
            preds, refs = run_baseline(model, dataset, collate_fn, config)
        elif method in ("tent", "suta", "sgem"):
            preds, refs = run_tta_method(method, model, dataset, collate_fn, config)
        elif method == "ttl":
            preds, refs = run_ttl(model, dataset, collate_fn, config)
        else:
            continue

        elapsed = time.time() - t0
        wer_results = compute_wer(preds, refs)

        all_results[method] = {
            "wer": wer_results["wer"],
            "cer": wer_results["cer"],
            "num_samples": wer_results["num_samples"],
            "time_seconds": round(elapsed, 1),
        }

        print(f"  WER: {wer_results['wer']*100:.2f}%  |  "
              f"CER: {wer_results['cer']*100:.2f}%  |  "
              f"Time: {elapsed:.1f}s")

        # Free GPU memory
        del model
        torch.cuda.empty_cache()

    # --- Summary table ---
    print(f"\n{'='*70}")
    print("COMPARISON SUMMARY")
    print(f"{'='*70}")
    print(f"Model: {config.model_name}")
    print(f"Dataset: {config.dataset}, noise: {config.noise_type} (SNR={config.noise_snr})")
    print()
    print(f"| {'Method':<12} | {'WER %':>8} | {'CER %':>8} | {'Time (s)':>10} |")
    print(f"|{'-'*14}|{'-'*10}|{'-'*10}|{'-'*12}|")

    baseline_wer = all_results.get("baseline", {}).get("wer", None)
    for method, res in all_results.items():
        wer_pct = res["wer"] * 100
        cer_pct = res["cer"] * 100
        delta = ""
        if baseline_wer is not None and method != "baseline":
            change = (res["wer"] - baseline_wer) / baseline_wer * 100
            delta = f" ({change:+.1f}%)"
        print(f"| {method:<12} | {wer_pct:>7.2f}% | {cer_pct:>7.2f}% | {res['time_seconds']:>9.1f}s |{delta}")

    # Save results
    output_path = args.output or os.path.join(
        config.output_dir,
        f"comparison_{config.model_type}_{config.dataset}"
        f"_{config.noise_type}_snr{config.noise_snr}.json",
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
        "ttl_config": {
            "lora_target": config.lora_target,
            "lora_rank": config.lora_rank,
            "threshold": config.threshold,
            "lam": config.lam,
            "lr": config.lr,
            "loss_type": config.loss_type,
        },
        "tta_config": {
            "tent_lr": args.tent_lr,
            "suta_lr": args.suta_lr,
            "suta_steps": args.suta_steps,
            "sgem_lr": args.sgem_lr,
            "sgem_steps": args.sgem_steps,
        },
        "results": all_results,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
