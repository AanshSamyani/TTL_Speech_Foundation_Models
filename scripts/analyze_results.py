"""Aggregate experiment results into summary tables.

Usage:
    python scripts/analyze_results.py --results_dir outputs/
"""

import os
import sys
import json
import argparse
from collections import defaultdict


def main():
    parser = argparse.ArgumentParser(description="Analyze TTL-ASR experiment results")
    parser.add_argument("--results_dir", type=str, default="outputs")
    parser.add_argument("--format", type=str, default="markdown", choices=["markdown", "latex", "csv"])
    args = parser.parse_args()

    if not os.path.exists(args.results_dir):
        print(f"Results directory not found: {args.results_dir}")
        return

    # Collect all JSON result files
    results = []
    for fname in sorted(os.listdir(args.results_dir)):
        if fname.endswith(".json"):
            fpath = os.path.join(args.results_dir, fname)
            with open(fpath) as f:
                data = json.load(f)
            data["_filename"] = fname
            results.append(data)

    if not results:
        print("No result files found.")
        return

    print(f"Found {len(results)} result files.\n")

    # Group by experiment type
    baselines = [r for r in results if r["_filename"].startswith("baseline_")]
    offline = [r for r in results if r["_filename"].startswith("offline_")]
    online = [r for r in results if r["_filename"].startswith("online_")]
    cross_grad = [r for r in results if r["_filename"].startswith("cross_gradient_")]

    # --- Baseline vs TTL comparison ---
    if baselines or offline:
        print("=" * 80)
        print("BASELINE vs OFFLINE TTL")
        print("=" * 80)

        if args.format == "markdown":
            print(f"| {'Model':<25} | {'Dataset':<25} | {'Noise':<10} | {'Method':<12} | {'WER %':>8} | {'CER %':>8} |")
            print(f"|{'-'*27}|{'-'*27}|{'-'*12}|{'-'*14}|{'-'*10}|{'-'*10}|")

        for r in sorted(baselines + offline, key=lambda x: (
            x["config"].get("model_type", ""),
            x["config"].get("dataset", ""),
            x["config"].get("noise_type", ""),
            x["_filename"],
        )):
            cfg = r["config"]
            res = r["results"]
            method = "baseline" if r["_filename"].startswith("baseline_") else "offline TTL"
            model = cfg.get("model_type", cfg.get("model_name", ""))
            dataset = cfg.get("dataset", "")
            noise = cfg.get("noise_type", "none")
            if noise != "none":
                noise = f"{noise}@{cfg.get('noise_snr', '')}dB"
            wer = res.get("wer", 0) * 100
            cer = res.get("cer", 0) * 100

            if args.format == "markdown":
                print(f"| {model:<25} | {dataset:<25} | {noise:<10} | {method:<12} | {wer:>7.2f}% | {cer:>7.2f}% |")
            elif args.format == "csv":
                print(f"{model},{dataset},{noise},{method},{wer:.2f},{cer:.2f}")

    # --- Online TTL ---
    if online:
        print(f"\n{'='*80}")
        print("ONLINE TTL")
        print("=" * 80)
        if args.format == "markdown":
            print(f"| {'Model':<25} | {'Dataset':<25} | {'BS':>4} | {'WER %':>8} | {'Trained':>10} |")
            print(f"|{'-'*27}|{'-'*27}|{'-'*6}|{'-'*10}|{'-'*12}|")

        for r in online:
            cfg = r["config"]
            res = r["results"]
            wer = res.get("wer", 0) * 100
            trained = f"{r.get('trained_batches', '?')}/{r.get('total_batches', '?')}"
            bs = cfg.get("batch_size", "?")
            model = cfg.get("model_type", "")
            dataset = cfg.get("dataset", "")
            if args.format == "markdown":
                print(f"| {model:<25} | {dataset:<25} | {bs:>4} | {wer:>7.2f}% | {trained:>10} |")

    # --- Cross-gradient ---
    if cross_grad:
        print(f"\n{'='*80}")
        print("CROSS-GRADIENT VERIFICATION")
        print("=" * 80)
        for r in cross_grad:
            cfg = r["config"]
            s = r["summary"]
            print(f"  Model: {cfg.get('model_name', '')}")
            print(f"  Dataset: {cfg.get('dataset', '')}")
            print(f"  Samples: {cfg.get('num_samples', '')}")
            print(f"  Non-negative fraction: {s['frac_non_negative']:.4f} ({s['frac_non_negative']*100:.1f}%)")
            print(f"  Mean cosine similarity: {s['mean_cosine_similarity']:.4f}")
            print()


if __name__ == "__main__":
    main()
