# TTL-ASR: Test-Time Learning for ASR Foundation Models

Replication of [TLM (Test-Time Learning for LLMs)](https://arxiv.org/abs/2505.20633) adapted to Automatic Speech Recognition models. The core idea: at test time, adapt LoRA parameters by minimizing decoder perplexity on pseudo-labels (the model's own greedy transcription), with high-perplexity sample selection and exponential weighting.

## Setup with uv

[uv](https://docs.astral.sh/uv/) is a fast Python package and project manager.

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment and install all dependencies
uv venv --python 3.11
source .venv/bin/activate

# Install the project and its dependencies
uv pip install -e .

# For Qwen3-ASR model support, also install:
uv pip install -e ".[qwen]"
```

### Manual dependency install (alternative)

```bash
uv pip install torch torchaudio transformers peft datasets jiwer soundfile librosa omegaconf wandb tqdm numpy accelerate
```

## GPU Selection

All scripts accept a `--gpu` flag to select which GPU to use (sets `CUDA_VISIBLE_DEVICES`):

```bash
python scripts/run_offline_ttl.py --config configs/whisper_offline.yaml --gpu 0   # use GPU 0
python scripts/run_offline_ttl.py --config configs/whisper_offline.yaml --gpu 2   # use GPU 2
```

---

## Experiments

### Phase 1: Method Comparison (Baseline vs Tent vs SUTA vs SGEM vs TTL)

The core experiment: compare our TTL method against established TTA baselines on the same domain-shift scenario. This directly parallels the TLM paper's Table 1 which shows Tent/EATA/COME degrade LLMs while TLM improves them.

**Methods compared:**
| Method | What it adapts | Loss function | Steps | Reference |
|--------|---------------|---------------|-------|-----------|
| Baseline | Nothing | — | 0 | — |
| Tent | LayerNorm params | Shannon entropy | 1/batch | Wang et al., ICLR 2021 |
| SUTA | LayerNorm params | Entropy + diversity (T=2.5) | 10/utterance | Lin et al., INTERSPEECH 2022 |
| SGEM | LayerNorm params | Renyi entropy + negative sampling (T=2.5) | 10/utterance | Kim et al., INTERSPEECH 2023 |
| **TTL (ours)** | **LoRA adapters** | **Perplexity on pseudo-labels + sample selection** | **1 epoch** | Adapted from TLM, ICML 2025 |

#### Exp 1.1 — Full comparison on noisy LibriSpeech (KEY RESULT)

**What**: Run all 5 methods on LibriSpeech test-clean corrupted with Gaussian noise. This is the primary result table for the paper. The `run_comparison.py` script reloads the model fresh for each method to avoid cross-contamination.

```bash
# SNR 10 dB (moderate noise) — start here
python scripts/run_comparison.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset librispeech_test_clean \
    --noise_type gaussian --noise_snr 10

# SNR 5 dB (heavy noise)
python scripts/run_comparison.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset librispeech_test_clean \
    --noise_type gaussian --noise_snr 5

# SNR 15 dB (light noise)
python scripts/run_comparison.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset librispeech_test_clean \
    --noise_type gaussian --noise_snr 15

# SNR 20 dB (very light noise)
python scripts/run_comparison.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset librispeech_test_clean \
    --noise_type gaussian --noise_snr 20
```

#### Exp 1.2 — Quick sanity check (50 samples)

**What**: Fast dry run to verify all methods work end-to-end before committing to full dataset runs.

```bash
python scripts/run_comparison.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset librispeech_test_clean \
    --noise_type gaussian --noise_snr 10 \
    --max_samples 50
```

#### Exp 1.3 — Comparison on clean LibriSpeech test-other

**What**: Check whether methods help/hurt on clean data (no domain shift). Expect TTL to be neutral-to-slightly-positive, and entropy-based methods to potentially degrade (as TLM showed for LLMs).

```bash
python scripts/run_comparison.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset librispeech_test_other
```

#### Exp 1.4 — Comparison on natural domain shifts

**What**: Test all methods on real domain shifts (not synthetic noise). TED-LIUM has lecture-style speech; Common Voice has diverse accents and recording conditions.

```bash
# TED-LIUM 3 (lecture style)
python scripts/run_comparison.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset tedlium

# Common Voice English (accented speech, subset for speed)
python scripts/run_comparison.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset common_voice_en \
    --max_samples 2000
```

#### Exp 1.5 — Comparison on Qwen3-ASR (cross-architecture)

**What**: Validate that TTL's advantage over baselines generalizes to a different ASR architecture (encoder-projector-LLM vs encoder-decoder).

```bash
python scripts/run_comparison.py \
    --config configs/qwen3asr_offline.yaml \
    --gpu 0 \
    --dataset librispeech_test_clean \
    --noise_type gaussian --noise_snr 10
```

#### Exp 1.6 — Run specific methods only

**What**: Re-run individual methods if needed (e.g., after tuning hyperparams).

```bash
# Only baseline and TTL
python scripts/run_comparison.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --methods baseline,ttl \
    --dataset librispeech_test_clean \
    --noise_type gaussian --noise_snr 10

# Only TTA baselines
python scripts/run_comparison.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --methods tent,suta,sgem \
    --dataset librispeech_test_clean \
    --noise_type gaussian --noise_snr 10
```

---

### Phase 2: Ablations

All ablations use Whisper turbo on noisy LibriSpeech (SNR 10 dB) with offline TTL. These isolate the contribution of each design choice in our TTL method.

#### Exp 2.1 — Threshold calibration

**What**: The CE threshold controls which samples are selected for training. The TLM paper uses threshold=3.0 for LLMs, but ASR perplexity distributions may differ. Lower threshold = more samples selected; higher = fewer but more "informative" samples.

```bash
for T in 1.0 2.0 3.0 4.0 5.0; do
    python scripts/run_offline_ttl.py \
        --config configs/whisper_offline.yaml \
        --gpu 0 \
        --dataset librispeech_test_clean \
        --noise_type gaussian --noise_snr 10 \
        --threshold $T
done
```

#### Exp 2.2 — LoRA target component

**What**: Where to inject LoRA adapters. "decoder" = adapt text generation (4 layers in turbo). "encoder" = adapt acoustic feature extraction (32 layers). "both" = adapt everything. "cross_attn" = adapt how decoder attends to encoder (decoder self-attn + cross-attention).

```bash
for TARGET in decoder encoder both cross_attn; do
    python scripts/run_offline_ttl.py \
        --config configs/whisper_offline.yaml \
        --gpu 0 \
        --dataset librispeech_test_clean \
        --noise_type gaussian --noise_snr 10 \
        --lora_target $TARGET
done
```

#### Exp 2.3 — Loss function comparison (within TTL framework)

**What**: Compare loss functions all using LoRA + sample selection. "perplexity" = TLM-style decoder CE on pseudo-labels (our main contribution). "entropy" = entropy minimization via LoRA. "consistency" = augmentation consistency. "combined" = perplexity + entropy.

```bash
for LOSS in perplexity entropy consistency combined; do
    python scripts/run_offline_ttl.py \
        --config configs/whisper_offline.yaml \
        --gpu 0 \
        --dataset librispeech_test_clean \
        --noise_type gaussian --noise_snr 10 \
        --loss_type $LOSS
done
```

#### Exp 2.4 — LoRA rank

**What**: LoRA rank controls adapter capacity. Higher rank = more parameters = more expressive but higher risk of overfitting on test data. Rank 8 is the TLM default.

```bash
for R in 2 4 8 16 32; do
    python scripts/run_offline_ttl.py \
        --config configs/whisper_offline.yaml \
        --gpu 0 \
        --dataset librispeech_test_clean \
        --noise_type gaussian --noise_snr 10 \
        --lora_rank $R
done
```

#### Exp 2.5 — Learning rate

**What**: LR controls adaptation aggressiveness. Too high = overshoot/degrade. Too low = insufficient adaptation. The TLM paper uses 5e-5 for domain tasks, 1e-6 for reasoning.

```bash
for LR in 1e-6 5e-6 1e-5 5e-5 1e-4; do
    python scripts/run_offline_ttl.py \
        --config configs/whisper_offline.yaml \
        --gpu 0 \
        --dataset librispeech_test_clean \
        --noise_type gaussian --noise_snr 10 \
        --lr $LR
done
```

---

### Phase 3: Extended Experiments

#### Exp 3.1 — Cross-gradient inner product verification

**What**: Verify the TLM theoretical assumption for ASR: that <grad_pseudo, grad_true> >= 0 for most samples. The TLM paper reports 98.75% for LLMs. This validates whether decoder perplexity minimization on pseudo-labels also improves performance on ground-truth transcriptions.

```bash
# Whisper
python scripts/compute_cross_gradient.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --max_samples 200

# Qwen3-ASR
python scripts/compute_cross_gradient.py \
    --config configs/qwen3asr_offline.yaml \
    --gpu 0 \
    --max_samples 200
```

#### Exp 3.2 — Online TTL with different streaming batch sizes

**What**: Test online (streaming) TTL where data arrives in batches. The model predicts first, then trains. Compares batch sizes to see how adaptation accumulates.

```bash
for BS in 4 8 16 32; do
    python scripts/run_online_ttl.py \
        --config configs/whisper_online.yaml \
        --gpu 0 \
        --dataset librispeech_test_clean \
        --noise_type gaussian --noise_snr 10 \
        --batch_size $BS
done
```

#### Exp 3.3 — Qwen3-ASR-1.7B

```bash
python scripts/run_comparison.py \
    --config configs/qwen3asr_offline.yaml \
    --gpu 0 \
    --dataset librispeech_test_clean \
    --noise_type gaussian --noise_snr 10
```

#### Exp 3.4 — Multilingual TTL (FLEURS German)

```bash
python scripts/run_comparison.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset fleurs_de \
    --methods baseline,ttl
```

---

## Analyzing Results

After running experiments, aggregate all JSON outputs:

```bash
python scripts/analyze_results.py --results_dir outputs/ --format markdown
```

This prints comparison tables of baseline vs TTL WER across all experiments.

## Project Structure

```
TLM_ASR_2/
├── configs/               # YAML experiment configs
├── scripts/
│   ├── run_comparison.py  # Run all methods side-by-side (main entry point)
│   ├── run_offline_ttl.py # Run offline TTL only
│   ├── run_online_ttl.py  # Run online TTL only
│   ├── evaluate_baseline.py
│   ├── compute_cross_gradient.py
│   └── analyze_results.py
├── src/ttl_asr/
│   ├── models/            # ASR model wrappers (Whisper, Qwen3-ASR)
│   ├── lora/              # LoRA injection and management via PEFT
│   ├── losses/            # Loss functions (perplexity, entropy, consistency)
│   ├── ttl/               # TTL engines (offline, online) + sample selector
│   ├── baselines/         # TTA baselines (Tent, SUTA, SGEM)
│   ├── data/              # Dataset loading + noise injection
│   ├── evaluation/        # WER/CER metrics
│   ├── config/            # Config schema
│   └── utils/             # Cross-gradient verification
└── outputs/               # Experiment results (JSON)
```
