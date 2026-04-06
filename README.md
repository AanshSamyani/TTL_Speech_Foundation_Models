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

### Phase 1: Minimal Viable Results

These experiments establish baselines and test whether TTL helps on domain-shifted ASR.

#### Exp 1.1 — Whisper baseline on LibriSpeech test-other (clean)

**What**: Evaluate Whisper large-v3-turbo with no adaptation. Establishes the clean baseline WER (~3%).

```bash
python scripts/evaluate_baseline.py \
    --config configs/whisper_offline.yaml \
    --gpu 0
```

#### Exp 1.2 — Whisper + Offline TTL on LibriSpeech test-other (clean)

**What**: Apply offline TTL to clean test-other. Tests whether TTL helps even without domain shift. Expect marginal improvement or neutral — the interesting results come from noisy conditions.

```bash
python scripts/run_offline_ttl.py \
    --config configs/whisper_offline.yaml \
    --gpu 0
```

#### Exp 1.3 — Whisper baseline on noisy LibriSpeech

**What**: Evaluate Whisper on test-clean corrupted with Gaussian noise at SNR 5, 10, 15 dB. This creates domain shift (model trained on clean, tested on noisy). WER should degrade significantly at low SNR.

```bash
# SNR 5 dB (heavy noise)
python scripts/evaluate_baseline.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset librispeech_test_clean \
    --noise_type gaussian --noise_snr 5

# SNR 10 dB (moderate noise)
python scripts/evaluate_baseline.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset librispeech_test_clean \
    --noise_type gaussian --noise_snr 10

# SNR 15 dB (light noise)
python scripts/evaluate_baseline.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset librispeech_test_clean \
    --noise_type gaussian --noise_snr 15
```

#### Exp 1.4 — Whisper + Offline TTL on noisy LibriSpeech (KEY RESULT)

**What**: Apply TTL to noisy test data. This is the primary experiment — if TTL works, WER should improve over the noisy baseline (Exp 1.3). The model adapts its LoRA parameters using only the noisy audio (no clean references needed).

```bash
# SNR 5 dB
python scripts/run_offline_ttl.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset librispeech_test_clean \
    --noise_type gaussian --noise_snr 5

# SNR 10 dB
python scripts/run_offline_ttl.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset librispeech_test_clean \
    --noise_type gaussian --noise_snr 10

# SNR 15 dB
python scripts/run_offline_ttl.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset librispeech_test_clean \
    --noise_type gaussian --noise_snr 15
```

---

### Phase 2: Ablations

All ablations use Whisper turbo on noisy LibriSpeech (SNR 10 dB) with offline TTL.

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

#### Exp 2.3 — Loss function comparison

**What**: Compare TTL loss functions. "perplexity" = TLM-style decoder CE on pseudo-labels (our main contribution). "entropy" = SUTA-style entropy minimization (existing ASR TTA baseline). "consistency" = KL between original and augmented audio predictions.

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

### Phase 3: Cross-model and Domain Shift

#### Exp 3.1 — Qwen3-ASR-0.6B + Offline TTL on noisy LibriSpeech

**What**: Validate that TTL generalizes beyond Whisper to a different architecture (encoder-projector-LLM). Uses the same noisy LibriSpeech setup.

```bash
# Baseline
python scripts/evaluate_baseline.py \
    --config configs/qwen3asr_offline.yaml \
    --gpu 0 \
    --dataset librispeech_test_clean \
    --noise_type gaussian --noise_snr 10

# TTL
python scripts/run_offline_ttl.py \
    --config configs/qwen3asr_offline.yaml \
    --gpu 0 \
    --dataset librispeech_test_clean \
    --noise_type gaussian --noise_snr 10
```

#### Exp 3.2 — Domain shift: LibriSpeech -> TED-LIUM 3

**What**: Test TTL on lecture-style speech (different speaking style, vocabulary, acoustic conditions vs LibriSpeech read speech). No artificial noise — the domain shift is natural.

```bash
# Baseline
python scripts/evaluate_baseline.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset tedlium

# TTL
python scripts/run_offline_ttl.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset tedlium
```

#### Exp 3.3 — Domain shift: Common Voice English (accented speech)

**What**: Test TTL on accented/diverse speakers from Common Voice. Different recording conditions and speaker demographics vs LibriSpeech.

```bash
# Baseline
python scripts/evaluate_baseline.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset common_voice_en \
    --max_samples 2000

# TTL
python scripts/run_offline_ttl.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset common_voice_en \
    --max_samples 2000
```

#### Exp 3.4 — Cross-gradient inner product verification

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

#### Exp 3.5 — Online TTL with different streaming batch sizes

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

---

### Phase 4: Extended Experiments (if time permits)

#### Exp 4.1 — Qwen3-ASR-1.7B

```bash
python scripts/run_offline_ttl.py \
    --config configs/qwen3asr_offline.yaml \
    --gpu 0 \
    --dataset librispeech_test_clean \
    --noise_type gaussian --noise_snr 10 \
    --model_name Qwen/Qwen3-ASR-1.7B
```

#### Exp 4.2 — Multilingual TTL (FLEURS German)

```bash
python scripts/evaluate_baseline.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset fleurs_de \
    --language de

python scripts/run_offline_ttl.py \
    --config configs/whisper_offline.yaml \
    --gpu 0 \
    --dataset fleurs_de \
    --language de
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
├── scripts/               # Entry point scripts (evaluate, run TTL, analyze)
├── src/ttl_asr/
│   ├── models/            # ASR model wrappers (Whisper, Qwen3-ASR)
│   ├── lora/              # LoRA injection and management via PEFT
│   ├── losses/            # Loss functions (perplexity, entropy, consistency)
│   ├── ttl/               # TTL engines (offline, online) + sample selector
│   ├── data/              # Dataset loading + noise injection
│   ├── evaluation/        # WER/CER metrics
│   ├── config/            # Config schema
│   └── utils/             # Cross-gradient verification
└── outputs/               # Experiment results (JSON)
```
