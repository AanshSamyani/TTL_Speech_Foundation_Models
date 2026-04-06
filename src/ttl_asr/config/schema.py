from dataclasses import dataclass, field


@dataclass
class TTLConfig:
    # --- Model ---
    model_name: str = "openai/whisper-large-v3-turbo"
    model_type: str = "whisper"  # whisper | qwen3_asr
    dtype: str = "bfloat16"
    gpu: int = 0  # CUDA_VISIBLE_DEVICES index

    # --- LoRA ---
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_target: str = "decoder"  # encoder | decoder | both | cross_attn
    lora_dropout: float = 0.0

    # --- TTL ---
    mode: str = "offline"  # offline | online
    threshold: float = 3.0  # CE threshold (P0 = e^threshold)
    lam: float = 0.1  # sample weighting lambda
    lr: float = 5e-5
    optimizer: str = "adam"
    scheduler: str = "cosine"  # cosine | constant
    warmup_ratio: float = 0.1
    num_epochs: int = 1
    batch_size: int = 8
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0

    # --- Loss ---
    loss_type: str = "perplexity"  # perplexity | entropy | consistency | combined

    # --- Data ---
    dataset: str = "librispeech_asr"
    dataset_split: str = "test.other"
    noise_type: str = "none"  # none | gaussian | demand
    noise_snr: float = 10.0
    max_samples: int = -1  # -1 = use all
    language: str = "en"

    # --- Generation ---
    max_new_tokens: int = 256
    num_beams: int = 1  # 1 = greedy

    # --- Logging ---
    use_wandb: bool = False
    wandb_project: str = "ttl-asr"
    wandb_run_name: str = ""
    output_dir: str = "outputs"
    log_interval: int = 10
    seed: int = 42

    @property
    def device(self) -> str:
        return "cuda:0"  # always 0 since we set CUDA_VISIBLE_DEVICES

    def get_dtype(self):
        import torch
        return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[self.dtype]
