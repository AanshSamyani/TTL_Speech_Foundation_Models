"""Per-model LoRA target module mappings."""

from peft import TaskType

# Maps (model_type, component) -> list of target module name patterns
LORA_TARGET_MAP = {
    # Whisper
    ("whisper", "encoder"): [
        "model.encoder.layers.*.self_attn.q_proj",
        "model.encoder.layers.*.self_attn.v_proj",
    ],
    ("whisper", "decoder"): [
        "model.decoder.layers.*.self_attn.q_proj",
        "model.decoder.layers.*.self_attn.v_proj",
    ],
    ("whisper", "cross_attn"): [
        "model.decoder.layers.*.self_attn.q_proj",
        "model.decoder.layers.*.self_attn.v_proj",
        "model.decoder.layers.*.encoder_attn.q_proj",
        "model.decoder.layers.*.encoder_attn.v_proj",
    ],
    ("whisper", "both"): [
        "model.encoder.layers.*.self_attn.q_proj",
        "model.encoder.layers.*.self_attn.v_proj",
        "model.decoder.layers.*.self_attn.q_proj",
        "model.decoder.layers.*.self_attn.v_proj",
    ],
    # Qwen3-ASR
    ("qwen3_asr", "encoder"): [
        "thinker.audio_tower.encoder.layers.*.self_attn.q_proj",
        "thinker.audio_tower.encoder.layers.*.self_attn.v_proj",
    ],
    ("qwen3_asr", "decoder"): [
        "thinker.model.layers.*.self_attn.q_proj",
        "thinker.model.layers.*.self_attn.v_proj",
    ],
    ("qwen3_asr", "both"): [
        "thinker.audio_tower.encoder.layers.*.self_attn.q_proj",
        "thinker.audio_tower.encoder.layers.*.self_attn.v_proj",
        "thinker.model.layers.*.self_attn.q_proj",
        "thinker.model.layers.*.self_attn.v_proj",
    ],
    ("qwen3_asr", "cross_attn"): [
        "thinker.model.layers.*.self_attn.q_proj",
        "thinker.model.layers.*.self_attn.v_proj",
    ],
}

TASK_TYPE_MAP = {
    "whisper": TaskType.SEQ_2_SEQ_LM,
    "qwen3_asr": TaskType.CAUSAL_LM,
}
