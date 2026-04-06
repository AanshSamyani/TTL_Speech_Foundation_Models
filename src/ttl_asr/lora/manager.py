import torch.nn as nn
from peft import LoraConfig, get_peft_model, PeftModel

from ..config.schema import TTLConfig
from .configs import LORA_TARGET_MAP, TASK_TYPE_MAP


class LoRAManager:
    """Manages LoRA injection, enabling/disabling for base vs adapted passes."""

    def __init__(self, config: TTLConfig):
        self.config = config
        self.peft_model: PeftModel | None = None

    def inject_lora(self, model: nn.Module) -> PeftModel:
        """Wrap model with LoRA adapters and return PeftModel."""
        target_key = (self.config.model_type, self.config.lora_target)
        target_modules = LORA_TARGET_MAP.get(target_key)
        if target_modules is None:
            raise ValueError(
                f"No LoRA targets for model_type={self.config.model_type}, "
                f"component={self.config.lora_target}. "
                f"Available: {[k for k in LORA_TARGET_MAP if k[0] == self.config.model_type]}"
            )

        # Convert wildcard patterns to regex for PEFT
        # PEFT accepts patterns like "model.encoder.layers.*.self_attn.q_proj"
        # where * matches layer indices
        lora_config = LoraConfig(
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            target_modules=target_modules,
            lora_dropout=self.config.lora_dropout,
            bias="none",
            task_type=TASK_TYPE_MAP[self.config.model_type],
        )

        self.peft_model = get_peft_model(model, lora_config)
        trainable, total = self.peft_model.get_nb_trainable_parameters()
        print(f"[LoRA] Injected adapters: {trainable:,} trainable / {total:,} total params "
              f"({100 * trainable / total:.2f}%)")
        return self.peft_model

    def disable_lora(self):
        """Disable LoRA for base model forward pass (scoring)."""
        if self.peft_model is not None:
            self.peft_model.disable_adapter_layers()

    def enable_lora(self):
        """Enable LoRA for adapted model forward pass (training)."""
        if self.peft_model is not None:
            self.peft_model.enable_adapter_layers()

    def get_trainable_params(self):
        """Return iterator of trainable (LoRA) parameters."""
        if self.peft_model is None:
            return []
        return [p for p in self.peft_model.parameters() if p.requires_grad]

    def print_trainable_modules(self):
        """Print which modules have LoRA adapters."""
        if self.peft_model is not None:
            self.peft_model.print_trainable_parameters()
