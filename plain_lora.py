"""Plain attention LoRA on the shared Qwen3-VL-Embedding query and gallery encoder."""

from peft import LoraConfig, inject_adapter_in_model

from model import CIRModel


class PlainLoRA(CIRModel):
    def __init__(self, model_path, mode="plain_lora", lora_rank=8, lora_alpha=16):
        if mode != "plain_lora":
            raise ValueError(f"PlainLoRA requires mode='plain_lora', got {mode!r}")
        if lora_rank < 1 or lora_alpha <= 0:
            raise ValueError("LoRA rank and alpha must be positive")
        super().__init__(model_path, mode="base")
        self.mode = mode
        self.layer = self.depth
        language = self.backbone.language_model
        targets = [
            f"layers.{index}.self_attn.{projection}"
            for index in range(self.depth)
            for projection in ("q_proj", "k_proj", "v_proj", "o_proj")
        ]
        config = LoraConfig(r=lora_rank, lora_alpha=lora_alpha, target_modules=targets,
                            lora_dropout=0.0, bias="none")
        inject_adapter_in_model(config, language)

        # Require both adapter matrices at every requested projection and keep their
        # optimizer parameters in FP32 while the original Qwen weights stay frozen.
        for name in targets:
            projection = language.get_submodule(name)
            projection.lora_A["default"].float()
            projection.lora_B["default"].float()
