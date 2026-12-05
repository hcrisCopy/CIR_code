"""Plain LoRA on the shared Qwen3-VL-Embedding encoder."""

import argparse

from peft import LoraConfig, inject_adapter_in_model

from model import CIRModel


ATTENTION = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
MLP = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
PROJECTIONS = {"all-linear": ATTENTION + MLP, "attention": ATTENTION}
# The vision tower keeps Q/K/V in one fused projection and splits its MLP in two; its names are
# relative to `backbone.visual`, not to the decoder. Every previous run only adapted the decoder,
# so these are the modules that never moved under a retrieval objective.
VISION = ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2")
STAGES = {"all-linear": "plain_lora_all_linear", "attention": "plain_lora", "vision": "plain_lora_vision"}


def add_lora_targets(parser):
    parser.add_argument("--lora-targets", choices=tuple(STAGES), default=argparse.SUPPRESS,
                        help="Plain LoRA targets: decoder all-linear (default), decoder attention, or vision tower.")


def adapter_stage(args):
    """Resolve the default once and keep legacy attention runs in their original directory."""
    if args.mode != "plain_lora":
        if hasattr(args, "lora_targets"):
            raise ValueError("--lora-targets is only supported with --mode plain_lora.")
        return args.mode
    args.lora_targets = getattr(args, "lora_targets", "all-linear")
    if args.lora_targets not in STAGES:
        raise ValueError(f"Unknown LoRA targets: {args.lora_targets!r}")
    return STAGES[args.lora_targets]


class PlainLoRA(CIRModel):
    def __init__(self, model_path, mode="plain_lora", lora_rank=8, lora_alpha=16,
                 lora_targets="all-linear"):
        if mode != "plain_lora":
            raise ValueError(f"PlainLoRA requires mode='plain_lora', got {mode!r}")
        if lora_rank < 1 or lora_alpha <= 0:
            raise ValueError("LoRA rank and alpha must be positive")
        if lora_targets not in STAGES:
            raise ValueError(f"Unknown LoRA targets {lora_targets!r}. Expected one of {tuple(STAGES)}.")
        super().__init__(model_path, mode="base")
        self.mode = mode
        self.layer = self.depth
        self.lora_targets = lora_targets
        vision = self.backbone.visual
        language = self.backbone.language_model
        if lora_targets == "vision":
            blocks = self.backbone.config.vision_config.depth
            targets = [f"blocks.{index}.{projection}" for index in range(blocks) for projection in VISION]
            host = vision
        else:
            targets = [f"layers.{index}.{projection}" for index in range(self.depth)
                       for projection in PROJECTIONS[lora_targets]]
            host = language
        config = LoraConfig(r=lora_rank, lora_alpha=lora_alpha, target_modules=targets,
                            lora_dropout=0.0, bias="none")
        inject_adapter_in_model(config, host)

        # Require both adapter matrices at every requested projection and keep their
        # optimizer parameters in FP32 while the original Qwen weights stay frozen.
        for name in targets:
            projection = host.get_submodule(name)
            projection.lora_A["default"].float()
            projection.lora_B["default"].float()

    def describe(self):
        if self.lora_targets == "vision":
            blocks = self.backbone.config.vision_config.depth
            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.parameters())
            return (f"mode={self.mode} | vision encoder blocks={blocks} ({', '.join(VISION)}) "
                    f"| decoder blocks={self.depth} (frozen) | hidden={self.hidden_size}\n"
                    f"embedding=last valid token after final RMSNorm | LoRA on vision blocks 1..{blocks} "
                    f"({blocks * len(VISION)} projections) | trainable/total parameters={trainable:,}/{total:,}")
        projections = PROJECTIONS[self.lora_targets]
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return (f"mode={self.mode} | vision encoder blocks={self.backbone.config.vision_config.depth} (frozen) "
                f"| decoder blocks={self.depth} | decoder HS levels={self.depth + 1} | hidden={self.hidden_size}\n"
                f"embedding=last valid token after final RMSNorm | LoRA blocks=1..{self.depth} "
                f"| {self.lora_targets} ({len(projections) * self.depth} projections): {', '.join(projections)} "
                f"| trainable/total parameters={trainable:,}/{total:,}")
