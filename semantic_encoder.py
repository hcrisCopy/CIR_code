"""Frozen Qwen readouts for semantic-change training and single-pass retrieval."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from model import CIRModel
from semantic_change import PlainAdapter, SemanticAdapter


def fixed_projection(hidden_size: int, dim: int) -> Tensor:
    """Seeded orthonormal columns shared by all three image/text branches."""
    if not 1 <= dim <= hidden_size:
        raise ValueError("Projection dimension must be between one and the hidden size.")
    matrix = torch.empty(hidden_size, dim, device="cpu", dtype=torch.float32)
    return nn.init.orthogonal_(matrix, generator=torch.Generator(device="cpu").manual_seed(42))


def language_summary(text: Tensor, text_mask: Tensor, eos: Tensor) -> Tensor:
    """Give the mean edit and the contextual EOS equal weight; empty edits contain only EOS."""
    counts = text_mask.sum(1, keepdim=True)
    words = text.float().masked_fill(~text_mask[..., None], 0).sum(1) / counts.clamp_min(1)
    return torch.where(counts > 0, 0.5 * (words + eos.float()), eos.float())


class FrozenReadout(CIRModel):
    """Read native Qwen states without modifying its decoder, prompts or gallery."""

    def __init__(self, model_path, layer, visual_dim):
        super().__init__(model_path, mode="base")
        if not 1 <= layer <= self.depth:
            raise ValueError(f"Readout layer must be between 1 and {self.depth}, got {layer}")
        self.read_layer = layer
        self.register_buffer("projection", fixed_projection(self.hidden_size, visual_dim))

    @torch.no_grad()
    def _readout(self, image_paths, edits):
        inputs, layout = self._inputs(image_paths, edits)
        selected = []
        hook = None
        if self.read_layer < self.depth:
            # The next block's input includes the preceding block's DeepStack addition.
            def capture(_module, args):
                selected.append(args[0])

            hook = self.backbone.language_model.layers[self.read_layer].register_forward_pre_hook(capture)
        try:
            final = self.backbone(**inputs, use_cache=False, return_dict=True).last_hidden_state
        finally:
            if hook is not None:
                hook.remove()
        hidden = final if self.read_layer == self.depth else selected[0]
        rows = torch.arange(len(image_paths), device=final.device)
        q0 = F.normalize(final[rows, layout.terminal], dim=-1).float()
        visual = layout.visual.read(hidden) @ self.projection
        if edits is None:
            valid = layout.visual.valid
            mean = visual.masked_fill(~valid[..., None], 0).sum(1) / valid.sum(1, keepdim=True)
            return {"mean": mean, "target": q0}
        # Match the on-disk token precision in both cached training and live evaluation.
        text = (layout.edit.read(hidden) @ self.projection).bfloat16()
        eos = hidden[rows, layout.terminal].float() @ self.projection
        return {"q0": q0, "visual": visual.bfloat16(), "visual_mask": layout.visual.valid,
                "text": text, "text_mask": layout.edit.valid, "eos": eos,
                "language": language_summary(text.float(), layout.edit.valid, eos)}

    def query_features(self, image_paths, edits):
        return self._readout(image_paths, edits)

    def image_features(self, image_paths):
        return self._readout(image_paths, None)


class SemanticEncoder(FrozenReadout):
    """Evaluation wrapper. The native gallery path is inherited unchanged."""

    def __init__(self, model_path, mode, layer, visual_dim, change_rank, slots):
        super().__init__(model_path, layer, visual_dim)
        if mode == "semantic_change":
            self.adapter = SemanticAdapter(self.hidden_size, visual_dim, change_rank, slots)
        elif mode == "frozen_adapter":
            self.adapter = PlainAdapter(self.hidden_size, visual_dim)
        else:
            raise ValueError(f"Unknown frozen-adapter mode: {mode}")
        self.method_name = mode

    @torch.no_grad()
    def load_adapter_state(self, weights):
        projection = weights["projection"]
        if (projection.shape != self.projection.shape or projection.dtype != self.projection.dtype
                or not torch.isfinite(projection).all()):
            raise ValueError("Invalid fixed hidden-state projection in the adapter checkpoint")
        self.projection.copy_(projection)
        self.adapter.load_state_dict(weights["adapter"], strict=True)

    def encode_query(self, image_paths, edits):
        batch = self.query_features(image_paths, edits)
        query, _ = self.adapter(batch["visual"].float(), batch["visual_mask"], batch["text"].float(),
                                batch["text_mask"], batch["eos"], batch["q0"])
        return query

    def describe(self):
        count = sum(p.numel() for p in self.adapter.parameters() if p.requires_grad)
        return (f"{self.method_name} | frozen Qwen, layer {self.read_layer}/{self.depth} "
                f"| external parameters={count:,} | gallery=native Base | hidden={self.hidden_size}")
