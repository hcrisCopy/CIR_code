"""Score native and visual-merger representations with the frozen Qwen backbone."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from sr_lka.encoder import FrozenReadout
from sr_lka.model import WeightedPlane


class VisualHead(nn.Module):
    """The single-vector specialization of the region matching experiment."""

    def __init__(self, hidden, rank):
        super().__init__()
        self.image = nn.Linear(hidden, rank, bias=False)
        self.edit = nn.Linear(hidden, rank, bias=False)
        self.gate = nn.Linear(2 * rank, rank)

    def visual(self, native):
        return F.normalize(self.image(native), dim=-1)

    def compose(self, edit, reference):
        language = F.normalize(self.edit(F.normalize(edit, dim=-1)), dim=-1)
        keep = self.gate(torch.cat((language, reference), dim=-1)).sigmoid()
        return F.normalize(language + keep * reference, dim=-1)


@torch.no_grad()
def native_merger(model, paths):
    """Read the single-image terminal embedding and pre-LLM merger tokens in one forward."""
    captured = []
    hook = model.backbone.visual.register_forward_hook(lambda _m, _a, out: captured.append(out[0]))
    try:
        _, _, _, layout, native = model._read_states(paths, None, final_only=True)
    finally:
        hook.remove()
    if len(captured) != 1 or captured[0].ndim != 2 or captured[0].size(1) != native.size(1):
        raise ValueError("Qwen must return exactly one merged visual-token sequence per batch")
    sizes = layout.visual.valid.sum(1).tolist()
    pooled = torch.stack([row.float().mean(0) for row in captured[0].split(sizes)])
    return F.normalize(native, dim=1), F.normalize(pooled, dim=1)


class VisionRetrievalEncoder(FrozenReadout):
    def __init__(self, model_path, mode, architecture, layer, dim, score_width, rank, weight, view):
        super().__init__(model_path, layer)
        if (mode, architecture, layer, self.depth) != ("sr_lka", "vision_retrieval", 14, 28):
            raise ValueError("Expected a trained vision retrieval head on Qwen layers 14 and 28")
        if view not in {"llm_global", "merger_mean"} or rank <= 0 or not math.isfinite(weight) or weight <= 0:
            raise ValueError("Invalid visual retrieval configuration")
        self.view = view
        self.weight = weight
        self.global_head = WeightedPlane(self.hidden_size, dim, score_width)
        self.visual_head = VisualHead(self.hidden_size, rank)
        self.hidden_size += rank + 1

    def load_adapter_state(self, weights):
        if set(weights) != {"global_head", "visual_head"}:
            raise ValueError("Expected both the aligned-token head and the visual retrieval head")
        self.global_head.load_state_dict(weights["global_head"], strict=True)
        self.visual_head.load_state_dict(weights["visual_head"], strict=True)

    def image_views(self, paths):
        if self.view == "merger_mean":
            native, visual = native_merger(self, paths)
        else:
            native = F.normalize(super().encode_gallery(paths), dim=1)
            visual = native
        return native, self.visual_head.visual(visual)

    def encode_gallery(self, image_paths):
        native, visual = self.image_views(image_paths)
        pad = (1. - visual.square().sum(1, keepdim=True)).clamp_min(0.).sqrt()
        return torch.cat((native, visual, pad), 1)

    def encode_query(self, image_paths, edits):
        q0, late, early, mask = self.read_edit_layers(image_paths, edits)
        native, reference = self.image_views(image_paths)
        edit = self.global_head.pool_edit(q0, native, late, early, mask)
        query = F.normalize(self.global_head.plane(q0, native, edit), dim=1)
        visual = self.visual_head.compose(edit, reference)
        return torch.cat((query, self.weight * visual, torch.zeros_like(visual[:, :1])), 1)

    def describe(self):
        params = sum(p.numel() for head in (self.global_head, self.visual_head) for p in head.parameters())
        return f"SR-LKA | frozen Qwen, {self.view} | adapter parameters={params:,} | width={self.hidden_size}"
