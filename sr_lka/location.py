"""Predict a target's coordinates in a gallery basis fitted on training images."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from sr_lka.dual_view import TextViewHead, text_unit
from sr_lka.encoder import FrozenReadout
from sr_lka.model import WeightedPlane


class TargetLocation(nn.Module):
    def __init__(self, hidden, width):
        super().__init__()
        self.edit = nn.Linear(2 * hidden + width, 192)
        self.mean = nn.Linear(192, width)
        nn.init.zeros_(self.mean.weight)
        nn.init.zeros_(self.mean.bias)

    def forward(self, words, text, reference):
        scale = math.sqrt(words.size(1))
        features = torch.cat((words * scale, text * scale, reference), dim=1)
        return self.mean(F.gelu(self.edit(features)))


def affine_basis(basis, variant):
    """Express the cached coordinate operation as xP + vV + offset."""
    if variant == 'location':
        return dict(native=basis['axes'], offset=-basis['mean'] @ basis['axes'])
    p, center = basis['axes'], basis['center']
    if variant == 'native':
        return dict(native=p, offset=-center @ p)
    if variant not in {'raw', 'residual'}:
        raise ValueError(f'Unknown training basis {variant}')
    p = p[:, p.size(1)//2:]
    v = basis['vaxes']
    coupling = torch.zeros_like(v) if variant == 'raw' else -basis['weight'] / basis['std']
    if variant == 'residual':
        v = v / basis['std']
    p = torch.cat((p, coupling), dim=1)
    v = torch.cat((torch.zeros_like(v), v), dim=1)
    return dict(native=p, visual=v, offset=-center @ p - basis['vcenter'] @ v)


def image_vectors(model, paths, include_vision):
    """Read terminal embedding and the visual tower's merged patches in one forward."""
    if not include_vision:
        return F.normalize(FrozenReadout.encode_gallery(model, paths), dim=1), None
    inputs, layout = model._inputs(paths, None)
    captured = []
    handle = model.backbone.visual.merger.register_forward_hook(
        lambda _module, _args, merged: captured.append(merged))
    try:
        outputs = model.backbone(**inputs, use_cache=False, return_dict=True)
    finally:
        handle.remove()
    sizes = layout.visual.valid.sum(1).tolist()
    if len(captured) != 1 or captured[0].shape != (sum(sizes), outputs.last_hidden_state.size(-1)):
        raise ValueError('Image merge tokens do not match the image batch layout')
    mean = torch.stack([tokens.float().mean(0) for tokens in captured[0].split(sizes)])
    rows = torch.arange(len(paths), device=mean.device)
    terminal = outputs.last_hidden_state[rows, layout.terminal]
    return F.normalize(F.normalize(terminal, dim=1).float(), dim=1), F.normalize(mean, dim=1)


class LocationEncoder(FrozenReadout):
    def __init__(self, model_path, mode, architecture, layer, dim, score_width, rank, beta,
                 variant, width, weight):
        super().__init__(model_path, layer)
        if ((mode, architecture, layer, self.depth) != ('sr_lka', 'target_location', 14, 28)
                or variant not in {'location', 'native', 'raw', 'residual'} or width < 1):
            raise ValueError('Invalid SR-LKA target-location checkpoint')
        self.variant = variant
        self.include_vision = variant in {'raw', 'residual'}
        self.beta = beta
        self.coefficient = weight / math.sqrt(width)
        hidden = self.hidden_size
        self.global_head = WeightedPlane(hidden, dim, score_width)
        self.view_head = TextViewHead(hidden, rank) if variant != 'location' else None
        self.location_head = TargetLocation(hidden, width)
        self.register_buffer('native', torch.empty(hidden, width))
        self.register_buffer('offset', torch.empty(width))
        self.register_buffer('visual', torch.empty(hidden, width) if self.include_vision else None)
        self.hidden_size += (rank + 1 if self.view_head else 0) + (hidden if self.include_vision else 0)

    def load_adapter_state(self, weights):
        heads = {'global_head': self.global_head, 'location_head': self.location_head}
        if self.view_head is not None:
            heads['view_head'] = self.view_head
        if set(weights) != set(heads) | {'basis'}:
            raise ValueError('Target-location checkpoint has missing or unexpected components')
        for key, head in heads.items():
            head.load_state_dict(weights[key], strict=True)
        expected = {'native', 'offset'} | ({'visual'} if self.include_vision else set())
        if weights['basis'].keys() != expected:
            raise ValueError('Gallery basis does not match the location head')
        for key, value in weights['basis'].items():
            dst = getattr(self, key)
            if dst.shape != value.shape or value.dtype != torch.float32 or not value.isfinite().all():
                raise ValueError(f'Invalid fitted gallery basis {key}')
            dst.copy_(value)

    def encode_gallery(self, image_paths):
        native, visual = image_vectors(self, image_paths, self.include_vision)
        parts = [native]
        if self.view_head is not None:
            projected = self.view_head.visual(native)
            pad = (1. - projected.square().sum(1, keepdim=True)).clamp_min(0.).sqrt()
            parts.extend((projected, pad))
        if self.include_vision:
            parts.append(visual)
        return torch.cat(parts, dim=1)

    def encode_query(self, image_paths, edits):
        q0, late, early, mask = self.read_edit_layers(image_paths, edits)
        reference, visual = image_vectors(self, image_paths, self.include_vision)
        edit = self.global_head.pool_edit(q0, reference, late, early, mask)
        query = F.normalize(self.global_head.plane(q0, reference, edit), dim=1)
        words, text = F.normalize(edit, dim=1), text_unit(self, edits)
        coords = reference @ self.native + self.offset
        if self.include_vision:
            coords = coords + visual @ self.visual
        location = self.coefficient * self.location_head(words, text, coords)
        # The omitted location·offset is constant across candidates for this query.
        parts = [query + location @ self.native.T]
        if self.view_head is not None:
            scores = self.beta * self.view_head.weights(words, text, self.view_head.visual(reference))
            parts.extend((scores, torch.zeros_like(scores[:, :1])))
        if self.include_vision:
            parts.append(location @ self.visual.T)
        return torch.cat(parts, dim=1)

    def describe(self):
        learned = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return f'SR-LKA target location ({self.variant}) | head parameters={learned:,} | width={self.hidden_size}'
