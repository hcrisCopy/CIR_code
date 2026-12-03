"""SR-LKA with the aligned edit-token readout and a separate text-only query view."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from model import INSTRUCTION
from sr_lka.encoder import FrozenReadout
from sr_lka.model import WeightedPlane


class TextViewHead(nn.Module):
    """Low-rank scoring head; its state names match the original two-view experiment."""

    def __init__(self, hidden, rank):
        super().__init__()
        if rank < 2 or rank % 2:
            raise ValueError('Dual-view rank must be a positive even number')
        self.image = nn.Linear(hidden, rank, bias=False)
        self.first = nn.Linear(hidden, rank, bias=False)
        self.second = nn.Linear(hidden, rank, bias=False)
        nn.init.zeros_(self.first.weight)
        nn.init.zeros_(self.second.weight)
        self.scale = math.sqrt(hidden)

    def visual(self, native_unit):
        return F.normalize(self.image(native_unit), dim=1)

    def weights(self, edit_unit, text_unit, reference_visual):
        base1, slope1 = self.first(edit_unit * self.scale).chunk(2, dim=1)
        base2, slope2 = self.second(text_unit * self.scale).chunk(2, dim=1)
        source = torch.tanh(reference_visual * math.sqrt(reference_visual.size(1)))
        weights = torch.cat((base1, base2), dim=1) + source * torch.cat((slope1, slope2), dim=1)
        return weights / weights.norm(dim=1, keepdim=True).clamp_min(1.)


def text_unit(model, edits):
    # The official Qwen3VLEmbedder.process text-only path uses the same processor and backbone.
    chats = [[{'role': 'system', 'content': [{'type': 'text', 'text': INSTRUCTION}]},
              {'role': 'user', 'content': [{'type': 'text', 'text': edit or 'NULL'}]}] for edit in edits]
    prompts = model.processor.apply_chat_template(chats, tokenize=False, add_generation_prompt=True)
    inputs = model.processor(text=prompts, padding=True, truncation=True, max_length=8192,
                            do_resize=False, return_tensors='pt').to(model.backbone.device)
    hidden = model.backbone(**inputs, return_dict=True).last_hidden_state
    mask = inputs.attention_mask
    last = mask.size(1) - 1 - mask.flip(1).long().argmax(1)
    pooled = hidden[torch.arange(len(edits), device=hidden.device), last]
    # Official first normalization is in native BF16; the training head consumed FP32 unit rows.
    return F.normalize(F.normalize(pooled, dim=1).float(), dim=1)


class DualViewEncoder(FrozenReadout):
    def __init__(self, model_path, mode, architecture, layer, dim, score_width, rank, beta):
        super().__init__(model_path, layer)
        if (mode, architecture, layer, self.depth) != ('sr_lka', 'dual_view', 14, 28):
            raise ValueError('Expected an SR-LKA dual-view checkpoint with Qwen layers 14 and 28')
        if not math.isfinite(beta) or beta <= 0:
            raise ValueError('The dual-view score bound must be positive and finite')
        self.global_head = WeightedPlane(self.hidden_size, dim, score_width)
        self.view_head = TextViewHead(self.hidden_size, rank)
        self.hidden_size += rank + 1
        self.beta = beta

    def load_adapter_state(self, weights):
        if set(weights) != {'global_head', 'view_head'}:
            raise ValueError('Expected both the aligned-token head and the dual-view scoring head')
        self.global_head.load_state_dict(weights['global_head'], strict=True)
        self.view_head.load_state_dict(weights['view_head'], strict=True)

    def encode_gallery(self, image_paths):
        native = F.normalize(super().encode_gallery(image_paths), dim=1)
        visual = self.view_head.visual(native)
        # Every gallery row has norm sqrt(2), so cosine ranking preserves the additive training score.
        pad = (1. - visual.square().sum(1, keepdim=True)).clamp_min(0.).sqrt()
        return torch.cat((native, visual, pad), dim=1)

    def encode_query(self, image_paths, edits):
        q0, late, early, mask = self.read_edit_layers(image_paths, edits)
        reference = F.normalize(super().encode_gallery(image_paths), dim=1)
        edit = self.global_head.pool_edit(q0, reference, late, early, mask)
        query = F.normalize(self.global_head.plane(q0, reference, edit), dim=1)
        weights = self.view_head.weights(F.normalize(edit, dim=1), text_unit(self, edits),
                                         self.view_head.visual(reference))
        return torch.cat((query, self.beta * weights, torch.zeros_like(weights[:, :1])), dim=1)

    def describe(self):
        total = sum(p.numel() for head in (self.global_head, self.view_head) for p in head.parameters())
        return f'SR-LKA (dual view) | frozen Qwen | adapter parameters={total:,} | embedding width={self.hidden_size}'
