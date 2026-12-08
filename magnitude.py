"""Query construction: read the reference, then decide how far each word moves.

The coarse query is a CLIP4Cir-style combiner over (reference image vector, pooled text
vector). On top of it lies one additive term with a zero-initialised head, so training
starts exactly at the combiner baseline and every gain is an addition, never a reshuffle.

The text tower arrives as a `backbone.ClipTower`, so this file only sees token tensors.
"""

import torch
import torch.nn.functional as F
from torch import nn

from parts import PartRefine, pool_adjacency
from predict import EditPredictor


class Combiner(nn.Module):
    """CLIP4Cir combiner: convex combination plus a learned residual mixture."""

    def __init__(self, dim, hidden=1536, dropout=0.5):
        super().__init__()
        wide = 4 * dim
        self.image = nn.Linear(dim, wide)
        self.text = nn.Linear(dim, wide)
        self.branch_scale = nn.Sequential(nn.Linear(2 * wide, hidden), nn.ReLU(True),
                                          nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.branch_mix = nn.Sequential(nn.Linear(2 * wide, hidden), nn.ReLU(True),
                                        nn.Dropout(dropout), nn.Linear(hidden, dim))

    def forward(self, image, text):
        joined = torch.cat([F.relu(self.image(image)), F.relu(self.text(text))], dim=-1)
        scale = torch.sigmoid(self.branch_scale(joined))
        return (1.0 - scale) * image + scale * text + self.branch_mix(joined)


class MagnitudeHead(nn.Module):
    """One scalar per instruction word: how far to move along this word, given the reading."""

    def __init__(self, dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * dim + 2, hidden), nn.ReLU(True),
                                 nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, word, reading, centered, pooled):
        """word: [B, T, D]; reading/centered: [B, T]; pooled: [B, D]."""
        pooled = pooled[:, None, :].expand(-1, word.shape[1], -1)
        feature = torch.cat([word, pooled, reading[..., None], centered[..., None]], dim=-1)
        return self.net(feature).squeeze(-1)


class OursModel(nn.Module):
    """Text tower plus the light heads. Image features always come from the asset pool."""

    def __init__(self, clip, train_text=False, hidden=1536, head_hidden=256, dropout=0.5):
        super().__init__()
        self.clip = clip
        self.dim = clip.dim
        self.combiner = Combiner(clip.dim, hidden, dropout)
        self.magnitude = MagnitudeHead(clip.dim, head_hidden)
        self.part = PartRefine(clip.dim)
        self.edit = EditPredictor(clip.dim)
        self.train_text = bool(train_text)
        self.clip.set_text_trainable(self.train_text)
        self.clip.set_vision_trainable(False)

    def encode_text(self, captions, device):
        return self.clip.encode_text(captions, device)

    def predict_scope(self, word, mask, ref_ptok, ref_desc, pooled):
        """Predict the scope of this edit from the reference only.

        Returns b [B,K], M [B,K,K], semantics [B,K,D], reference part tokens [B,K,D].
        """
        ref_part = self.part(F.normalize(ref_ptok, dim=-1))
        adjacency = pool_adjacency(F.normalize(ref_desc, dim=-1))
        budget, propagate, semantics, _ = self.edit(word, mask, ref_part, pooled, adjacency)
        return budget, propagate, semantics, ref_part

    def forward(self, reference, captions, device):
        """reference: [B, D] CLIP image vectors. Returns q0, word, mask, pooled."""
        reference = F.normalize(reference, dim=-1)
        word, mask, pooled = self.encode_text(captions, device)
        base = self.combiner(reference, pooled)

        reading = torch.einsum("bd,btd->bt", reference, word)
        valid = mask.to(reading.dtype)
        total = valid.sum(-1, keepdim=True).clamp_min(1)
        mean = (reading * valid).sum(-1, keepdim=True) / total
        variance = (((reading - mean) ** 2) * valid).sum(-1, keepdim=True) / total
        centered = (reading - mean) / variance.sqrt().clamp_min(1e-4)

        delta = self.magnitude(word, reading, centered, pooled) * valid
        correction = torch.einsum("bt,btd->bd", delta, word)
        return F.normalize(base + correction, dim=-1), word, mask, pooled

    def describe(self):
        total = sum(p.numel() for p in self.parameters())
        trained = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return (f"Ours | dim={self.dim} | text tower "
                f"{'trained' if self.train_text else 'frozen'} | "
                f"params {total / 1e6:.1f}M, trainable {trained / 1e6:.1f}M")

    def trainable_state(self):
        return {name: param.detach().cpu() for name, param in self.named_parameters()
                if param.requires_grad}

    def load_trainable_state(self, state):
        current = {name: param for name, param in self.named_parameters() if param.requires_grad}
        missing = sorted(set(current) - set(state))
        extra = sorted(set(state) - set(current))
        if missing or extra:
            raise ValueError(f"Checkpoint keys do not match the model: missing={missing[:3]}, "
                             f"extra={extra[:3]}")
        for name, param in current.items():
            saved = state[name]
            if saved.shape != param.shape:
                raise ValueError(f"{name}: checkpoint {tuple(saved.shape)} vs model {tuple(param.shape)}")
            param.data.copy_(saved.to(param.device))
        return len(current)
