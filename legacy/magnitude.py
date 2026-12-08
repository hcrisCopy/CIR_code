"""Query construction: read the reference, then decide how far each word moves.

Three parts, in increasing order of what they add over the published baselines:

  * `Combiner`      CLIP4Cir's combiner, copied line for line from `src/combiner.py`
                    (projection -> 8x hidden -> residual with a scalar gate -> normalize,
                    logit scale 100). This is the coarse query and the thing we must not
                    reimplement from memory.
  * `PrototypeQuery` COMBINER's `SAA` (TIP'26, `model.py`) applied to (reference part tokens,
                    instruction tokens). Same module, same shapes as `compose_SAA`, but the
                    reference side is our part tokens, so each prototype answers "what should
                    this part read as after the edit". Reached through a zero-initialised
                    gate, so a fresh run is exactly the combiner.
  * `MagnitudeHead` one scalar per word: how far to move along it.

The text tower arrives as a `backbone.ClipTower`, so this file only sees token tensors.
"""

import torch
import torch.nn.functional as F
from torch import nn

from parts import PartRefine, pool_adjacency
from predict import EditPredictor
from spec import PARTS


class Combiner(nn.Module):
    """CLIP4Cir's combiner, verbatim from the authors' `src/combiner.py`.

    Everything here is theirs: the two projection layers with relu and dropout, the hidden
    layer, the residual `out + s * text + (1 - s) * image` with a *scalar* sigmoid gate, the
    final `normalize`, and `logit_scale = 100`. Widths follow their defaults, which are
    relative to the CLIP feature dim: `projection_dim = 4 * d`, `hidden_dim = 8 * d`
    (`combiner_train.py`: 640 * 4 and 640 * 8 for RN50x4).

    An earlier version of this file used a self-invented per-dimension gate with no residual.
    That made every comparison unreadable: a gap to CLIP4Cir could always be blamed on the
    combiner instead of on what we add.
    """

    def __init__(self, dim, dropout=0.5):
        super().__init__()
        projection = 4 * dim
        hidden = 8 * dim
        self.text_projection_layer = nn.Linear(dim, projection)
        self.image_projection_layer = nn.Linear(dim, projection)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.combiner_layer = nn.Linear(projection * 2, hidden)
        self.output_layer = nn.Linear(hidden, dim)
        self.dropout3 = nn.Dropout(dropout)
        self.dynamic_scalar = nn.Sequential(nn.Linear(projection * 2, hidden), nn.ReLU(),
                                            nn.Dropout(dropout), nn.Linear(hidden, 1),
                                            nn.Sigmoid())
        self.logit_scale = 100

    def forward(self, image, text):
        text_projected = self.dropout1(F.relu(self.text_projection_layer(text)))
        image_projected = self.dropout2(F.relu(self.image_projection_layer(image)))
        raw = torch.cat((text_projected, image_projected), -1)
        combined = self.dropout3(F.relu(self.combiner_layer(raw)))
        scalar = self.dynamic_scalar(raw)
        output = self.output_layer(combined) + scalar * text + (1 - scalar) * image
        return F.normalize(output, dim=-1)


class SAA(nn.Module):
    """COMBINER's Self-Attention Aggregation, verbatim from `TIP26-COMBINER/model.py`.

    `fc1: d -> d/2`, `fc2: d/2 -> K`, softmax over the *token* axis, K prototypes out. No bias,
    no layernorm, 0.53M parameters at d=1024. It is a learned soft assignment of each
    prototype to a subset of tokens, which is exactly the granularity CIR needs: an
    instruction names a few attributes, not a whole image.

    One deviation, and only one: a token mask. COMBINER tokenizes with a fixed length and
    lets padding participate; we build the token sequence at run time, so padded words must
    not become prototypes. `-1e4` instead of `-inf` keeps an all-padding row (empty caption)
    finite: it degrades to a uniform average instead of a NaN.
    """

    def __init__(self, dim, num_proto):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim // 2, bias=False)
        self.fc2 = nn.Linear(dim // 2, num_proto, bias=False)

    def forward(self, token, token_mask=None):
        logits = self.fc2(torch.tanh(self.fc1(token))).transpose(1, 2)  # [B, K, T]
        if token_mask is not None:
            logits = logits.masked_fill(~token_mask[:, None, :], -1e4)
        return torch.matmul(logits.softmax(-1), token)  # [B, K, d]


class PrototypeQuery(nn.Module):
    """`SAA` over (reference part tokens, instruction tokens) -> K part prototypes.

    COMBINER concatenates the reference and modifier prototypes and runs `compose_SAA` over
    the pair. We keep the module and the shape, and change only the input: the reference
    side is our per-part CLIP tokens instead of one global vector. So prototype k is "what
    part k should read as once the words are applied", conditioned on the reference part and
    on the words at the same time - the same objects that later score a candidate.
    """

    def __init__(self, dim, parts=PARTS):
        super().__init__()
        self.saa = SAA(dim, parts)

    def forward(self, ref_part, word, word_mask):
        """ref_part [B,K,d] unit; word [B,T,d]; word_mask [B,T] bool. Returns [B,K,d] unit."""
        token = torch.cat([ref_part, word], dim=1)
        part_mask = torch.ones(ref_part.shape[:2], dtype=torch.bool, device=ref_part.device)
        proto = self.saa(token, torch.cat([part_mask, word_mask], dim=1))
        return F.normalize(proto, dim=-1)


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
        self.combiner = Combiner(clip.dim, dropout)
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
