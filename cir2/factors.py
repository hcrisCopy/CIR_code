"""One score, two datasets: per-factor state composition with a keep/edit gate.

The whole composition is four lines:

    z_f(x) = LN(W_z · softmax_i(p_fᵀ k_i(x)/√d) · v_i(x))      factor f of an image
    h_f(m) = LN(W_h · softmax_i(r_fᵀ k_i(m)/√d) · v_i(m))      factor f of an edit text
    u_f    = tanh(W_u [h_f ; z_f(r)])                          what the edit turns f into
    g_f    = σ(w_gᵀ [h_f ; z_f(r) ; h_f ⊙ z_f(r)])             how much f is edited
    e_f    = normalize( (1−g_f)·z_f(r) + g_f·u_f )             target state of f
    s(c)   = (1/F) Σ_f ⟨ e_f , z_f(c) ⟩                        one inner product

Why this shape rather than a fused global vector:

* The same factor basis `p_f` defines what factor f means for images, and `r_f` what it means for
  text, so ``⟨e_f, z_f(c)⟩`` compares like with like. No cross-modal alignment head is needed, which
  is what COMBINER's unified-prototype module exists to provide.
* ``g_f`` is a convex weight, not a score correction. ``g_f → 0`` reproduces the reference's own
  factor and ``g_f → 1`` hands the factor entirely to the text, so both ends are interpretable and
  the middle is continuous. It is the same object as COMBINER's per-slot remaining map, but it acts
  on the state rather than on the score, so no second scale is introduced.
* No dataset-specific branch: the scoring function takes (reference, text, candidate) and returns a
  number. CIRR's subset metric is a subset of the same ranking, not a different readout.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def masked_softmax(logits, mask, dim):
    """Softmax over the token axis, with one mask row shared by every factor row.

    logits is [B, F, N] and mask is [B, N]. The check is explicit rather than broadcast-based: a
    silent mismatch here would zero the wrong axis and still look plausible.
    """
    if logits.ndim != 3 or mask.ndim != 2:
        raise ValueError(f"expected logits [B,F,N] and mask [B,N], got "
                         f"{tuple(logits.shape)} and {tuple(mask.shape)}")
    if logits.shape[0] != mask.shape[0] or logits.shape[-1] != mask.shape[1]:
        raise ValueError(f"mask {tuple(mask.shape)} does not match logits {tuple(logits.shape)}")
    if dim != 2:
        raise ValueError("factor attention is masked on the token axis only")
    filled = logits.masked_fill(~mask[:, None, :], torch.finfo(logits.dtype).min)
    weight = filled.softmax(dim)
    # A row without any valid position must be exactly zero, never uniform.
    return weight * mask[:, None, :].to(weight.dtype)


class FactorComposer(nn.Module):
    def __init__(self, hidden=2048, factors=16):
        super().__init__()
        self.hidden, self.factors = hidden, factors
        self.image_query = nn.Parameter(torch.randn(factors, hidden) / math.sqrt(hidden))
        self.text_query = nn.Parameter(torch.randn(factors, hidden) / math.sqrt(hidden))
        self.image_value = nn.Linear(hidden, hidden, bias=False)
        self.text_value = nn.Linear(hidden, hidden, bias=False)
        self.image_norm = nn.LayerNorm(hidden)
        self.text_norm = nn.LayerNorm(hidden)
        self.edit_state = nn.Linear(2 * hidden, hidden)
        self.gate = nn.Linear(3 * hidden, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.scale = 1.0 / math.sqrt(hidden)

    def image_factors(self, tokens, mask):
        """[B,N,D] tokens and [B,N] mask -> [B,F,D] unit-norm factor states."""
        if tokens.shape[-1] != self.hidden:
            raise ValueError(f"expected {self.hidden} hidden units, got {tokens.shape[-1]}")
        value = self.image_norm(self.image_value(tokens.float()))
        logits = torch.einsum("fd,bnd->bfn", self.image_query, value) * self.scale
        attention = masked_softmax(logits, mask, dim=2)
        return F.normalize(torch.einsum("bfn,bnd->bfd", attention, value), dim=-1)

    def text_factors(self, tokens, mask):
        if tokens.shape[-1] != self.hidden:
            raise ValueError(f"expected {self.hidden} hidden units, got {tokens.shape[-1]}")
        value = self.text_norm(self.text_value(tokens.float()))
        logits = torch.einsum("fd,bld->bfl", self.text_query, value) * self.scale
        attention = masked_softmax(logits, mask, dim=2)
        return F.normalize(torch.einsum("bfl,bld->bfd", attention, value), dim=-1)

    def compose(self, reference_factors, edit_factors):
        """Keep/edit gate over the reference's own factors.

        Returns the normalised target state, the gate and the ungated edit proposal. The proposal is
        returned because the orthogonality term needs both halves separately: the kept part and the
        edited part must not describe the same direction.
        """
        pair = torch.cat((edit_factors, reference_factors), dim=-1)
        proposal = torch.tanh(self.edit_state(pair))
        gate = torch.sigmoid(self.gate(torch.cat((pair, edit_factors * reference_factors), dim=-1)))
        gate = gate.squeeze(-1)
        state = (1.0 - gate)[..., None] * reference_factors + gate[..., None] * proposal
        return F.normalize(state, dim=-1), gate, proposal

    def score(self, state, candidate_factors):
        """state [B,F,D] against candidate_factors [C,F,D] -> [B,C], summed over factors."""
        if state.shape[1] != candidate_factors.shape[1]:
            raise ValueError("factor counts differ between query and candidate")
        values = torch.einsum("bfd,cfd->bcf", state, candidate_factors).mean(-1)
        if not torch.isfinite(values).all():
            raise ValueError("non-finite factor score")
        return values

    def count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class FactorDecoder(nn.Module):
    """Auxiliary: reconstruct the target's patch features from the composed factors.

    This is the only term that forces `e_f` to encode what the target looks like, instead of only
    which attributes the text mentions.
    """

    def __init__(self, hidden=2048, factors=16, layers=1):
        super().__init__()
        self.factors, self.hidden = factors, hidden
        self.grid = nn.Parameter(torch.randn(49, hidden) / math.sqrt(hidden))
        block = nn.TransformerEncoderLayer(d_model=hidden, nhead=8, dim_feedforward=hidden * 2,
                                           batch_first=True, norm_first=True,
                                           dropout=0.0, activation="gelu")
        self.encoder = nn.TransformerEncoder(block, num_layers=layers)
        self.head = nn.Linear(hidden, hidden, bias=False)

    def forward(self, state):
        """[B,F,D] -> [B,49,D] predicted coarse target features."""
        if state.shape[1] != self.factors:
            raise ValueError("state has the wrong factor count")
        tokens = torch.cat((state, self.grid[None].expand(state.shape[0], -1, -1)), dim=1)
        return self.head(self.encoder(tokens)[:, self.factors:])
