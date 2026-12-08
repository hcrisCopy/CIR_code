"""Predict the scope of one edit: which parts move, and how far that movement spreads.

Two structured outputs, both tiny and both readable:

  b [B,K]    how much each part should change, given what the words ask for and what the
             reference already reads there;
  M [B,K,K]  the propagation operator: b goes in, the realised change M b comes out.

Why M: edits propagate. Turning a neckline into a V changes the shoulder line, lengthening a
sleeve changes the silhouette. Existing part-level methods treat parts as independent (one
0/1 mask per component), which cannot express that. M is supervised by the target image, see
train_method.py, and the same operator is used at inference to check a candidate.

Both heads start at the "do nothing" solution: b near zero and M near the identity, so a
fresh run is exactly the per-part-independent baseline and every gain is an addition.
"""

import torch
import torch.nn.functional as F
from torch import nn


class EditPredictor(nn.Module):
    def __init__(self, dim, hidden=512, tau=0.1, diag_bonus=6.0, budget_bias=-4.0):
        super().__init__()
        self.tau = tau
        self.diag_bonus = diag_bonus
        self.budget = nn.Sequential(nn.Linear(2 * dim + 1, hidden), nn.GELU(),
                                    nn.Linear(hidden, 1))
        self.propagate = nn.Sequential(nn.Linear(2 * dim + 1, hidden // 2), nn.GELU(),
                                       nn.Linear(hidden // 2, 1))
        # b starts at sigmoid(-4) ~ 0.018, i.e. "change almost nothing".
        nn.init.zeros_(self.budget[-1].weight)
        nn.init.constant_(self.budget[-1].bias, budget_bias)
        nn.init.zeros_(self.propagate[-1].weight)
        nn.init.zeros_(self.propagate[-1].bias)
        # Readout over the four verification numbers; zero-initialised, so a fresh run
        # starts with rerank = 0 and the fused score is exactly the coarse baseline.
        self.readout = nn.Linear(4, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, word, word_mask, ref_part, pooled, adjacency):
        """word [B,T,D], ref_part [B,K,D] unit, pooled [B,D] unit, adjacency [B,K,K].

        Returns b [B,K], M [B,K,K] row-stochastic, semantics [B,K,D], reading [B,K].
        """
        words = F.normalize(word, dim=-1)
        attention = torch.einsum("bkd,btd->bkt", ref_part, words) / self.tau
        attention = attention.masked_fill(~word_mask[:, None, :], float("-inf")).softmax(-1)

        semantics = torch.einsum("bkt,btd->bkd", attention, words)
        semantics = F.normalize(semantics, dim=-1)
        reading = torch.einsum("bkd,bkt,btd->bk", ref_part, attention, words)

        pooled = pooled[:, None, :].expand(-1, semantics.shape[1], -1)
        budget = torch.sigmoid(self.budget(
            torch.cat([semantics, pooled, reading[..., None]], dim=-1)).squeeze(-1))

        left = semantics[:, :, None, :].expand(-1, -1, semantics.shape[1], -1)
        right = semantics[:, None, :, :].expand(-1, semantics.shape[1], -1, -1)
        pair = torch.cat([left, right, adjacency[..., None]], dim=-1)
        logits = self.propagate(pair).squeeze(-1)
        eye = torch.eye(logits.shape[-1], device=logits.device, dtype=logits.dtype)
        logits = logits + self.diag_bonus * eye[None]
        return budget, logits.softmax(-1), semantics, reading
