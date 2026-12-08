"""Part tokens and the routed late-interaction score (the rerank stage).

A part token is the mean of the CLIP patch tokens inside one DINOv3 partition, so the whole
rerank stays CLIP-to-CLIP: DINOv3 only decides which patches belong together and which
candidate part matches which reference part. No DINOv3 vector ever meets a text vector,
which is why nothing here needs a cross-model projection.
"""

import torch
import torch.nn.functional as F
from torch import nn


class PartRefine(nn.Module):
    """Identity-initialised linear map on the stored part tokens; starts at exact mean pooling."""

    def __init__(self, dim=768):
        super().__init__()
        self.project = nn.Linear(dim, dim)
        nn.init.eye_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, token):
        return F.normalize(self.project(token), dim=-1)


def sinkhorn(logits, iterations=3):
    """Doubly stochastic assignment between reference and candidate parts."""
    for _ in range(iterations):
        logits = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        logits = logits - torch.logsumexp(logits, dim=-2, keepdim=True)
    return logits.exp()


def routed_score(word, word_mask, ref_part, ref_desc, cand_part, cand_desc,
                 tau_assign=0.1, tau_route=0.1):
    """Rerank score for B queries against K candidates each.

    word       [B, T, D] unit text tokens
    word_mask  [B, T]    bool
    ref_part   [B, 8, D] unit part tokens of the reference
    ref_desc   [B, 8, P] unit DINOv3 part descriptors of the reference
    cand_part  [B, K, 8, D] unit part tokens of each candidate
    cand_desc  [B, K, 8, P] unit DINOv3 part descriptors of each candidate

    The score asks one question only: inside the candidate parts that the reference parts
    route to, how well does each instruction word match? A word that points at the sleeve
    cannot be satisfied by a blue patch on the hem.
    """
    assign = torch.einsum("btd,bmd->btm", word, ref_part) / tau_assign
    assign = assign.softmax(-1)
    route = sinkhorn(torch.einsum("bmp,bknp->bkmn", ref_desc, cand_desc) / tau_route)
    routed = torch.einsum("btm,bkmn->bktn", assign, route)
    similarity = torch.einsum("btd,bkmd->bktm", word, cand_part)
    weights = word_mask.to(similarity.dtype)
    score = (routed * similarity).sum(-1)
    return (score * weights).sum(-1) / weights.sum(-1).clamp_min(1)


def duplicate_penalty(cand_cls, ref_cls, threshold):
    """Suppress candidates that are near duplicates of the reference; never rewards them."""
    if threshold <= 0:
        return 0.0
    similarity = torch.einsum("bd,bkd->bk", ref_cls, cand_cls)
    return (similarity - threshold).clamp_min(0.0)


def combine_scores(coarse, rerank, weight):
    """Standardise both scores inside the candidate pool, then add.

    The two scores have different units (one inner product vs an average of word-part
    similarities), so an unstandardised sum makes the weight meaningless.
    """
    if coarse.shape[-1] < 2:
        raise ValueError("Need at least two candidates to standardise within the pool.")
    def standard(x):
        return (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True).clamp_min(1e-4)
    return standard(coarse) + weight * standard(rerank)
