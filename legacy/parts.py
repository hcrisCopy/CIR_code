"""Part-level evidence: dustbin assignment, change statistics, score fusion.

The rerank asks one question: which reference parts survived into the candidate, and how far
did the survivors move? A part with no counterpart has to be allowed to fall into a dustbin
instead of being forced onto some unrelated part -- which is exactly what a doubly stochastic
Sinkhorn cannot express, and what standard OT gets wrong when a part is split or removed.

So `assignment` is a row-wise partial matching with a dustbin column: every reference part
either matches one candidate part or is discarded, and the discarded mass is the outlier
signal the score reads.
"""

import torch
import torch.nn.functional as F
from torch import nn


class PartRefine(nn.Module):
    """Identity-initialised linear map on the stored part tokens; starts at exact mean pooling."""

    def __init__(self, dim):
        super().__init__()
        self.project = nn.Linear(dim, dim)
        nn.init.eye_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, token):
        return F.normalize(self.project(token), dim=-1)


def sinkhorn(logits, iterations=3):
    """Doubly stochastic on the matched block; kept only as the "hard" ablation."""
    for _ in range(iterations):
        logits = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        logits = logits - torch.logsumexp(logits, dim=-2, keepdim=True)
    return logits.exp()


def assignment(cost, mode="dustbin", tau=0.1, bin_cost=0.6):
    """cost [B,K,M] -> pi [B,K,M+1], last column is the dustbin.

    Rows are independent: forcing column balance is wrong here, because one reference part
    can be split across several candidate parts or vanish entirely.
    """
    if mode == "hard":
        pi = sinkhorn(-cost / tau)
        return torch.cat([pi, torch.zeros_like(pi[..., :1])], dim=-1)
    if mode != "dustbin":
        raise ValueError(f"Unknown assignment mode {mode!r}; use dustbin or hard.")
    logits = torch.cat([-cost / tau,
                        torch.full_like(cost[..., :1], -bin_cost / tau)], dim=-1)
    return logits.softmax(-1)


def change_stats(cost, pi, bin_cost=0.6):
    """delta [B,K]: how far each part ended up moving; dust [B,K]: unmatched mass.

    A part that fell into the dustbin counts as a full-size change, so "removed" and
    "replaced by something unrecognisable" produce the same large value instead of zero.
    """
    matched = pi[..., :-1]
    dust = pi[..., -1]
    weight = matched / matched.sum(-1, keepdim=True).clamp_min(1e-6)
    return (weight * cost).sum(-1) + dust * bin_cost, dust


def content_stats(part_semantics, cand_part, pi):
    """part_semantics [B,K,D] wanted content per part; pi [B,K,M+1] the assignment.

    Returns [B,K]: cosine between what the words ask for and the routed candidate part.
    """
    routed = (pi[..., :-1, None] * cand_part[:, :, None]).sum(3)
    routed = F.normalize(routed, dim=-1)
    return (part_semantics * routed).sum(-1)


def pool_adjacency(desc, topk=2):
    """Appearance adjacency [B,K,K] from part descriptors.

    Spatial centroids are not stored yet, so this is "which parts look alike", not "which
    parts are next to each other". It only feeds the propagation head.
    """
    unit = F.normalize(desc, dim=-1)
    similarity = torch.einsum("bkd,bjd->bkj", unit, unit)
    k = min(topk, similarity.shape[-1] - 1)
    threshold = similarity.topk(k + 1, dim=-1).values[..., -1:]
    return (similarity >= threshold).float()


def verify_stats(measured, wanted, content):
    """Four numbers per candidate, all on a comparable scale.

    measured [B,C,K]  observed change per part
    wanted   [B,C,K]  predicted budget after propagation, i.e. (M b)_k
    content  [B,C,K]  wanted content vs routed candidate part
    """
    over = (measured - wanted).clamp_min(0.0).mean(-1)
    under = (wanted - measured).clamp_min(0.0).mean(-1)
    shape = F.cosine_similarity(measured, wanted, dim=-1)
    inside = (wanted * content).sum(-1) / wanted.sum(-1).clamp_min(1e-6)
    return torch.stack([shape, inside, -over, -under], dim=-1)


def combine_scores(coarse, rerank, weight):
    """Standardise both scores inside the candidate pool, then add.

    The two scores have different units (one inner product vs a mix of part statistics), so
    an unstandardised sum makes the weight meaningless.
    """
    if coarse.shape[-1] < 2:
        raise ValueError("Need at least two candidates to standardise within the pool.")

    def standard(x):
        return (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True).clamp_min(1e-4)

    return standard(coarse) + weight * standard(rerank)


def duplicate_penalty(cand_cls, ref_cls, threshold):
    """Suppress candidates that are near duplicates of the reference; never rewards them."""
    if threshold <= 0:
        return 0.0
    similarity = torch.einsum("bd,bkd->bk", ref_cls, cand_cls)
    return (similarity - threshold).clamp_min(0.0)
