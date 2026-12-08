"""A learned reader for frozen DINOv3 patches: read the reference, then re-read the candidate.

The previous attempts hand-designed how to use DINOv3 (spectral clustering, mean pooling,
dustbin mass, inlier fractions) and every hand-designed statistic failed the "most similar
distractor" test. The literature's answer to a frozen encoder is not a better statistic but a
small module with learnable queries that decides *what* to read -- Q-Former, Perceiver
Resampler, T-REN, DHE-VPR all put a trained head on top of frozen features.

So this module does three things in sequence, with the same set of learnable queries:

  1. read      Q attends to the reference patches          -> what the reference contains
  2. co-read   the same Q attends to the candidate patches  -> where those parts went
  3. decide    Q attends to the word tokens                 -> does that match the request

Step 2 is the part that is specific to composed retrieval: the queries do not describe the
candidate on their own, they re-read it *already knowing the reference*. Text never touches
the visual extraction, so no cross-model alignment is assumed -- the word tokens only enter
the decision.

The output head is zero-initialised, so a fresh model scores every candidate 0 and the fused
ranking is exactly the coarse baseline; the queries are randomly initialised because K
identical zero queries receive identical gradients and collapse into one.
"""

import torch
import torch.nn.functional as F
from torch import nn


class CrossBlock(nn.Module):
    def __init__(self, dim, heads=8):
        super().__init__()
        self.norm_query = nn.LayerNorm(dim)
        self.norm_memory = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, query, memory, key_padding_mask=None):
        updated, _ = self.attention(self.norm_query(query), self.norm_memory(memory),
                                    self.norm_memory(memory), key_padding_mask=key_padding_mask)
        return query + updated


class CoReader(nn.Module):
    """Scores (reference, candidate, instruction) triples from frozen patch tokens."""

    def __init__(self, patch_dim=1024, dim=256, queries=8, heads=8, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(patch_dim, dim)
        # Random init: zero queries would stay identical forever and collapse to one.
        self.query = nn.Parameter(torch.randn(1, queries, dim) * 0.02)
        self.read = CrossBlock(dim, heads)
        self.co_read = CrossBlock(dim, heads)
        self.decide = CrossBlock(dim, heads)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout),
                                  nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, reference, candidate, word, word_mask):
        """reference [B,P,Dp], candidate [B,C,P,Dp], word [B,T,Dp], word_mask [B,T] bool."""
        batch, count = candidate.shape[:2]
        reference = self.proj(reference)
        candidate = self.proj(candidate.reshape(batch * count, *candidate.shape[2:]))
        word = self.proj(word)

        query = self.query.expand(batch, -1, -1)
        query = self.read(query, reference)                                  # 1. read
        query = query[:, None].expand(-1, count, -1, -1).reshape(
            batch * count, *query.shape[1:])
        query = self.co_read(query, candidate)                               # 2. co-read
        # Every candidate needs its own copy of the instruction: the query batch is B*C.
        word = word[:, None].expand(-1, count, -1, -1).reshape(batch * count, *word.shape[1:])
        mask = word_mask[:, None].expand(-1, count, -1).reshape(batch * count, -1)
        query = self.decide(query, word, key_padding_mask=~mask)             # 3. decide
        score = self.head(query.mean(1))
        return score.reshape(batch, count)


def itm_loss(scores, temperature=1.0):
    """Binary match / no-match per column, plus a listwise term over the candidates.

    Column 0 is the target by construction, so no labels are needed.
    """
    binary = F.binary_cross_entropy_with_logits(scores[:, 0] / temperature,
                                                torch.ones(scores.shape[0], device=scores.device))
    binary = binary + F.binary_cross_entropy_with_logits(
        scores[:, 1:] / temperature, torch.zeros_like(scores[:, 1:]))
    listwise = F.cross_entropy(scores / temperature,
                               torch.zeros(scores.shape[0], dtype=torch.long,
                                           device=scores.device))
    return binary + listwise
