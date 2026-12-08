"""A learned reader for frozen DINOv3 patches: intent, reference, candidate.

Earlier attempts hand-designed how to use DINOv3 (spectral clustering, mean pooling, dustbin
mass, inlier fractions) and every hand-designed statistic failed the "most similar
distractor" test. The literature's answer to a frozen encoder is not a better statistic but a
small module with learnable queries that decides *what* to read -- Q-Former, Perceiver
Resampler, T-REN, DHE-VPR all put a trained head on top of frozen features.

The order of the three reads matters, and getting it wrong is what made the first version
memorise instead of generalise:

  1. intent     Q attends to the word tokens          -> what the instruction asks about
  2. reference  Q attends to the reference patches    -> where that lives, and its current value
  3. candidate  Q attends to the candidate patches    -> what that part became

If the instruction only enters after the visual reads, the queries have no goal while they
look at the candidate, so the easiest thing to learn is "match the reference" -- which is
precisely the shortcut every hand-designed statistic fell into. Putting intent first gives
each query a target to look for.

About the projection: word tokens and patch tokens are both mapped by `self.proj` into a
single learned 256-d space. That is a Q-Former-style trained intermediate space, not an
assumption that the two pretrained spaces are comparable -- nothing here is added to the
retrieval vector, nothing touches the gallery cache, and this score only reorders candidates.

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

    def __init__(self, patch_dim=1024, dim=256, queries=8, heads=8, dropout=0.0):
        super().__init__()
        self.proj = nn.Linear(patch_dim, dim)
        # Random init: zero queries would stay identical forever and collapse to one.
        self.query = nn.Parameter(torch.randn(1, queries, dim) * 0.02)
        self.intent = CrossBlock(dim, heads)
        self.read = CrossBlock(dim, heads)
        self.co_read = CrossBlock(dim, heads)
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

        # 1. intent: the instruction comes first, otherwise the queries have no goal and the
        #    cheapest solution is to match the reference again.
        query = self.intent(self.query.expand(batch, -1, -1), word,
                            key_padding_mask=~word_mask)
        # 2. reference: locate the part the instruction is about, and read its current value.
        query = self.read(query, reference)
        # 3. candidate: what did that part become.
        query = query[:, None].expand(-1, count, -1, -1).reshape(
            batch * count, *query.shape[1:])
        query = self.co_read(query, candidate)
        # Score every query separately, then average. Averaging the queries before the head
        # would throw away which query matched; averaging the scores keeps all of them alive.
        return self.head(query).squeeze(-1).mean(-1).reshape(batch, count)


def listwise_loss(scores, temperature=1.0):
    """Softmax cross-entropy over the candidates; column 0 is the target.

    Bounded below, and exactly log(C) when the model is indifferent. That bound is what makes
    a stuck run visible: the earlier version added an unbounded BCE term on the same logits,
    so its loss could not settle and sat above log(C) however long it trained.
    """
    target = torch.zeros(scores.shape[0], dtype=torch.long, device=scores.device)
    return F.cross_entropy(scores / temperature, target)


# Old name, kept for callers that still import it.
itm_loss = listwise_loss
