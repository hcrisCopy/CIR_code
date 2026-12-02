"""Mine relative hard negatives using only training triplets and frozen image/query embeddings."""

from collections import defaultdict
import hashlib
import json

import torch
from torch.nn import functional as F
from tqdm import tqdm


def known_targets_by_reference(train_queries, selected_queries, image_names):
    references = {q.reference for q in selected_queries}
    pool = set(image_names)
    known = defaultdict(set)
    for q in train_queries:
        if q.target is None:
            raise ValueError("Known positives must come from labeled training triplets")
        if q.reference in references and q.target in pool:
            known[q.reference].add(q.target)
    return dict(known)


def positive_index_signature(known):
    rows = [(ref, sorted(targets)) for ref, targets in sorted(known.items())]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


@torch.no_grad()
def mine_negatives(queries, image_names, embeddings, q0, *, known_targets, top_k, keep, gap, edit_gap,
                   duplicate_cos, device):
    """Retain hard candidates when both the positive margin and edit-specific margin agree.

    Positive-aware filtering follows NV-Retriever (arXiv:2407.15831). Here the
    second margin subtracts the reference-only preference from the composed
    preference. It tests evidence specifically attributable to the edit.
    Returned indices address image_names. A -1 means no candidate was accepted.
    """
    images = F.normalize(embeddings.to(device=device, dtype=torch.float32), dim=-1)
    lookup = {name: i for i, name in enumerate(image_names)}
    refs = [lookup[q.reference] for q in queries]
    targets = [lookup[q.target] for q in queries]
    # Conservatively protect every labeled target for that reference, including
    # alternatives described by different edits with unknown semantic overlap.
    known = {}
    for q in queries:
        if q.target not in known_targets[q.reference]:
            raise ValueError(f"Missing labeled train positive for query {q.key}")
        if q.reference not in known:
            known[q.reference] = {lookup[name] for name in known_targets[q.reference]}
            known[q.reference].add(lookup[q.reference])
    pool = min(top_k, len(images))
    result = torch.full((len(queries), keep), -1, dtype=torch.long)
    for start in tqdm(range(0, len(queries), 128), desc="Mine train-gallery negatives"):
        stop = min(start + 128, len(queries))
        query = F.normalize(q0[start:stop].to(device=device, dtype=torch.float32), dim=-1)
        ref = images[refs[start:stop]]
        target = images[targets[start:stop]]
        scores = query @ images.T
        blocked = [(row, col) for row, q in enumerate(queries[start:stop]) for col in known[q.reference]]
        rows, cols = zip(*blocked)
        scores[list(rows), list(cols)] = -torch.inf
        candidate_score, ids = scores.topk(pool, dim=1)
        candidates = images[ids]
        positive_gap = (query * target).sum(-1, keepdim=True) - candidate_score
        reference_gap = (ref * target).sum(-1, keepdim=True) - (ref[:, None] * candidates).sum(-1)
        near_duplicate = (target[:, None] * candidates).sum(-1) >= duplicate_cos
        valid = (candidate_score.isfinite() & ~near_duplicate & (positive_gap >= gap)
                 & (positive_gap - reference_gap >= edit_gap))
        # topk already ordered the pool by difficulty. Compact the accepted IDs
        # in this order, leaving an explicit missing label when the pool is empty.
        slots = valid.long().cumsum(1) - 1
        row, col = (valid & slots.lt(keep)).nonzero(as_tuple=True)
        chunk = torch.full((stop - start, keep), -1, dtype=torch.long, device=device)
        chunk[row, slots[row, col]] = ids[row, col]
        result[start:stop] = chunk.cpu()
    return result
