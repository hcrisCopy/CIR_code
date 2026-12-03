"""Contrast two annotated edits of the same reference image during training."""

from collections import defaultdict
from itertools import combinations, islice
import math
import random
import re
import unicodedata

import torch
from torch.nn import functional as F


def edit_key(row):
    words = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", row.caption).casefold())
    return row.reference, " ".join(words)


def annotated_edit_targets(train_queries, selected_queries):
    """Include every annotated answer to a selected edit, even outside a limited cache."""
    targets = {edit_key(row): set() for row in selected_queries}
    for row in train_queries:
        key = edit_key(row)
        if key in targets:
            if row.target is None:
                raise ValueError(f"Training query {row.key} has no target")
            targets[key].add(row.target)
    return targets


@torch.no_grad()
def build_partner_table(queries, target_ids, gallery, *, known_targets=None, duplicate_cos=0.95, seed=42):
    """Choose one eligible training partner per unique annotation, or -1 if none.

    The two edits share a reference and candidate pool. Protect all known answers
    to the same normalized text, and exclude visually near-identical targets as
    in sr_lka.mining. Different annotations can still admit unlabelled alternatives.
    """
    if not 0 <= duplicate_cos <= 1:
        raise ValueError("duplicate_cos must be between zero and one")
    ids = torch.as_tensor(target_ids, dtype=torch.long, device="cpu")
    if ids.shape != (len(queries),) or gallery.ndim != 2:
        raise ValueError("Expected one target index per query and a gallery matrix")
    if ids.numel() and (ids.min().item() < 0 or ids.max().item() >= len(gallery)):
        raise ValueError("Training target index outside the gallery")

    positives = annotated_edit_targets(queries, queries) if known_targets is None else known_targets
    groups = defaultdict(dict)
    edits = []
    for i, row in enumerate(queries):
        edit = edit_key(row)
        if row.target not in positives.get(edit, ()):
            raise ValueError(f"Missing annotated target for training query {row.key}")
        edits.append(edit)
        if edit[1] and row.target != row.reference:
            # Repeated triples keep their places in InfoNCE but cast only one pair vote.
            groups[(row.category, row.reference)].setdefault((edit, row.target), i)

    def candidate_pairs():
        for group in groups.values():
            for a, b in combinations(group.values(), 2):
                if positives[edits[a]].isdisjoint(positives[edits[b]]):
                    yield a, b

    pairs = candidate_pairs()
    rng = random.Random(seed)
    counts = [0] * len(queries)
    partners = [-1] * len(queries)
    while chunk := list(islice(pairs, 1024)):
        rows = torch.tensor(chunk, dtype=torch.long)
        image_ids = ids[rows].to(gallery.device)
        a, b = gallery[image_ids[:, 0]].float(), gallery[image_ids[:, 1]].float()
        denominator = a.norm(dim=-1) * b.norm(dim=-1)
        cosine = (a * b).sum(-1) / denominator
        if not torch.isfinite(cosine).all():
            raise ValueError("Found a non-finite or zero training target embedding")
        for left, right in rows[(cosine < duplicate_cos).cpu()].tolist():
            # Reservoir sampling gives each eligible partner equal probability
            # without materializing an entire same-reference graph.
            for anchor, other in ((left, right), (right, left)):
                counts[anchor] += 1
                if rng.randrange(counts[anchor]) == 0:
                    partners[anchor] = other
    return torch.tensor(partners, dtype=torch.long)


def plan_batch_pairs(batch, partners, *, fraction=0.25):
    """Return global anchor positions and extra query IDs in shuffled batch order.

    Cap extra rows at ceil(fraction * global batch size) and count a pair only
    once per global step, even when both endpoints or padded anchors occur.
    """
    if not 0 <= fraction <= 1:
        raise ValueError("Pair fraction must be between zero and one")
    budget = math.ceil(len(batch) * fraction)
    if budget == 0:
        return [], []
    eligible = []
    seen = set()
    for pos, (anchor, other) in enumerate(zip(batch, partners[list(batch)].tolist())):
        if other < 0:
            continue
        pair = tuple(sorted((int(anchor), other)))
        if pair not in seen:
            seen.add(pair)
            eligible.append((pos, other))
    if len(eligible) > budget:
        # Spread extra rows over the shuffled global batch, which DDP partitions contiguously.
        n = len(eligible)
        eligible = [eligible[((2 * i + 1) * n) // (2 * budget)] for i in range(budget)]
    return [pos for pos, _ in eligible], [other for _, other in eligible]


def swap_loss_sum(query, partner_query, target, partner_target, *, margin=0.1, temperature=0.05):
    """Sum soft assignment losses on normalized query and target rows.

    Compare the annotated assignment to swapping the two targets. The half
    scales the assignment gap to a per-query cosine margin, and the target
    distance scales the requested margin to the attainable separation.
    Divide the returned sum by the global pair count during training.
    """
    if temperature <= 0 or margin < 0:
        raise ValueError("Pair temperature must be positive and margin nonnegative")
    if query.ndim != 2 or not (query.shape == partner_query.shape == target.shape == partner_target.shape):
        raise ValueError("Pair embeddings must have matching [pairs, hidden] shapes")
    delta = target.float() - partner_target.float()
    gap = ((query.float() - partner_query.float()) * delta).sum(-1) * 0.5
    return F.softplus((margin * delta.norm(dim=-1) - gap) / temperature).sum()
