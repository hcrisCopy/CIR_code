"""Train-gallery comparisons where the edit helps the target but Base still ranks it behind."""

import torch
from torch.nn import functional as F
from tqdm import tqdm

from runtime import read_json


# Only these two revisions have been reviewed for identical default training.
LEGACY_TRAINER = "aadef2e639adde2bc403932acd9e1fc607a33522ef4f63f08ae86e7e68718c54"
TRAINER_WITH_RECOVERY = "029b59f3ed86429266779a727386cab56c42073fb75ea92e4a38e0ea53fa16f0"


def original_manifest(config, path):
    """Recognize a pre-recovery run only if every input, option and other source matches."""
    if config["source"]["sr_lka/train.py"] == TRAINER_WITH_RECOVERY and path.is_file():
        previous = {**config, "source": {**config["source"], "sr_lka/train.py": LEGACY_TRAINER}}
        if previous == read_json(path):
            return previous
    return config


@torch.no_grad()
def mine_recovery(queries, image_names, embeddings, q0, *, known_targets, top_k, keep,
                  gap, edit_gap, duplicate_cos, device, match_counts):
    images = F.normalize(embeddings.to(device=device, dtype=torch.float32), dim=-1)
    lookup = {name: i for i, name in enumerate(image_names)}
    protected = {ref: {lookup[ref], *(lookup[name] for name in names)}
                 for ref, names in known_targets.items()}
    if any(q.target not in known_targets.get(q.reference, ()) for q in queries):
        raise ValueError("Missing labeled training positive in edit-recovery mining")
    labels = torch.full((len(queries), keep), -1, dtype=torch.long)
    roles = torch.zeros_like(labels, dtype=torch.uint8)  # 0 = unused, 1 = original, 2 = recovery
    gaps = torch.zeros_like(labels, dtype=torch.float32)
    lifts = torch.zeros_like(gaps)
    original_counts = torch.zeros(len(queries), dtype=torch.long)
    for start in tqdm(range(0, len(queries), 128), desc="Mine train-gallery edit recovery"):
        stop = min(start + 128, len(queries))
        items = queries[start:stop]
        query = F.normalize(q0[start:stop].to(device=device, dtype=torch.float32), dim=-1)
        ref = images[[lookup[q.reference] for q in items]]
        target = images[[lookup[q.target] for q in items]]
        scores = query @ images.T
        blocked = [(row, col) for row, q in enumerate(items) for col in protected[q.reference]]
        rows, cols = zip(*blocked)
        scores[list(rows), list(cols)] = -torch.inf
        scores, ids = scores.topk(min(top_k, len(images)), dim=1)
        candidates = images[ids]
        positive_gap = (query * target).sum(-1, keepdim=True) - scores
        reference_gap = (ref * target).sum(-1, keepdim=True) - (ref[:, None] * candidates).sum(-1)
        lift = positive_gap - reference_gap
        eligible = scores.isfinite() & ((target[:, None] * candidates).sum(-1) < duplicate_cos) & (lift >= edit_gap)
        original = eligible & (positive_gap >= gap)
        counts = original.sum(1, keepdim=True).clamp(max=keep)
        original_counts[start:stop] = counts.flatten().cpu()
        budget = counts if match_counts else torch.full_like(counts, keep)
        recovery = eligible & ~original & (positive_gap <= 0)
        # Within the same Base top-k, prefer near misses over the most extreme inversions.
        # Scores decrease along the row, so distance to a tied score decreases rightward.
        from_boundary = recovery.flip([1]).long().cumsum(1).flip([1])
        recovery &= from_boundary <= budget.clamp(max=2)
        original &= original.long().cumsum(1) <= (budget - recovery.sum(1, keepdim=True))
        selected = original | recovery
        row, col = selected.nonzero(as_tuple=True)
        slots = selected.long().cumsum(1)[row, col] - 1
        # Each selected comparison carries a query-aligned role and its two frozen scores.
        dest = (start + row.cpu(), slots.cpu())
        labels[dest] = ids[row, col].cpu()
        roles[dest] = 1 + recovery[row, col].to(dtype=torch.uint8, device="cpu")
        gaps[dest] = positive_gap[row, col].cpu()
        lifts[dest] = lift[row, col].cpu()

    chosen = roles.ne(0).sum(1)
    if (chosen < original_counts).any() or (match_counts and not torch.equal(chosen, original_counts)):
        raise RuntimeError("Edit-recovery mining violated its per-query comparison budget")
    summary = dict(queries=len(queries), original_pairs=int(original_counts.sum()), selected_pairs=int(chosen.sum()),
                   original_covered_queries=int(original_counts.gt(0).sum()), covered_queries=int(chosen.gt(0).sum()),
                   newly_covered_queries=int(((original_counts == 0) & (chosen > 0)).sum()),
                   mean_selected_per_query=float(chosen.float().mean()), match_original_counts=match_counts)
    for role, name in ((1, "original"), (2, "recovery")):
        mask = roles == role
        summary[name] = dict(pairs=int(mask.sum()), queries=int(mask.any(1).sum()),
                             mean_target_minus_candidate=float(gaps[mask].mean()) if mask.any() else None,
                             mean_edit_lift=float(lifts[mask].mean()) if mask.any() else None)
    details = dict(query_ids=[q.key for q in queries], image_names=list(image_names),
                   role=roles, role_names={0: "unused", 1: "original", 2: "recovery"},
                   target_minus_candidate=gaps, edit_lift=lifts, original_counts=original_counts)
    return labels, summary, details
