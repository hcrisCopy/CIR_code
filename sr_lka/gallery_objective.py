"""Contrast annotated targets against unique cached training images in their retrieval pool."""

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from sr_lka.mining import known_targets_by_reference


class GalleryObjective:
    """Build train-only category/positive masks once; share them between both negative-pool sizes."""

    def __init__(self, complete_train_bench, selected_rows, image_names, normalized_gallery, *, known_targets=None):
        if complete_train_bench.split != "train":
            raise ValueError("Gallery supervision requires the labeled training split")
        self.gallery = normalized_gallery
        device = normalized_gallery.device
        ids = {name: i for i, name in enumerate(image_names)}
        if len(ids) != len(image_names) or normalized_gallery.ndim != 2 or len(normalized_gallery) != len(ids):
            raise ValueError("Expected one cached training vector per distinct image ID")
        self.ref = torch.tensor([ids[q.reference] for q in selected_rows], device=device)
        self.target = torch.tensor([ids[q.target] for q in selected_rows], device=device)
        categories = list(complete_train_bench.galleries)
        self.category = torch.tensor([categories.index(q.category) for q in selected_rows], device=device)
        memberships = [set(complete_train_bench.galleries[c]) for c in categories]
        self.allowed = torch.tensor([[name in group for name in image_names] for group in memberships], device=device)
        if not self.allowed[self.category, self.target].all():
            raise ValueError("A training target lies outside its category gallery")
        self.gallery_counts = {c: n for c, n in zip(categories, self.allowed.sum(1).tolist())}
        if known_targets is None:
            known_targets = known_targets_by_reference(complete_train_bench.queries, selected_rows, image_names)
        exclusions = []
        for q in selected_rows:
            if q.target not in known_targets[q.reference]:
                raise ValueError(f"Missing annotated target for {q.key}")
            forbidden = (known_targets[q.reference] | {q.reference}) - {q.target}
            exclusions.append(torch.tensor(sorted(ids[x] for x in forbidden), dtype=torch.long))
        self.blocked = pad_sequence(exclusions, batch_first=True, padding_value=-1).to(device)

    def loss_sum(self, encoded, local, global_rows, objective, temperature):
        """Local query CE sum. DDP callers normalize by the number of primary queries globally."""
        target = self.target[local]
        blocked = self.blocked[local]
        if objective == "gallery":
            scores = encoded @ self.gallery.T
            allowed = self.allowed[self.category[local]]
            cols, mask = blocked, blocked >= 0
            labels = target
        elif objective == "batch":
            # Unique target IDs remove duplicate mass before computing the same masked softmax.
            pool = self.target[global_rows].unique(sorted=True)
            scores = encoded @ self.gallery[pool].T
            allowed = self.allowed[self.category[local]][:, pool]
            labels = torch.searchsorted(pool, target)
            cols = torch.searchsorted(pool, blocked.clamp_min(0)).clamp_max(len(pool) - 1)
            mask = (blocked >= 0) & (pool[cols] == blocked)
        else:
            raise ValueError(f"Unknown training candidate pool {objective!r}")
        row, slot = mask.nonzero(as_tuple=True)
        allowed[row, cols[row, slot]] = False
        logits = (scores / temperature).masked_fill(~allowed, -torch.inf)
        return F.cross_entropy(logits, labels, reduction="sum")
