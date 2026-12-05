"""Contrast annotated targets against unique cached training images in their retrieval pool."""

from collections import defaultdict

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


class GalleryObjective:
    """Contrast each query against its training gallery, excluding other known positives."""

    def __init__(self, complete_train_bench, selected_rows, image_names, normalized_gallery,
                 siblings="blocked"):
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
        references = {q.reference for q in selected_rows}
        known_targets = defaultdict(set)
        for q in complete_train_bench.queries:
            if q.target is None:
                raise ValueError("Known positives must come from labeled training triplets")
            if q.reference in references and q.target in ids:
                known_targets[q.reference].add(q.target)
        if siblings not in {"blocked", "negative"}:
            raise ValueError(f"Unknown sibling treatment {siblings!r}")
        exclusions = []
        for q in selected_rows:
            if q.target not in known_targets[q.reference]:
                raise ValueError(f"Missing annotated target for {q.key}")
            # "blocked" is the published recipe: every other target of the same reference is
            # treated as a false negative and removed from the candidate set. "negative"
            # keeps them, because the same-reference group is exactly the candidate set the
            # same-reference metric ranks over, and the instruction is what tells them apart.
            forbidden = (known_targets[q.reference] | {q.reference}) - {q.target} \
                if siblings == "blocked" else {q.reference}
            exclusions.append(torch.tensor(sorted(ids[x] for x in forbidden), dtype=torch.long))
        self.blocked = pad_sequence(exclusions, batch_first=True, padding_value=-1).to(device)
        self.siblings = siblings

    def loss_sum(self, encoded, local, temperature):
        return self.loss_from_scores(encoded @ self.gallery.T, local, temperature)

    def loss_from_scores(self, scores, local, temperature):
        """Mask the same training pool for both global and joint retrieval scores."""
        if scores.shape != (len(local), len(self.gallery)):
            raise ValueError("Training scores must cover each query and its ordered training gallery")
        target = self.target[local]
        blocked = self.blocked[local]
        allowed = self.allowed[self.category[local]]
        row, slot = (blocked >= 0).nonzero(as_tuple=True)
        allowed[row, blocked[row, slot]] = False
        logits = (scores / temperature).masked_fill(~allowed, -torch.inf)
        return F.cross_entropy(logits, target, reduction="sum")
