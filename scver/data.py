"""Training batches and legal candidate masks for SCVER.

The supervision has three levels, and they use different candidate sets on purpose:

  L_G   full legal training gallery   makes the slot representation globally discriminative
  L_S   same-reference siblings       the candidate set the CIRR within-group metric ranks over
  L_R   1 positive + natural hard negatives   trains module D only

This module builds the masks for the first two. It deliberately does not reuse
`sr_lka.gallery_objective.GalleryObjective`, because that class needs a 2048-dim gallery matrix
while SCVER scores candidates through their slot tables.
"""

from collections import defaultdict

import torch


def legal_masks(bench, names, queries, siblings="negative"):
    """Per-query boolean candidate masks over `names`, plus the target row.

    `siblings="blocked"` removes every other annotated target of the same reference, which is the
    published recipe. `siblings="negative"` keeps them, because that same-reference group is
    exactly the candidate set the within-reference metric ranks over.
    """
    index = {name: i for i, name in enumerate(names)}
    if len(index) != len(names):
        raise ValueError("Gallery names contain duplicates")
    categories = list(bench.galleries)
    allowed_per_category = torch.zeros(len(categories), len(names), dtype=torch.bool)
    outside = 0
    for row, category in enumerate(categories):
        members = [index[n] for n in bench.galleries[category] if n in index]
        outside += len(bench.galleries[category]) - len(members)
        allowed_per_category[row] = False
        allowed_per_category[row, members] = True
    if outside:
        # These images never appear as a reference or a target, so the token cache skipped them.
        # They can only act as negatives, and dropping them leaves the training pool slightly
        # smaller while every query keeps its target. Evaluation still uses the full gallery.
        print(f"training pool excludes {outside} gallery images with no query role", flush=True)
    category_of = torch.tensor([categories.index(q.category) for q in queries], dtype=torch.long)
    target = torch.tensor([index[q.target] for q in queries], dtype=torch.long)
    reference = torch.tensor([index[q.reference] for q in queries], dtype=torch.long)
    if not allowed_per_category[category_of, target].all():
        raise ValueError("A training target lies outside its own category gallery")

    known = defaultdict(set)
    for query in bench.queries:
        if query.target is None:
            raise ValueError("Gallery supervision needs labelled training triplets")
        known[query.reference].add(index[query.target])
    blocked = [set() for _ in queries]
    for i, query in enumerate(queries):
        if siblings == "blocked":
            blocked[i] = (known[query.reference] | {index[query.reference]}) - {index[query.target]}
        elif siblings == "negative":
            blocked[i] = {index[query.reference]}
        else:
            raise ValueError(f"Unknown sibling treatment {siblings!r}")

    selected = allowed_per_category[category_of].clone()
    for i, rows in enumerate(blocked):
        if rows:
            selected[i, torch.tensor(sorted(rows), dtype=torch.long)] = False
    if not selected.gather(1, target[:, None]).all():
        raise ValueError("A training target is masked out of its own candidate set")

    sibling = torch.zeros_like(selected)
    for i, query in enumerate(queries):
        members = sorted(known[query.reference])
        if len(members) < 2:
            continue
        sibling[i, torch.tensor(members, dtype=torch.long)] = True
        sibling[i, index[query.reference]] = False
    # A reference with one annotated target has no sibling set; such queries skip L_S.
    usable = sibling.any(1)
    if not usable.any():
        raise ValueError("No training reference has two annotated targets; L_S is undefined")
    return dict(allowed=selected, target=target, reference=reference, sibling=sibling,
                sibling_usable=usable, category=category_of, categories=categories)


def chunks(size: int, batch: int):
    for start in range(0, size, batch):
        yield start, min(size, start + batch)


def query_batches(count: int, batch: int, seed: int = 42, shuffle: bool = True):
    """Epoch batches over training query rows; shuffling is seeded, never global."""
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(count, generator=generator) if shuffle else torch.arange(count)
    for start in range(0, count, batch):
        yield order[start:start + batch]
