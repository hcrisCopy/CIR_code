"""Full-gallery validation and CIRR test export following CLIP4Cir's retrieval protocol."""

from collections.abc import Mapping, Sequence
from statistics import mean

import torch

from data import FASHION_CATEGORIES, Query


def rank_query(query: Query, image_ids: Sequence[str], scores: torch.Tensor,
               index: Mapping[str, int] | None = None) -> dict:
    """Rank one query within its category. Resolve score ties in split-file order."""
    scores = torch.as_tensor(scores).detach().cpu()
    if scores.ndim != 1 or scores.numel() != len(image_ids):
        raise ValueError(f"Expected one score per gallery image for query {query.key}.")
    if not torch.isfinite(scores).all():
        raise ValueError(f"Non-finite retrieval scores for query {query.key}.")
    if index is None:
        index = {name: i for i, name in enumerate(image_ids)}
    order = scores.argsort(descending=True, stable=True)
    if query.category == "cirr":
        order = order[order != index[query.reference]]
    # The inverse permutation gives an exact 1-based rank for each retained image.
    ranks = torch.zeros(len(image_ids), dtype=torch.long)
    ranks[order] = torch.arange(1, len(order) + 1)
    record = {"key": query.key, "category": query.category}
    if query.target is not None:
        target_rank = int(ranks[index[query.target]])
        record["global_rank"] = target_rank
        record["global_top1"] = image_ids[int(order[0])]
        if query.category == "cirr":
            group = [index[m] for m in query.group if m != query.reference]
            record["subset_rank"] = 1 + int((ranks[group] < target_rank).sum())
        return record

    if query.category != "cirr":
        raise ValueError("Unlabeled ranking export requires CIRR test1.")
    group_names = [m for m in query.group if m != query.reference]
    group_names.sort(key=lambda name: int(ranks[index[name]]))
    record["global_top50"] = [image_ids[i] for i in order[:50].tolist()]
    record["subset_top3"] = group_names[:3]
    return record


def _recall(records: list[dict], field: str, cutoffs: tuple[int, ...], label: str) -> dict:
    return {f"{label}@{k}": 100 * sum(row[field] <= k for row in records) / len(records)
            for k in cutoffs}


def summarize(dataset: str, records: list[dict]) -> dict:
    """Recall values are percentages. The FashionIQ macro average weights categories equally."""
    if not records or len({r["key"] for r in records}) != len(records):
        raise ValueError("Cannot score empty results or duplicate query IDs.")
    if dataset == "cirr":
        metrics = _recall(records, "global_rank", (1, 5, 10, 50), "R")
        metrics.update(_recall(records, "subset_rank", (1, 2, 3), "Rs"))
        metrics["mean(R@5,Rs@1)"] = mean((metrics["R@5"], metrics["Rs@1"]))
        return {"queries": len(records), "metrics": metrics}
    if dataset != "fashioniq":
        raise ValueError(f"Unknown dataset {dataset!r}.")
    categories = {}
    for category in FASHION_CATEGORIES:
        group = [r for r in records if r["category"] == category]
        if group:
            categories[category] = {"queries": len(group), **_recall(group, "global_rank", (10, 50), "R")}
    macro = {key: mean(group[key] for group in categories.values()) for key in ("R@10", "R@50")}
    macro["mean(R@10,R@50)"] = mean((macro["R@10"], macro["R@50"]))
    return {"queries": len(records), "categories": categories, "metrics": macro}


def cirr_submission(records: list[dict]) -> tuple[dict, dict]:
    """Create the two rc2 payloads specified at https://cirr.zheyuanliu.me/how-to."""
    global_predictions = {"version": "rc2", "metric": "recall"}
    subset_predictions = {"version": "rc2", "metric": "recall_subset"}
    for row in records:
        key = row["key"]
        if key in global_predictions or row["category"] != "cirr":
            raise ValueError(f"Invalid CIRR test prediction key {key!r}.")
        global_predictions[key] = row["global_top50"]
        subset_predictions[key] = row["subset_top3"]
    return global_predictions, subset_predictions
