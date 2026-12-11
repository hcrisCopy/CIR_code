"""Ranking and recall adapted from iLearn-Lab/TIP26-COMBINER test.py and cirr_test_submission.py."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
import hashlib
import json
from statistics import mean

import numpy as np

from data import FASHION_CATEGORIES, Query


PROTOCOL = "TIP26-COMBINER-4feab4c"
CIRCO_ASPECTS = (
    "cardinality",
    "addition",
    "negation",
    "direct_addressing",
    "compare_change",
    "comparative_statement",
    "statement_with_conjunction",
    "spatial_relations_background",
    "viewpoint",
)


def scope_signature(bench) -> str:
    """Identify the actual query text, labels, group membership and candidate order."""
    digest = hashlib.sha256()
    for item in [(bench.dataset, bench.split, bench.galleries), *(vars(q) for q in bench.queries)]:
        digest.update(json.dumps(item, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def normalized_features(features) -> np.ndarray:
    """Apply the authors' final FP32 row normalization before the NumPy dot product."""
    if hasattr(features, "detach"):
        features = features.detach().float().cpu().numpy()
    array = np.asarray(features, dtype=np.float32, order="C")
    if array.ndim != 2:
        raise ValueError("Expected an embedding matrix of shape [images or queries, features].")
    # Upstream calls 1-D linalg.norm on each row (a BLAS dot). The vectorized
    # axis reduction may differ by a float32 ulp near a tied recall cutoff.
    norms = np.asarray([np.linalg.norm(row) for row in array], dtype=np.float32)[:, None]
    if not (np.isfinite(norms) & (norms > 0)).all():
        raise ValueError("Retrieval embeddings must be finite and have nonzero norms.")
    return array / norms


def rank_query(query: Query, image_ids: Sequence[str], scores,
               index: Mapping[str, int] | None = None, mask_reference: bool = True) -> dict:
    """Match COMBINER's reference masking and NumPy descending argsort, including ties.

    mask_reference=False reproduces the CLIP4Cir FashionIQ validation (src/validate.py,
    compute_fiq_val_metrics): the full per-category split is the gallery and the reference
    image stays in it. CIRR always masks the reference, as in both upstream repos.
    """
    if hasattr(scores, "detach"):
        scores = scores.detach().float().cpu().numpy()
    scores = np.array(scores, dtype=np.float32, copy=True)
    if scores.ndim != 1 or scores.size != len(image_ids):
        raise ValueError(f"Expected one score per gallery image for query {query.key}.")
    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite retrieval scores for query {query.key}.")
    if index is None:
        index = {name: i for i, name in enumerate(image_ids)}
    source = index[query.reference]
    if not mask_reference and query.category == "cirr":
        raise ValueError("CIRR always removes the reference from the ranking.")
    if mask_reference:
        scores[source] = -10e10
    order = np.argsort(-scores)
    if mask_reference:
        order = order[order != source]
    # The inverse permutation gives an exact 1-based rank for each retained image.
    # Initialize to len(image_ids) so a masked source (e.g. Shoes ref==tgt) never gets rank 0.
    ranks = np.full(len(image_ids), len(image_ids), dtype=np.int64)
    ranks[order] = np.arange(1, len(order) + 1)
    record = {"key": query.key, "category": query.category}
    if query.category == "circo":
        top50 = [image_ids[i] for i in order[:50].tolist()]
        record["global_top50"] = top50
        if query.target is not None:
            record["global_rank"] = int(ranks[index[query.target]])
            record["target"] = query.target
            record["gt_targets"] = list(query.gt_targets)
            record["semantic_aspects"] = list(query.semantic_aspects)
        return record
    if query.target is not None:
        target_rank = int(ranks[index[query.target]])
        record["global_rank"] = target_rank
        record["global_top1"] = image_ids[int(order[0])]
        if query.category == "cirr":
            group = [index[m] for m in query.group if m != query.reference]
            record["subset_rank"] = 1 + int((ranks[group] < target_rank).sum())
        return record

    if query.category != "cirr":
        raise ValueError("Unlabeled ranking export requires CIRR test1 or CIRCO test.")
    group_names = [m for m in query.group if m != query.reference]
    group_names.sort(key=lambda name: int(ranks[index[name]]))
    record["global_top50"] = [image_ids[i] for i in order[:50].tolist()]
    record["subset_top3"] = group_names[:3]
    return record


def _recall(records: list[dict], field: str, cutoffs: tuple[int, ...], label: str) -> dict:
    return {f"{label}@{k}": 100 * sum(row[field] <= k for row in records) / len(records)
            for k in cutoffs}


def summarize(dataset: str, records: list[dict]) -> dict:
    """Recall / mAP values are percentages. The FashionIQ macro average weights categories equally."""
    if not records or len({r["key"] for r in records}) != len(records):
        raise ValueError("Cannot score empty results or duplicate query IDs.")
    if dataset == "cirr":
        metrics = _recall(records, "global_rank", (1, 5, 10, 50), "R")
        metrics.update(_recall(records, "subset_rank", (1, 2, 3), "Rs"))
        metrics["mean(R@5,Rs@1)"] = mean((metrics["R@5"], metrics["Rs@1"]))
        return {"queries": len(records), "metrics": metrics}
    if dataset == "shoes":
        metrics = _recall(records, "global_rank", (1, 10, 50), "R")
        metrics["mean(R@1,R@10,R@50)"] = mean((metrics["R@1"], metrics["R@10"], metrics["R@50"]))
        return {"queries": len(records), "metrics": metrics}
    if dataset == "circo":
        # Exact match to official miccunifi/CIRCO/src/evaluation.py (reported in 0-100%).
        cutoffs = (5, 10, 25, 50)
        aps = {k: [] for k in cutoffs}
        recalls = {k: [] for k in cutoffs}
        aspect_aps = defaultdict(list)
        for row in records:
            preds = row["global_top50"]
            if len(set(preds)) != len(preds):
                raise ValueError(f"CIRCO query {row['key']} has duplicate predictions.")
            gt_set = set(row["gt_targets"])
            ap_labels = np.array([1.0 if p in gt_set else 0.0 for p in preds], dtype=np.float64)
            precisions = np.cumsum(ap_labels) * ap_labels / np.arange(1, len(preds) + 1)
            for k in cutoffs:
                aps[k].append(float(np.sum(precisions[:k]) / min(len(gt_set), k)))
                recalls[k].append(1.0 if row["target"] in preds[:k] else 0.0)
            ap10 = float(np.sum(precisions[:10]) / min(len(gt_set), 10))
            for aspect in row.get("semantic_aspects", ()):
                aspect_aps[aspect].append(ap10)
        metrics = {f"mAP@{k}": 100.0 * mean(aps[k]) for k in cutoffs}
        metrics.update({f"R@{k}": 100.0 * mean(recalls[k]) for k in cutoffs})
        semantic = {
            aspect: round(100.0 * mean(aspect_aps[aspect]), 2)
            for aspect in CIRCO_ASPECTS if aspect_aps[aspect]
        }
        return {"queries": len(records), "metrics": metrics, "semantic_mAP@10": semantic}
    if dataset != "fashioniq":
        raise ValueError(f"Unknown dataset {dataset!r}.")
    categories = {}
    for category in FASHION_CATEGORIES:
        group = [r for r in records if r["category"] == category]
        if group:
            categories[category] = {"queries": len(group), **_recall(group, "global_rank", (1, 10, 50), "R")}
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


def circo_submission(records: list[dict]) -> dict[str, list[int]]:
    """Create the official CIRCO submission JSON: {str(query_id): [int(coco_img_id) x 50]}."""
    predictions = {}
    for row in records:
        key = str(int(row["key"]))
        if key in predictions or row["category"] != "circo":
            raise ValueError(f"Invalid CIRCO test prediction key {key!r}.")
        top50 = [int(img_id) for img_id in row["global_top50"]]
        if len(top50) != 50 or len(set(top50)) != 50:
            raise ValueError(f"CIRCO query {key} must have 50 unique predictions, got {len(top50)}.")
        predictions[key] = top50
    expected_keys = [str(i) for i in range(len(predictions))]
    if sorted(predictions.keys(), key=int) != expected_keys:
        raise ValueError("CIRCO submission keys must be consecutive integers starting from 0.")
    return predictions
