"""Compare saved two-layer validation predictions on previously frozen errors and instruction pairs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from data import load_split
from gallery_cache import shards
from metrics import PROTOCOL, scope_signature
from runtime import digest_file, read_json, write_json
from sr_lka.math_val_cache import BATCH, load_val_features
from sr_lka.probe_pooled_pairs import interval, measures, read_vectors, sample_rows
from sr_lka.summarize_experiments import ENDPOINTS, load_run, paired_effect
from sr_lka.train_two_layers import run_name


ARMS = ("plain28", "only14", "concat14", "innovation")
CONTRASTS = (("only14", "plain28"), ("concat14", "plain28"),
             ("innovation", "plain28"), ("innovation", "concat14"))
OLD_HEADS = ("math_free_gallery", "math_plane_gallery", "math_adaptive_real")
# These query sets and paired-sample manifests were recorded before the two-layer outcomes.
FROZEN = {
    "cirr": (558, "6120fe14402a746411ffc59696c5345f92fe1eb1e92ef255b946f249b64ffb95",
             "e9070b1bf905ccba2b323a0a416db07fc571b81887438936b9f01e19e61e431e"),
    "fashioniq": (1191, "43357b941804d5e8f7d000cf31679d7c125abd8070c459bf317c08653bce95ce",
                  "cef295e31476b922fbed2c0af058d141d7b7426a4a3b875f43412860fb1eeffa"),
}


def error_group(path, bench):
    records = read_json(path)
    ids = [row["key"] for row in records]
    key_hash = hashlib.sha256(json.dumps(sorted(ids), ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    count, expected, _ = FROZEN[bench.dataset]
    if len(ids) != len(set(ids)) or (len(ids), key_hash) != (count, expected):
        raise ValueError(f"The pre-existing shared-error group changed in {path}")
    queries = {row.key: row for row in bench.queries}
    for rec in records:
        query = queries[rec["key"]]
        if ((rec["reference"], rec["target"], rec["edit"]) != (query.reference, query.target, query.caption)
                or set(rec["rankings"]) != set(OLD_HEADS)):
            raise ValueError(f"Shared-error query or source heads differ for {query.key}")
        for run in OLD_HEADS:
            rank = rec["rankings"][run]
            for _, field, cutoff in ENDPOINTS[bench.dataset]:
                if rank["target_rank" if field == "global_rank" else "subset_rank"] <= cutoff:
                    raise ValueError(f"Stored shared error was a hit for {query.key}/{run}/{field}")
    selected = set(ids)
    return np.array([q.key in selected for q in bench.queries]), key_hash


def cutoff_gaps(bench, vectors, tables, indices, hits):
    """Target minus k-th highest competitor after removing the reference and target IDs."""
    endpoints = ENDPOINTS[bench.dataset]
    result = np.empty((len(bench.queries), len(endpoints)), dtype=np.float64)
    for a, b in shards(len(bench.queries), BATCH):
        rows = bench.queries[a:b]
        # Match the official FP32 matrix multiplication shapes, including category boundaries.
        for category in dict.fromkeys(q.category for q in rows):
            positions = [i for i, q in enumerate(rows) if q.category == category]
            values = np.stack([vectors[rows[i].key] for i in positions]) @ tables[category].T
            lookup = indices[category]
            for pos, score in zip(positions, values, strict=True):
                query = rows[pos]
                target_score = float(score[lookup[query.target]])
                score[[lookup[query.reference], lookup[query.target]]] = -np.inf
                for j, (_, field, cutoff) in enumerate(endpoints):
                    rivals = score if field == "global_rank" else score[[lookup[key] for key in query.group]]
                    boundary = float(np.partition(rivals, -cutoff)[-cutoff])
                    if not np.isfinite(boundary):
                        raise ValueError(f"Insufficient eligible rivals for {query.key}/{field}@{cutoff}")
                    gap = target_score - boundary
                    # A tie is decided by the official saved ranking, never by an arbitrary margin convention.
                    if gap != 0 and (gap > 0) != bool(hits[a+pos, j]):
                        raise ValueError(f"Replayed cosine margin contradicts the official cutoff at {query.key}/{field}")
                    result[a+pos, j] = gap
    return result


def group_report(bench, mask, hits, gaps, draws):
    arms = {}
    queries = [q for q, use in zip(bench.queries, mask) if use]
    cats = np.array([q.category for q in queries])
    names = [name for name, _, _ in ENDPOINTS[bench.dataset]]
    average = f"mean({','.join(names)})"
    for arm in ARMS:
        rates = np.stack([hits[arm][mask][cats == c].mean(0) for c in np.unique(cats)]).mean(0)
        arms[arm] = {name: dict(hits=int(hits[arm][mask, j].sum()), recall_pct=float(100*rates[j]),
                                mean_cutoff_gap=float(gaps[arm][mask, j].mean()),
                                median_cutoff_gap=float(np.median(gaps[arm][mask, j])))
                     for j, name in enumerate(names)}
    comparisons = {}
    for arm, control in CONTRASTS:
        effect = paired_effect(queries, (hits[arm] - hits[control])[mask], draws, [*names, average])
        for j, name in enumerate(names):
            effect[name]["mean_cutoff_gap_change"] = float((gaps[arm][mask, j] - gaps[control][mask, j]).mean())
        comparisons[f"{arm}_minus_{control}"] = effect
    return dict(queries=len(queries), distinct_references=len({q.reference for q in queries}),
                arm_metrics=arms, paired_comparisons=comparisons)


def pair_report(observed, sample_sha, draws):
    n = len(observed["plain28"]["both_correct"])
    weights = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=draws) / n
    arms, comparisons = {}, {}
    for arm, scores in observed.items():
        arms[arm] = dict(both_correct=int(scores["both_correct"].sum()),
                         metrics={k: interval(v.astype(float), weights) for k, v in scores.items()})
    for arm, control in CONTRASTS:
        now, old = observed[arm], observed[control]
        effects = {k: interval(v.astype(float)-old[k], weights) for k, v in now.items()}
        comparisons[f"{arm}_minus_{control}"] = dict(
            fixed_both=int((now["both_correct"] & ~old["both_correct"]).sum()),
            broken_both=int((~now["both_correct"] & old["both_correct"]).sum()), metrics=effects)
    return dict(references=n, sample_manifest_sha256=sample_sha, bootstrap_unit="one original pair per reference",
                units="fractions for accuracies and their paired changes; cosine for margins",
                success="Each of the two real instructions must score its annotated target strictly above the other's target.",
                arms=arms, comparisons=comparisons)


def analyze(args, dataset):
    root = args.output_root / dataset
    bench = load_split(args.data_root, dataset, "val")
    scope = scope_signature(bench)
    expected = dict(dataset=dataset, split="val", partial=False, queries=bench.total_queries,
                    protocol=PROTOCOL, scope_sha256=scope)
    source = args.output_root / "math_exploration_1203/shared_errors" / f"{dataset}.json"
    selected, key_hash = error_group(source, bench)
    _, _, images, meta = load_val_features(args.output_root, dataset, bench)
    pair_rows, _, sample_sha = sample_rows(root, bench, meta)
    if sample_sha != FROZEN[dataset][2]:
        raise ValueError("The original 512-pair manifest has changed")
    pair_targets = [np.stack([images[name].numpy() for name in r["targets"]]) for r in pair_rows]
    tables = {c: np.stack([images[key].numpy() for key in keys]) for c, keys in bench.galleries.items()}
    indices = {c: {key: i for i, key in enumerate(keys)} for c, keys in bench.galleries.items()}
    hits, margins, pairs, identities = {}, {}, {}, {}
    budget = None
    for arm in tqdm(ARMS, desc=f"Read official predictions and score saved vectors ({dataset})"):
        run = run_name(args, arm)
        train = root / run / "train/math_head"
        path = root / run / "eval/math_head/val/all"
        cfg, evaluation = read_json(train / "config.json"), read_json(path / "config.json")
        matched = {k: cfg[k] for k in ("limit", "seed", "width", "global_batch", "lr", "temperature",
                                        "epochs", "world", "train_scope", "raw_cache", "ridge", "structure", "objective")}
        if (cfg["arm"] != arm or evaluation["arm"] != arm or cfg["limit"] != 0
                or (budget is not None and budget != matched)):
            raise ValueError(f"Expected matched full training for {run}")
        budget = matched
        _, hits[arm] = load_run(path, bench, expected, run, "math_head")
        vectors, checkpoint = read_vectors(root, bench, run, meta)
        if checkpoint != digest_file(train / "adapter.pt"):
            raise ValueError(f"Official validation used a different checkpoint for {arm}")
        identities[arm] = dict(run=run, adapter_sha256=checkpoint, metrics_sha256=digest_file(path / "metrics.json"))
        margins[arm] = cutoff_gaps(bench, vectors, tables, indices, hits[arm])
        scores = np.stack([np.stack([vectors[key] for key in pair["ids"]]) @ target.T
                           for pair, target in zip(pair_rows, pair_targets, strict=True)]).astype(np.float64)
        pairs[arm], _ = measures(scores)
    groups = {"complete_validation": np.ones(len(selected), dtype=bool),
              "previous_three_heads_missed_both_cutoffs": selected, "remaining_queries": ~selected}
    report = {**expected, "source_heads": list(OLD_HEADS), "frozen_group_file_sha256": digest_file(source),
              "frozen_group_keys_sha256": key_hash, "val_cache_sha256": meta["config_sha256"], "methods": identities,
              "training_budget": budget, "seed": 42, "bootstrap_draws": args.draws,
              "group_definition": "Frozen list of queries on which every previous head missed both official cutoffs.",
              "selection_bias": "The previous heads' labeled validation mistakes defined this group. Conditional gains "
                                "on it do not estimate performance on fresh queries. The remaining queries and the full split are reported.",
              "retrieval_units": "Recall and differences are category-macro percent/percentage points. Fixed and lost are query counts. "
                                 "Gap is target cosine minus the k-th highest non-reference, non-target rival in the same search pool; "
                                 "gap summaries are arithmetic query means/medians. Exact ties inherit the saved official rank.",
              "groups": {name: group_report(bench, mask, hits, margins, args.draws) for name, mask in groups.items()},
              "same_reference_pairs": pair_report(pairs, sample_sha, args.draws)}
    dest = args.output_root / "two_layers_14_28/errors" / f"{dataset}.json"
    write_json(dest, report)
    print(f"{dataset}: {int(selected.sum())} predefined errors, {int((~selected).sum())} remaining, "
          f"{len(pair_rows)} original instruction pairs. Wrote {dest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["fashioniq", "cirr", "both"], default="both")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("--draws must be at least two")
    args.limit = 0
    for ds in (("fashioniq", "cirr") if args.dataset == "both" else (args.dataset,)):
        analyze(args, ds)
