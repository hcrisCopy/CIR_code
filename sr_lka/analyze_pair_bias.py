"""Decompose the four saved candidate scores for each fixed same-reference validation pair."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, scope_signature
from runtime import digest_file, read_json, write_json
from sr_lka.analyze_two_layer_errors import FROZEN
from sr_lka.math_val_cache import load_val_features
from sr_lka.probe_pair_local_layers import PAIR_SHARD
from sr_lka.probe_pooled_pairs import RUNS, measures, read_vectors, sample_rows
from sr_lka.train_two_layers import ARMS, run_name


def sample_id(dataset, row):
    text = json.dumps([dataset, row["reference"], sorted(row["ids"])], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def quantiles(values):
    levels = (0.1, 0.25, 0.5, 0.75, 0.9)
    if not len(values):
        return None
    return dict(zip(("p10", "p25", "p50", "p75", "p90"), np.quantile(values, levels).tolist(), strict=True))


def rate(mask, population, weights):
    numerator, denominator = int(mask.sum()), int(population.sum())
    if np.any(mask & ~population):
        raise ValueError("Rate numerator is not a subset of its denominator")
    if not denominator:
        return dict(count=numerator, denominator=0, fraction=None, ci95=None, nonempty_bootstrap_draws=0)
    totals = weights @ population
    keep = totals > 0
    estimates = (weights @ mask)[keep] / totals[keep]
    bounds = np.quantile(estimates, [.025, .975]).tolist() if len(estimates) else None
    return dict(count=numerator, denominator=denominator, fraction=numerator/denominator,
                ci95=bounds, nonempty_bootstrap_draws=int(keep.sum()))


def decompose(rows, pair_ids, matrices, weights):
    scores = np.asarray(matrices, dtype=np.float64)
    if scores.shape != (len(rows), 2, 2) or not np.isfinite(scores).all():
        raise ValueError("Required one finite 2-by-2 score matrix per fixed reference")
    data, _ = measures(scores)
    a, b = data["margin_A"], data["margin_B"]
    u, v = (a+b)/2, (a-b)/2
    assigned, both = u > 0, u > np.abs(v)
    if (not np.array_equal(assigned, data["mean_assignment_correct"])
            or not np.array_equal(both, data["both_correct"])
            or not np.allclose(u+v, a, rtol=0, atol=1e-12) or not np.allclose(u-v, b, rtol=0, atol=1e-12)):
        raise ValueError("Decomposed decisions differ from direct score comparisons")
    masked = assigned & ~both
    all_rows = np.ones(len(rows), dtype=bool)
    groups = {"assignment_nonpositive": ~assigned, "assignment_positive_not_both": masked, "both_positive": both}
    overview = {}
    for group, mask in groups.items():
        order = sorted(np.flatnonzero(mask), key=lambda i: pair_ids[i])
        examples = [dict(pair_id=pair_ids[i], edits=rows[i]["captions"], a=float(a[i]), b=float(b[i]),
                         u=float(u[i]), v=float(v[i])) for i in order[:2]]
        overview[group] = dict(count=int(mask.sum()), fraction=float(mask.mean()), examples=examples,
                               quantiles={k: quantiles(x[mask]) for k, x in
                                          (("u", u), ("v", v), ("abs_v", abs(v)), ("u_minus_abs_v", u-abs(v)))})
    return dict(pairs=len(rows), assignment_wins=int(assigned.sum()), both_wins=int(both.sum()),
                exactly_one_or_two_direction_ties=int(((a == 0) | (b == 0)).sum()),
                assignment_ties=int((u == 0).sum()), masked_among_all=rate(masked, all_rows, weights),
                masked_among_assignment_wins=rate(masked, assigned, weights),
                masked_among_not_both=rate(masked, ~both, weights),
                all_pair_quantiles={k: quantiles(x) for k, x in
                                    (("a", a), ("b", b), ("u", u), ("v", v), ("abs_v", abs(v)))}, groups=overview)


def saved_matrices(rows, original, methods):
    if len(rows) != len(original):
        raise ValueError("Incomplete saved pair-score source")
    for row, gold in zip(rows, original, strict=True):
        fields = ("reference", "ids", "targets", "captions") if "captions" in row else ("reference", "ids", "targets")
        if any(row[field] != gold[field] for field in fields) or set(row["scores"]) != set(methods):
            raise ValueError(f"Saved score sample IDs, instructions, targets or methods differ for {gold['ids']}")
    return {method: np.asarray([row["scores"][method] for row in rows], dtype=np.float64) for method in methods}


def analyze(args, dataset):
    root = args.output_root / dataset
    bench = load_split(args.data_root, dataset, "val")
    _, _, images, native = load_val_features(args.output_root, dataset, bench)
    rows, previous, sample_hash = sample_rows(root, bench, native)
    ids = [sample_id(dataset, row) for row in rows]
    if (len(rows) != 512 or len(set(ids)) != len(rows) or sample_hash != FROZEN[dataset][2]
            or native["protocol"] != PROTOCOL):
        raise ValueError("Expected the previously fixed 512-reference sample and original protocol")
    pool_path = args.output_root / "math_exploration_1203/pooled_pairs" / f"{dataset}.json"
    local = args.output_root / "two_layers_14_28/local_pairs" / dataset
    pool = read_json(pool_path)
    cfg, local_summary = read_json(local / "config.json"), read_json(local / "summary.json")
    expected = dict(dataset=dataset, split="val", sample_sha256=sample_hash, scope_sha256=scope_signature(bench),
                    references=len(rows), seed=42)
    if (any(report[k] != v for report in (pool, cfg, local_summary) for k, v in expected.items())
            or cfg["limit"] != 0 or cfg["native_sha256"] != native["config_sha256"]
            or pool["val_cache"] != native["config_sha256"] or pool["protocol"] != PROTOCOL
            or any(local_summary[k] != v for k, v in cfg.items())):
        raise ValueError("Pooled and local scores differ from the complete fixed pair sample or native gallery")
    local_rows = [r for a, b in shards(len(rows), PAIR_SHARD)
                  for r in read_json(shard_file(local / "scores", a, b, "json"))]
    if any("captions" not in row for row in local_rows):
        raise ValueError("The local-score source is missing original instructions")
    original = saved_matrices(rows, rows, ("base", "control", "paired"))
    pooled = saved_matrices(pool["cases"], rows, RUNS)
    local_scores = saved_matrices(local_rows, rows, ("l14_local", "l14_mean", "l28_local", "l28_mean"))
    scores = {**original, **pooled, **local_scores}
    n = len(rows)
    weights = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=args.draws)
    methods = {k: decompose(rows, ids, v, weights) for k, v in scores.items()}
    for name in scores:
        if name in original:
            old = previous["methods"][name]
            old_measures = old
            if not np.array_equal(measures(scores[name])[1], [row["correct"][name] for row in rows]):
                raise ValueError(f"Per-instruction wins disagree with the original scores for {dataset}/{name}")
        elif name in pooled:
            old_measures = pool["methods"][name]["metrics"]
        else:
            old_measures = local_summary["methods"][name]["metrics"]
        observed = methods[name]
        old_values = [old_measures[k]["mean"] for k in ("both_correct", "mean_assignment_correct", "mean_margin")]
        values = [observed["both_wins"]/n, observed["assignment_wins"]/n, measures(scores[name])[0]["mean_margin"].mean()]
        if not np.allclose(old_values, values, atol=1e-12, rtol=0):
            raise ValueError(f"Cannot reproduce the original score means for {dataset}/{name}")

    targets = [np.stack([images[k].numpy() for k in row["targets"]]) for row in rows]
    available, unavailable = {}, []
    runs = ["math_free_gallery", "math_adaptive_real", *[run_name(args, arm) for arm in ARMS]]
    for run in tqdm(runs, desc=f"Read completed validation heads ({dataset})"):
        folder = root / run / "eval/math_head/val/all"
        if not (folder / "metrics.json").exists():
            unavailable.append(run)
            continue
        vectors, checkpoint = read_vectors(root, bench, run, native)
        train = root / run / "train/math_head"
        training = read_json(train / "config.json")
        if training["limit"] != 0 or checkpoint != digest_file(train / "adapter.pt"):
            raise ValueError(f"Expected a full-training checkpoint matching the saved validation scores for {run}")
        matrices = [np.stack([vectors[k] for k in row["ids"]]) @ t.T for row, t in zip(rows, targets, strict=True)]
        methods[run] = decompose(rows, ids, matrices, weights)
        available[run] = dict(checkpoint_sha256=checkpoint, val_metrics_sha256=digest_file(folder / "metrics.json"))

    path = args.output_root / "two_layers_14_28/pair_bias" / f"{dataset}.json"
    write_json(path, dict(**expected, protocol=PROTOCOL, draws=args.draws, methods=methods,
               source=dict(original_sample_config_sha256=sample_hash, pooled_scores_sha256=digest_file(pool_path),
                           local_summary_sha256=digest_file(local/"summary.json"), native_sha256=native["config_sha256"],
                           scored_validation_heads=available, heads_without_completed_validation=unavailable),
               definitions=dict(a="s11-s12", b="s22-s21", u="(a+b)/2", v="(a-b)/2",
                                assignment_positive="u>0", both_positive="u>|v|",
                                masked="0<u<=|v|; includes a tied individual direction",
                                common_preference="Positive v favors candidate A on average across the two edits.",
                                examples="Two lexicographically smallest unsigned sample hashes per group, or all if fewer. "
                                         "ID hashes the dataset, reference and the two sorted official query IDs.",
                                intervals="95% percentile bootstrap over the fixed references. Conditional rates "
                                          "recompute the ratio on each nonempty resample."),
               interpretation="All rates are fractions. This is an algebraic two-target diagnostic with one "
                              "sample per reference. A positive assignment with insufficient margin over the shared "
                              "candidate preference cannot make both edits win independently. The common preference "
                              "may reflect genuinely shared content or annotation ambiguity. Scores have method-specific "
                              "scales; neither the decomposition nor examples establish a causal visual bias."))
    for name, result in methods.items():
        stat = result["masked_among_assignment_wins"]
        print(f"{dataset}/{name}: positive assignment but not both = {stat['count']}/{stat['denominator']}", flush=True)
    print(f"Wrote {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["both", "fashioniq", "cirr"], default="both")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("At least two bootstrap draws are required")
    args.limit = 0
    for dataset in (("fashioniq", "cirr") if args.dataset == "both" else (args.dataset,)):
        analyze(args, dataset)


if __name__ == "__main__":
    main()
