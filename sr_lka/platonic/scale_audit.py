"""Evaluate a uniform Qwen/DINO mixture and calculate label-aware ceilings for its score family."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from metrics import PROTOCOL, rank_query, scope_signature, summarize
from runtime import digest_file, read_json, stage_directory, write_json
from sr_lka.features import load_tensor
from sr_lka.platonic.full_gallery import complete_query
from sr_lka.platonic.transfer import dino_cache, load_dino, load_native, native_stage


GRID = (0., .05, .10, .20, .35, .50, .75, 1.)


def rank_states(a, b, crosses, bins, count, mask):
    """Target-favorable ranks at 0, just after 0, every intersection, its right interval, and 1."""
    at_zero = 1 + int(((a > 0) & mask).sum())
    after_zero = at_zero + int(((a == 0) & (b > 0) & mask).sum())
    at_one = 1 + int(((b > 0) & mask).sum())
    down = np.bincount(bins[mask[crosses] & (a[crosses] > 0)], minlength=count)
    up = np.bincount(bins[mask[crosses] & (a[crosses] < 0)], minlength=count)
    after = after_zero + np.cumsum(up - down)
    at = after - up
    pareto = 1 + int(((a > 0) & (b > 0) & mask).sum())
    return np.concatenate(([at_zero, after_zero], at, after, [at_one])), pareto


def query_bound(q, names, index, native, dino):
    # FP32 endpoint scores are treated as real numbers for the analytic bound. A strict
    # tie favors the target in the bound, while grid evaluations use the official argsort.
    target = index[q.target]
    a = native.astype(np.float64) - float(native[target])
    b = dino.astype(np.float64) - float(dino[target])
    legal = np.ones(len(names), dtype=bool)
    legal[[target, index[q.reference]]] = False
    crosses = np.flatnonzero(legal & (((a > 0) & (b < 0)) | ((a < 0) & (b > 0))))
    events, bins = np.unique(a[crosses] / (a[crosses] - b[crosses]), return_inverse=True)
    n = len(events)
    global_ranks, pg = rank_states(a, b, crosses, bins, n, legal)
    pareto = dict(key=q.key, category=q.category, global_rank=pg)
    independent = dict(key=q.key, category=q.category, global_rank=int(global_ranks.min()))
    if q.category == "cirr":
        group = np.zeros(len(names), dtype=bool)
        group[[index[m] for m in q.group]] = True
        subset, ps = rank_states(a, b, crosses, bins, n, group & legal)
        pareto["subset_rank"] = ps
        independent["subset_rank"] = int(subset.min())
        primary = .5 * ((global_ranks <= 5).astype(float) + (subset <= 1))
    else:
        primary = .5 * ((global_ranks <= 10).astype(float) + (global_ranks <= 50))
    # Store only score changes relevant to the primary metric. This also makes the global
    # exact sweep affordable without constructing a queries-by-breakpoints table.
    right = primary[2+n:-1]
    previous = np.r_[primary[1], right][:-1]
    point_change = primary[2:2+n] - previous
    right_change = right - previous
    active = (point_change != 0) | (right_change != 0)
    return pareto, independent, primary[[0, 1, -1]], float(primary.max()), (
        events[active], point_change[active], right_change[active])


def global_ceiling(endpoint_sums, events):
    level = endpoint_sums[1]
    best = max(endpoint_sums)
    for alpha in sorted(events):
        spike, step = events[alpha]
        best = max(best, level + spike, level + step)
        level += step
    return float(best)


@torch.no_grad()
def run(args):
    ds = args.dataset
    src = args.runs / "_checks/platonic_full_gallery" / ds
    fit_cfg = read_json(src / "config.json")
    adapter = native_stage(args) / "adapter.pt"
    if (fit_cfg["adapter"] != digest_file(adapter)
            or fit_cfg["dino"]["val"] != digest_file(dino_cache(args, "val"))):
        raise ValueError("Frozen head or DINO gallery differs from the fitted full-gallery alignment")
    dest = args.runs / "_checks/platonic_scale_audit" / ds
    config = dict(dataset=ds, protocol=PROTOCOL, grid=list(GRID), source=digest_file(Path(__file__)),
                  transfer=digest_file(src / "config.json"), maps=digest_file(src / "maps.pt"))
    with stage_directory(dest, config, args.clean, 0):
        if (dest / "summary.json").exists():
            print(f"Already audited {dest}", flush=True)
            return
        val = load_native(args, "val")
        bench = val.replay.bench
        w = load_tensor(src / "maps.pt")
        basis = {k: v.cuda() for k, v in load_tensor(adapter)["weights"]["basis"].items()}
        full, fold_error = complete_query(val, basis)
        dquery = full @ w["ridge"].cuda().T
        dgall = load_dino(args, "val", val.replay) - w["dcenter"].cuda()
        gain = float(w["ridge_gain"])
        if not np.isfinite(gain) or gain <= 0:
            raise ValueError("The train-only DINO calibration factor must be positive and finite")
        gallery_ids = {n: i for i, n in enumerate(val.replay.names)}
        columns = {c: [gallery_ids[n] for n in names] for c, names in bench.galleries.items()}
        positions = {c: {n: i for i, n in enumerate(names)} for c, names in bench.galleries.items()}
        counts = Counter(q.category for q in bench.queries)
        metric_weight = {c: 100 / len(counts) / count for c, count in counts.items()}
        ends, per_query_best = np.zeros(3), 0.
        steps = defaultdict(lambda: np.zeros(2))
        grid = [[] for _ in GRID]
        pareto, independent = [], []
        for block in tqdm(torch.arange(len(bench.queries), device=full.device).split(64), desc="Audit scores and crossings"):
            q_scores = val.scores(block).float().cpu().numpy()
            d_scores = (gain * (dquery[block] @ dgall.T)).float().cpu().numpy()
            for i, nq, nd in zip(block.tolist(), q_scores, d_scores, strict=True):
                q = bench.queries[i]
                c = q.category
                names, order, index = bench.galleries[c], columns[c], positions[c]
                x, y = nq[order], nd[order]
                for alpha, records in zip(GRID, grid, strict=True):
                    records.append(rank_query(q, names, (1. - alpha) * x + alpha * y, index))
                p, r, boundary, best, (times, spikes, right) = query_bound(q, names, index, x, y)
                pareto.append(p)
                independent.append(r)
                weight = metric_weight[c]
                ends += weight * boundary
                per_query_best += weight * best
                for time, spike, delta in zip(times, spikes, right, strict=True):
                    steps[time] += weight * np.array([spike, delta])
        cutoffs = [("global_rank", 1), ("global_rank", 10), ("global_rank", 50)] if ds == "fashioniq" else [
            ("global_rank", 1), ("global_rank", 5), ("subset_rank", 1)]
        irrecoverable = {f"{field}@{k}": sum(row[field] > k for row in pareto) for field, k in cutoffs}
        result = dict(dataset=ds, protocol=PROTOCOL, scope=scope_signature(bench), train_gain=gain, fold_error=fold_error,
                      fixed_global_grid=[dict(alpha=a, **summarize(ds, rows)) for a, rows in zip(GRID, grid, strict=True)],
                      label_aware_bounds=dict(
                          best_one_global_linear_primary=global_ceiling(ends, steps),
                          best_individual_linear_primary=float(per_query_best),
                          separately_best_individual_linear_cutoffs=summarize(ds, independent),
                          pareto_strictly_dominating=summarize(ds, pareto), pareto_irrecoverable_queries=irrecoverable),
                      interpretation="All bounds favor the target on ties. Independent cutoff optima can use different weights. "
                                     "Strict Pareto dominance bounds fusions that preserve jointly strict improvement, "
                                     "including every nonzero nonnegative linear mixture.")
        write_json(dest / "summary.json", result)
        print(ds, result["label_aware_bounds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--dino-root", type=Path)
    parser.add_argument("--clean", action="store_true")
    run(parser.parse_args())
