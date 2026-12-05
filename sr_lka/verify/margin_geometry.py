"""Measure how much of the query-to-target displacement the ranking actually needs.

For a query with inner-product score <q, c>, the order inside a shortlist depends on q only
through its projections onto the shortlist. The smallest correction that puts the target ahead of
every competitor with margin m is therefore

    delta* = argmin ||delta||  s.t.  <q + delta, t - c_j> >= m_j  for every competitor j

which lives in span{t - c_j}. If ||delta*|| is much smaller than ||t - q||, then regressing the
target vector solves a strictly harder problem than the metric asks for, and the reducible part of
the problem has at most (#competitors) dimensions. This script reports those two numbers per
branch. It reads only archived vectors and never looks at test labels.

Outputs (relative to --runs):
    _checks/verify_geometry/{dataset}/{split}/summary.json
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import normalized_features
from runtime import digest_file, distributed, read_json, write_json
from sr_lka.features import load_tensor
from sr_lka.platonic import dual_readout, short_inference as si
from sr_lka.verify.scores import branches


MARGIN = 0.0


def smallest_correction(anchor, target, competitors, margin):
    """Exact dual solution by enumerating active sets (K is small).

    min ||delta||^2  s.t.  <anchor + delta, target - c_j> >= margin  for every j
    Dual: min 1/2 lam' G lam - s' lam, lam >= 0, with G = A A' and s = b - A anchor.
    A subset of active constraints with a non-negative multiplier vector and dual feasibility
    G lam >= s is a KKT point; the cheapest such point is the optimum.
    """
    gaps = target[None, :] - competitors
    slack = margin - gaps @ anchor
    gram = gaps @ gaps.T
    index = np.arange(len(slack))
    best, best_value = None, np.inf
    for mask in range(1, 1 << len(slack)):
        active = index[(mask >> index) & 1 == 1]
        lam = np.zeros(len(slack))
        try:
            lam[active] = np.linalg.solve(gram[np.ix_(active, active)], slack[active])
        except np.linalg.LinAlgError:
            continue
        if lam[active].min() < -1e-9:
            continue
        lam = np.maximum(lam, 0.0)
        if (gram @ lam - slack).min() < -1e-7:
            continue
        value = lam @ gram @ lam
        if value < best_value:
            best, best_value = lam, value
    if best is None:
        raise ValueError("No feasible ranking constraint set was found")
    delta = best @ gaps
    if (gaps @ delta - slack).min() < -1e-6:
        raise ValueError("Projected correction violates a ranking constraint")
    return delta


def subspace_energy(anchor, target, competitors):
    """Fraction of ||target - anchor||^2 that the competitor directions can address at all."""
    residual = target - anchor
    basis = competitors - anchor
    # Orthonormalise the competitor directions; the projection captures what any correction can move.
    q, _ = np.linalg.qr(basis.T)
    projected = q @ (q.T @ residual)
    return float(projected @ projected / max(residual @ residual, 1e-12))


def analyse(args, bench, parts, dense, rows, rank):
    """Geometry per branch on the archived shortlist of each query."""
    report = {}
    for name, (query, gallery) in {
            "native": (parts["native_q"], parts["native_g"]),
            "task": (parts["task_q"][:, :2048], parts["task_g"][:, :2048])}.items():
        ratios, cosines, energies = [], [], []
        for row in tqdm(rows, desc=f"Minimal boundary correction on the {name} branch", disable=rank != 0):
            query_row = bench.queries[int(row)]
            names = bench.galleries[query_row.category]
            position = {n: i for i, n in enumerate(names)}
            if query_row.target is None or query_row.target not in position:
                raise ValueError("This diagnostic needs labelled targets inside the gallery")
            anchor = query[row].numpy()
            target = gallery[position[query_row.target]].numpy()
            score = dense[f"scores/{query_row.category}"][int(row)].astype(np.float32)
            score[position[query_row.reference]] = -np.inf
            shortlist = np.argsort(-score, kind="stable")[:args.topk]
            shortlist = [i for i in shortlist if names[i] != query_row.target][:args.topk]
            competitors = gallery[shortlist].numpy()
            delta = smallest_correction(anchor, target, competitors, MARGIN)
            displacement = target - anchor
            ratios.append(np.linalg.norm(delta) / max(np.linalg.norm(displacement), 1e-9))
            cosines.append(float(delta @ displacement / max(np.linalg.norm(delta) * np.linalg.norm(displacement), 1e-12)))
            energies.append(subspace_energy(anchor, target, competitors))
        report[name] = dict(queries=len(ratios), topk=args.topk,
                            norm_ratio=dict(mean=float(np.mean(ratios)), median=float(np.median(ratios))),
                            cosine=dict(mean=float(np.mean(cosines)), median=float(np.median(cosines))),
                            addressable=dict(mean=float(np.mean(energies)), median=float(np.median(energies))))
        print(name, report[name], flush=True)
    return report


@torch.inference_mode()
def run(args, rank, world, device):
    bench = load_split(args.data_root, args.dataset, args.split)
    run_dir = args.runs / args.dataset / si.RUN
    parts = branches(args, run_dir, bench, rank, world, device)
    source = args.runs / "_checks/verify_scores" / args.dataset / args.split
    dense = np.load(source / "scores.npz")
    if not read_json(source / "metrics.json")["released_rankings_exact"]:
        raise ValueError("Rebuild the archived short-readout scores first")
    # Native query shards keep the released 2113-dimensional adapter space.
    native_q = [torch.from_numpy(np.asarray(load_tensor(shard_file(parts["cache"], a, b, "pt"))["features"]))
                for a, b in shards(len(bench.queries), parts["config"]["batch_size"])]
    parts["native_q"] = torch.cat(native_q).float()
    parts["native_g"] = parts["gallery"].float()
    rows = np.arange(len(bench.queries)) if args.limit <= 0 else np.linspace(
        0, len(bench.queries) - 1, args.limit).astype(int)
    dest = args.runs / "_checks/verify_geometry" / args.dataset / args.split
    if rank == 0:
        dest.mkdir(parents=True, exist_ok=True)
        report = dict(dataset=args.dataset, split=args.split, margin=MARGIN, limit=args.limit,
                      branches=analyse(args, bench, parts, dense, rows, rank),
                      scores=digest_file(source / "scores.npz"), source=digest_file(Path(__file__)))
        write_json(dest / "summary.json", report)
        print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--split", default="val", choices=("val",))
    parser.add_argument("--topk", type=int, default=8, help="Competitors treated as the ranking boundary.")
    parser.add_argument("--limit", type=int, default=400, help="0 measures every query.")
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--dino-model", type=Path, default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--clean", action="store_true")
    parser.set_defaults(clean_queries=False)
    cli = parser.parse_args()
    with distributed() as runtime:
        run(cli, *runtime)
