"""Audit the instruction-induced displacement as an independent retrieval view.

The Chebyshev-style reduction used here is exact: for a fixed query,
(g_c - g_r) . delta equals g_c . delta minus a query constant, so ranking by
"does the candidate move in the requested direction" is ranking the gallery
against the displacement vector itself. This module compares that view with the
published dual readout and a cosine-normalised variant on the complete gallery.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from gallery_cache import shard_file, shards
from metrics import normalized_features, rank_query, summarize
from runtime import distributed, read_json, write_json
from sr_lka.features import load_tensor
from sr_lka.platonic import dual_readout
from sr_lka.platonic.assignment_inference import prepare_native
from sr_lka.platonic.raw_verify import official_gallery
from sr_lka.platonic.task_edit_head import load_inputs
from sr_lka.platonic.transfer import native_stage


LAMBDAS = (0.2, 0.4, 0.6, 0.8, 1.0, 1.5)
# Ranks for the intrinsic-dimension probe. A displacement that survives a rank-k
# reconstruction says the variation lives in k directions, which is the assumption
# behind treating it with a small prototype dictionary.
RANKS = (8, 16, 32, 64, 128, 256)


def principal_basis(x, rank):
    mean = x.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
    return mean, np.ascontiguousarray(vt[:rank])


def project(x, mean, basis):
    return (x - mean) @ basis.T @ basis + mean


def collect_deltas(bench, qt, raw, batch):
    """Gather the instruction displacement for every query in benchmark order."""
    out = []
    for a, b in tqdm(list(shards(len(bench.queries), batch)), desc="collect displacements", leave=False):
        queries = bench.queries[a:b]
        source = load_tensor(shard_file(raw, a, b, "pt"))
        if source["ids"] != [q.key for q in queries]:
            raise ValueError(f"Native query identity differs at {a}:{b}")
        qn = normalized_features(source["features"])
        qw = normalized_features(qt[a:b])
        out.append(unit(unit(qw[:, :2048]) - unit(qn[:, :2048])).astype(np.float32))
    return np.concatenate(out)


def zscore(scores):
    """Per-query standardisation makes two views comparable without a global weight."""
    return (scores - scores.mean(-1, keepdims=True)) / (scores.std(-1, keepdims=True) + 1e-6)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def oracle(records):
    out = []
    for group in records:
        base = dict(group[0])
        base["global_rank"] = min(r["global_rank"] for r in group)
        if "subset_rank" in base:
            base["subset_rank"] = min(r["subset_rank"] for r in group)
        out.append(base)
    return out


@torch.inference_mode()
def run(args, device):
    data, task, tokens = load_inputs(args, "val", device)
    bench = data.bench
    root = args.runs / "_checks"
    dual = root / "platonic_dual_readout" / args.dataset
    head = root / "platonic_task_edit_head" / args.dataset
    official, cfg, ctx = prepare_native(args, bench, native_stage(args), 0, 1, device)
    raw = root / "platonic_raw" / args.dataset / "queries"
    width = load_tensor(native_stage(args) / "adapter.pt")["model_args"]["rank"]
    gn = official_gallery(bench, official.parent / "gallery_cache", cfg, 2048 + width + 1)
    x = gn[:, :2048]
    data.gallery = (F.normalize(x.to(device), dim=1), data.gallery[1])
    old = read_json(dual / "calibration.json")
    qt, gt = dual_readout.task_vectors(head, data, task, tokens, torch.arange(len(task), device=device),
                                       torch.arange(old["train_rows"]), "full_fit")
    if all(v == 0 for v in old["task_scales"].values()):
        gt = x
    qt, gt = qt.cpu(), gt.cpu()
    pos = {n: i for i, n in enumerate(data.names)}
    cols = {c: [pos[n] for n in names] for c, names in bench.galleries.items()}
    index = {c: {n: i for i, n in enumerate(names)} for c, names in bench.galleries.items()}
    tables = {c: (normalized_features(gn[ix]), normalized_features(gt[ix])) for c, ix in cols.items()}
    # The native and task endpoints live in 2113 and 2240 dimensions; only the shared 2048
    # visual block supports a displacement. Both sides are renormalised on that block.
    visual = normalized_features(gn[:, :2048])
    visuals = {c: visual[ix] for c, ix in cols.items()}
    w = old["task_weight"]
    # The intrinsic-dimension probe: rebuild every displacement from its top-k principal
    # subspace and rerun the anchored view. No target is consulted, so this measures how
    # many directions the instruction actually uses, not how well it can be predicted.
    deltas = collect_deltas(bench, qt, raw, cfg["batch_size"])
    bases = {k: principal_basis(deltas, k) for k in RANKS}
    reconstructed = {k: project(deltas, *bases[k]).astype(np.float32) for k in RANKS}
    for k in RANKS:
        residual = deltas - reconstructed[k]
        print(args.dataset, f"rank{k} residual={np.linalg.norm(residual, axis=1).mean():.4f}", flush=True)
    arms = ("fused", "shift", "direction", "anchor", "calib", "calib50", "calib60", "calib70", "calib80") + tuple(
        f"{kind}{l:g}" for kind in ("gate", "gatedir", "gateanchor") for l in LAMBDAS) + tuple(
        f"apca{k}" for k in RANKS)
    rows = {a: [None] * len(bench.queries) for a in arms}
    routing = {a: [] for a in ("fused_hit_shift_hit", "fused_hit_shift_miss",
                               "fused_miss_shift_hit", "fused_miss_shift_miss")}
    margins = {a: [] for a in ("fused_hit_shift_hit", "fused_hit_shift_miss",
                               "fused_miss_shift_hit", "fused_miss_shift_miss")}
    batch = cfg["batch_size"]
    for a, b in tqdm(list(shards(len(bench.queries), batch)), desc=f"{args.dataset} displacement audit"):
        queries = bench.queries[a:b]
        source = load_tensor(shard_file(raw, a, b, "pt"))
        if source["ids"] != [q.key for q in queries]:
            raise ValueError(f"Native query identity differs at {a}:{b}")
        qn, qw = normalized_features(source["features"]), normalized_features(qt[a:b])
        qn_vis, qw_vis = unit(qn[:, :2048]), unit(qw[:, :2048])
        delta = unit(qw_vis - qn_vis)
        for c in dict.fromkeys(q.category for q in queries):
            ix = [i for i, q in enumerate(queries) if q.category == c]
            n, t = tables[c]
            nv = visuals[c]
            left, right = qn[ix] @ n.T, qw[ix] @ t.T
            fused = np.float32(1 - w) * left + np.float32(w) * right
            shift = delta[ix] @ nv.T
            refs = np.array([index[c][queries[i].reference] for i in ix])
            gr = nv[refs]
            qwi = qw_vis[ix]
            numerator = (nv @ qwi.T).T - np.einsum("ij,ij->i", gr, qwi)[:, None]
            sim = np.clip((nv @ gr.T).T, -1.0, 1.0)
            chord = np.sqrt(np.maximum(2 - 2 * sim, 1e-6))
            direction = numerator / chord
            # (g_c - g_r).(q_t - g_r) / |g_c - g_r| equals the angular term plus half the
            # chord, so the anchored view rewards a correct direction *and* a real move.
            anchor = direction + chord / 2
            views = {"fused": fused, "shift": shift, "direction": direction, "anchor": anchor}
            # Per-query calibration removes the candidate-distribution scale that one global
            # weight cannot adapt to; it isolates how much of the fusion loss is rescaling.
            zl = (left - left.mean(1, keepdims=True)) / (left.std(1, keepdims=True) + 1e-6)
            zr = (right - right.mean(1, keepdims=True)) / (right.std(1, keepdims=True) + 1e-6)
            views["calib"] = np.float32(1 - w) * zl + np.float32(w) * zr
            for ww in (0.5, 0.6, 0.7, 0.8):
                views[f"calib{int(ww * 100)}"] = np.float32(1 - ww) * zl + np.float32(ww) * zr
            # A displacement only carries meaning inside the neighbourhood of the reference
            # image, so the gate suppresses it for far candidates and keeps the global order.
            gate = (sim + 1) / 2
            for l in LAMBDAS:
                views[f"gate{l:g}"] = fused + np.float32(l) * shift * gate
                views[f"gatedir{l:g}"] = fused + np.float32(l) * direction * gate
                views[f"gateanchor{l:g}"] = fused + np.float32(l) * anchor * gate
            # Same anchored view, but the displacement is rebuilt from k principal
            # directions. If a small k matches the full-rank arm, the variation is
            # low-dimensional and a prototype dictionary is a faithful quantisation.
            for k in RANKS:
                qwk = unit(qn_vis[ix] + reconstructed[k][a:b][ix])
                num_k = (nv @ qwk.T).T - np.einsum("ij,ij->i", gr, qwk)[:, None]
                views[f"apca{k}"] = fused + (num_k / chord + chord / 2) * gate
            for name, scores in views.items():
                for j, i in enumerate(ix):
                    rows[name][a + i] = rank_query(queries[i], bench.galleries[c], scores[j], index[c])
            if bench.dataset == "cirr":
                # Within one reference group every candidate is the same garment, so this
                # isolates whether a displacement signal can be trusted on its own.
                for j, i in enumerate(ix):
                    q = queries[i]
                    group = [index[c][m] for m in q.group if m != q.reference]
                    truth = index[c][q.target]
                    f_hit = int(group[int(np.argmax(fused[j][group]))] == truth)
                    s_hit = int(group[int(np.argmax(shift[j][group]))] == truth)
                    bucket = f"fused_{'hit' if f_hit else 'miss'}_shift_{'hit' if s_hit else 'miss'}"
                    routing[bucket].append(q.key)
                    order = np.sort(shift[j][group])[::-1]
                    margins[bucket].append(float(order[0] - order[1]) if len(order) > 1 else 0.0)
    summary = {}
    for name in arms:
        if any(r is None for r in rows[name]):
            continue
        summary[name] = summarize(args.dataset, rows[name])["metrics"]
        print(args.dataset, name, summary[name], flush=True)
    if "fused" in summary:
        for name in ("shift", "direction"):
            if name in summary:
                summary[f"oracle_fused_{name}"] = summarize(
                    args.dataset, oracle([[rows["fused"][i], rows[name][i]] for i in range(len(rows["fused"]))]))["metrics"]
                print(args.dataset, "oracle_fused_" + name, summary["oracle_fused_" + name], flush=True)
        summary["oracle_three"] = summarize(args.dataset, oracle(
            [[rows["fused"][i], rows["shift"][i], rows["direction"][i]] for i in range(len(rows["fused"]))]))["metrics"]
        print(args.dataset, "oracle_three", summary["oracle_three"], flush=True)
    dest = root / "platonic_displacement_audit" / args.dataset
    dest.mkdir(parents=True, exist_ok=True)
    route = {b: dict(count=len(v),
                     margin_mean=float(np.mean(margins[b])) if margins[b] else 0.0,
                     margin_median=float(np.median(margins[b])) if margins[b] else 0.0)
             for b, v in routing.items()}
    for b, v in route.items():
        print(args.dataset, "routing", b, v, flush=True)
    write_json(dest / "summary.json", dict(dataset=args.dataset, queries=len(bench.queries),
                                           task_weight=w, lambdas=list(LAMBDAS), metrics=summary,
                                           subset_routing=route))
    print("written", dest / "summary.json", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    p.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.set_defaults(split="val")
    args = p.parse_args()
    with distributed() as (rank, world, device):
        if rank == 0 and world == 1:
            run(args, device)
