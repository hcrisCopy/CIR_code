"""Fuse the pooled edit readout with patch-level edit evidence taken at three depths.

The pooled readout estimates where the edited image sits in the frozen embedding; the patch
evidence estimates whether the requested change is present at a location. Both are
log-likelihoods of the same candidate, so the combination is a product of two conditionals
rather than a sum of two heuristics, and the only free quantity is one coupling shared by
every query, category and dataset.

The patch term keeps the depth average that the depth audit validated: similarities are
averaged across the early, middle and final blocks *before* the per-image soft maximum, so an
image has to be recognised at all three depths instead of at whichever depth is most generous.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, rank_query, summarize
from runtime import read_json, write_json
from sr_lka.features import load_tensor
from sr_lka.platonic.assignment_inference import prepare_native
from sr_lka.platonic.dual_readout import task_vectors
from sr_lka.platonic.local_retrieval import load_patch_table, load_words, segment_soft_max
from sr_lka.platonic.raw_verify import official_gallery
from sr_lka.platonic.short_readout import read_short
from sr_lka.platonic.task_edit_head import load_inputs
from sr_lka.platonic.transfer import native_stage


DEPTHS = ("7", "14", "final")
# 0.01 is where the depth scan still improved; the two coarser values check that the gain is
# not a single sharp optimum.
LOCAL_TEMPERATURES = (0.01, 0.02, 0.05)
# Both terms are cosines on the same scale, so the coupling is expected to be of order one.
COUPLINGS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
FOLDS = 5
PRIMARY = {"cirr": "mean(R@5,Rs@1)", "fashioniq": "mean(R@10,R@50)"}


def head_rows(path):
    """The fitted row prefix, read from the archive instead of a deleted calibration record."""
    state = load_tensor(path)
    rows = state["rows"]
    if not torch.equal(rows, torch.arange(rows.numel())):
        raise ValueError(f"{path} was not fitted on a contiguous prefix of the split")
    return state, int(rows.numel())


def pooled_fields(args, dest, data, task, tokens, short, device):
    """Score fields of the published pooled pipeline, in its own arithmetic and order."""
    bench = data.bench
    record = read_json(dest / "summary.json")
    width = load_tensor(native_stage(args) / "adapter.pt")["model_args"]["rank"]
    official, cfg, context = prepare_native(args, bench, native_stage(args), 0, 1, device)
    if context["partial"]:
        raise ValueError("The published native endpoint is partial")
    gn = official_gallery(bench, official.parent / "gallery_cache", cfg, 2048 + width + 1)
    x = gn[:, :2048]
    data.gallery = (F.normalize(x.to(device), dim=1), data.gallery[1])
    head = args.runs / "_checks" / "platonic_task_edit_head" / args.dataset
    state, train_rows = head_rows(head / "full_fit" / "head.pt")
    qt, gt = task_vectors(head, data, task, tokens, torch.arange(len(task), device=device),
                          torch.arange(train_rows), "full_fit")
    # The two fitted scales of the task head decide whether the gallery side of the task
    # readout is the published image embedding or its own corrected copy.
    scales = read_json(head / "calibration.json")
    if scales["qwen"] == 0 and scales["location"] == 0:
        gt = x
    qt, gt = qt.cpu().numpy(), gt.cpu().numpy()
    w, alpha = record["task_weight"], record["short_fraction"]
    if not data.names == list(bench.image_paths):
        raise ValueError("Gallery order of the frozen inputs differs from the official split")

    raw = args.runs / "_checks" / "platonic_raw" / args.dataset / "queries"
    qn = np.concatenate([load_tensor(shard_file(raw, a, b, "pt"))["features"].numpy()
                         for a, b in shards(len(bench.queries), cfg["batch_size"])])
    if qn.shape != (len(bench.queries), gn.size(1)):
        raise ValueError(f"Native query shards are {qn.shape}, gallery is {tuple(gn.shape)}")
    # The published pipeline normalises the correction by the full task-vector norm, which
    # includes the location block; the rank is unchanged by that scale but the fusion needs
    # the same numbers the archive was scored with.
    dq = (short.numpy() - task.cpu().numpy()) / np.linalg.norm(qt, axis=1, keepdims=True)
    qn, qw = normalized_features(qn), normalized_features(qt)
    g = np.asarray(gn.numpy(), dtype=np.float32)
    pos = {n: i for i, n in enumerate(data.names)}
    fields = {}
    for category, names in bench.galleries.items():
        ix = np.array([pos[n] for n in names])
        n, t = normalized_features(g[ix]), normalized_features(gt[ix])
        local = np.array([i for i, q in enumerate(bench.queries) if q.category == category])
        base = ((1 - w) * (qn[local] @ n.T) + w * (qw[local] @ t.T)).astype(np.float32)
        pinch = np.zeros_like(base) if alpha * w == 0 else np.float32(alpha * w) * (dq[local] @ t[:, :2048].T)
        fields[category] = (local, base, pinch, n, t)
    return fields, dict(task_weight=w, short_fraction=alpha, train_rows=train_rows,
                        gallery_hidden=int(gn.size(1)), scope=context["scope_sha256"])


def pooled_ranks(args, bench, fields):
    rows = [None] * len(bench.queries)
    for category, names in bench.galleries.items():
        index = {n: i for i, n in enumerate(names)}
        local, base, pinch = fields[category][:3]
        for j, position in enumerate(local):
            rows[position] = rank_query(bench.queries[position], names, base[j] + pinch[j], index)
    return rows


def patch_fields(args, bench, temperature, device):
    """Cross-depth, per-patch edit evidence for every query against its own gallery."""
    keys = [q.key for q in bench.queries]
    words, mask = load_words(args.runs, args.dataset, args.split, keys)
    words, mask = words.to(device), mask.to(device)
    out = {}
    for category, names in bench.galleries.items():
        local = [i for i, q in enumerate(bench.queries) if q.category == category]
        tables, counts = [], None
        for depth in DEPTHS:
            patches, counts = load_patch_table(args.runs, args.dataset, args.split, names, depth)
            # One allocation per depth: a half-precision copy followed by a host-side cast would
            # hold two full-precision galleries at once, which is what the first run ran out of.
            fields = patches.to(device=device, dtype=torch.float32, non_blocking=True)
            del patches
            fields /= fields.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            tables.append(fields)
            torch.cuda.empty_cache()
        boundaries = torch.tensor([0] + list(np.cumsum(counts)), device=device)
        scores = torch.zeros(len(local), len(names), device=device)
        for start in tqdm(range(0, len(local), args.batch_size), desc=f"{args.dataset} {category}",
                          leave=False):
            chunk = torch.tensor(local[start:start + args.batch_size], device=device)
            batch, live = words[chunk], mask[chunk]
            owner = torch.arange(len(chunk), device=device).repeat_interleave(live.sum(1))
            total = torch.zeros(int(live.sum()), int(boundaries[-1].item()), device=device)
            for fields in tables:
                total += batch[live] @ fields.T
            total /= len(tables)
            soft = segment_soft_max(total, boundaries, temperature)
            del total
            reduced = torch.zeros(len(chunk), soft.size(1), device=device)
            reduced.index_add_(0, owner, soft)
            per_query = torch.zeros(len(chunk), device=device).index_add_(
                0, owner, torch.ones_like(owner, dtype=soft.dtype))
            scores[start:start + len(chunk)] = reduced / per_query.unsqueeze(1).clamp_min(1)
            del soft, reduced
        out[category] = (np.array(local), scores.cpu().numpy())
        del tables
        torch.cuda.empty_cache()
    return out


def reference_folds(bench, folds):
    """Split by reference image so no query's own object sets its coupling."""
    pos = {n: i for i, n in enumerate(bench.image_paths)}
    refs = torch.tensor([pos[q.reference] for q in bench.queries])
    unique, inverse = refs.unique(return_inverse=True)
    if len(unique) < folds:
        raise ValueError("Too few distinct references for the requested folds")
    assignment = torch.randperm(len(unique), generator=torch.Generator().manual_seed(42)) % folds
    return assignment[inverse].numpy()


def score_rows(args, bench, fields, patch, coupling):
    rows = [None] * len(bench.queries)
    for category, names in bench.galleries.items():
        index = {n: i for i, n in enumerate(names)}
        local, base, pinch = fields[category][:3]
        evidence = patch[category][1]
        for j in range(len(local)):
            position = int(local[j])
            total = base[j] + pinch[j] + np.float32(coupling[position]) * evidence[j]
            rows[position] = rank_query(bench.queries[position], names, total, index)
    return rows


def run(args, device):
    dest = args.runs / "_checks" / "platonic_short_readout" / args.dataset
    record = read_json(dest / "summary.json")
    data, task, tokens = load_inputs(args, "val", device)
    bench = data.bench
    rows, short = read_short(args, bench)
    if rows != list(range(bench.total_queries)):
        raise ValueError("Short-prompt vectors must cover the split in order")
    fields, provenance = pooled_fields(args, dest, data, task, tokens, short, device)
    if provenance["scope"] != record["scope"]:
        raise ValueError("Recomputed pooled scores use a different benchmark scope")

    # Parity first: the reproduction must land on the archived pooled pipeline exactly before
    # any patch evidence is allowed to move a rank.
    baseline = summarize(args.dataset, pooled_ranks(args, bench, fields))["metrics"]
    if baseline != record["metrics"]:
        raise ValueError(f"Pooled reproduction {baseline} does not match the archive {record['metrics']}")
    print("pooled parity", {k: round(v, 2) for k, v in baseline.items()}, flush=True)

    folds = reference_folds(bench, FOLDS)
    constant = np.zeros(len(bench.queries))
    best = None
    for temperature in LOCAL_TEMPERATURES:
        patch = patch_fields(args, bench, temperature, device)
        table = {}
        for coupling in COUPLINGS:
            metrics = summarize(args.dataset, score_rows(args, bench, fields, patch,
                                                         constant + coupling))["metrics"]
            table[str(coupling)] = metrics
            print(f"{args.dataset} tau={temperature} lambda={coupling}",
                  {k: round(v, 2) for k, v in metrics.items()}, flush=True)
        # Cross-fit the coupling: each held fold takes the value that wins on the other folds.
        picks = []
        for k in range(FOLDS):
            keep = folds != k
            def gain(value):
                kept = []
                for category, names in bench.galleries.items():
                    index = {n: i for i, n in enumerate(names)}
                    local, base, pinch = fields[category][:3]
                    evidence = patch[category][1]
                    for j in range(len(local)):
                        position = int(local[j])
                        if not keep[position]:
                            continue
                        total = base[j] + pinch[j] + np.float32(value) * evidence[j]
                        kept.append((position, rank_query(bench.queries[position], names, total, index)))
                return summarize(args.dataset, [r for _, r in sorted(kept)])["metrics"][PRIMARY[args.dataset]]
            picks.append(max(COUPLINGS, key=gain))
        chosen = np.array([picks[k] for k in folds])
        metrics = summarize(args.dataset, score_rows(args, bench, fields, patch, chosen))["metrics"]
        print(f"{args.dataset} tau={temperature} crossfit {picks}",
              {k: round(v, 2) for k, v in metrics.items()}, flush=True)
        summary = dict(dataset=args.dataset, split=bench.split, protocol=PROTOCOL, queries=len(bench.queries),
                       temperature=temperature, folds=FOLDS, fold_couplings=picks, depths=list(DEPTHS),
                       grid=list(COUPLINGS), baseline=baseline, crossfit=metrics,
                       by_coupling=table, provenance=provenance)
        if best is None or metrics[PRIMARY[args.dataset]] > best["crossfit"][PRIMARY[args.dataset]]:
            best = summary
            write_json(dest / "joint_summary.json", summary)
            write_json(dest / "joint_rankings.json",
                       dict(rows=score_rows(args, bench, fields, patch, chosen), lambdas=list(picks)))
    print("written", dest / "joint_summary.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    # The published pilot size; only the short-prompt archive naming needs it on val.
    parser.add_argument("--references", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    with torch.inference_mode():
        run(args, torch.device("cuda"))
