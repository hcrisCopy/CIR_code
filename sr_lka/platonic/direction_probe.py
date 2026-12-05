"""Can the edit displacement itself be predicted better than the current task head does?

The CIRR same-reference metric asks a narrow question: among the images that share the
reference, which one is the image this instruction produces? Once the reference is fixed,
the whole decision is carried by one object, the displacement ``V(target) - V(reference)``.
A candidate is scored by how well it lines up with the predicted displacement, and the
only quantity that matters is whether the predicted direction is close to the true one.

The published readout never predicts that displacement directly. It predicts a composed
query vector and the displacement is read off afterwards as ``task - native``. This script
measures what a direct linear prediction of the displacement is worth, because that number
decides whether a trained direction readout is worth building at all.

Three arms are compared on held-out references, with every fitted object estimated on the
other folds only:

    current   delta = normalize(task - native)        (what the pipeline uses today)
    probe     delta = ridge([V(r), task])             (direct displacement regression)
    oracle    delta = V(target) - V(r)                (label diagnostic, not a result)

The oracle is reported to show the headroom of the direction alone, and the shuffled probe
is the control that keeps the same fitted map but breaks the query pairing.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from metrics import PROTOCOL, rank_query, summarize
from runtime import read_json, write_json
from sr_lka.platonic.intent_composer import intent
from sr_lka.platonic.kernel_target import load_frozen


# The displacement lives in 2048 dimensions while a training fold holds far fewer queries
# than that per parameter, so the regression target is reduced to its own leading
# directions and the ridge is fitted there. The rank is fixed in advance, not selected.
TARGET_RANK = 256
RIDGE = 1e-2
FOLDS = 5


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--folds", type=int, default=FOLDS)
    parser.add_argument("--rank", type=int, default=TARGET_RANK)
    parser.add_argument("--ridge", type=float, default=RIDGE)
    parser.add_argument("--batch-size", type=int, default=512)
    return parser.parse_args(argv)


def build(data, task, device):
    """Reference vectors, true displacements and the current displacement estimate."""
    bench = data.bench
    index = {n: i for i, n in enumerate(data.names)}
    images = data.gallery[0].to(device)
    if any(q.target is None for q in bench.queries):
        raise ValueError("The displacement is undefined without target images")
    target = torch.tensor([index[q.target] for q in bench.queries], device=device)
    reference = data.refs
    native = data.keys[0].to(device)
    task = task.to(device)
    true = images[target] - images[reference]
    current = F.normalize(task - native, dim=1)
    return dict(bench=bench, images=images, reference=reference, target=target,
                reference_vector=images[reference], native=native, task=task,
                true=true, current=current)


def folds_by_reference(reference, folds):
    unique, inverse = reference.unique(return_inverse=True)
    if len(unique) < folds:
        raise ValueError(f"{len(unique)} references cannot be split into {folds} folds")
    assignment = torch.randperm(len(unique), generator=torch.Generator().manual_seed(42)) % folds
    return assignment[inverse]


def predict(x, y, centre, fit, rank, ridge):
    """Ridge on [V(r), task] towards the leading directions of the true displacement."""
    x_fit, y_fit = x[fit] - centre, y[fit] - y[fit].mean(0, keepdim=True)
    _, s, vt = torch.linalg.svd(y_fit, full_matrices=False)
    basis = vt[:min(rank, vt.size(0))].T
    reduced = y_fit @ basis
    gram = x_fit.T @ x_fit
    gram += torch.eye(gram.size(0), device=gram.device) * (ridge * gram.diagonal().mean())
    weight = torch.linalg.solve(gram, x_fit.T @ reduced)
    del gram, reduced
    out = torch.zeros(len(x), basis.size(0), device=x.device)
    step = 4096
    for start in range(0, len(x), step):
        out[start:start + step] = (x[start:start + step] - centre) @ weight
    del weight
    explained = (s[:basis.size(1)].pow(2).sum() / s.pow(2).sum())
    return out @ basis.T, float(explained), float(s[:basis.size(1)].pow(2).sum() / y_fit.pow(2).sum())


def direction_quality(delta, true):
    """Mean cosine between a predicted displacement and the label, and its norm ratio."""
    cos = (F.normalize(delta.float(), dim=1) * F.normalize(true.float(), dim=1)).sum(1)
    return float(cos.mean()), float((delta.norm(dim=1) / true.norm(dim=1)).median())


def anchored(state, delta, scale):
    """The edited anchor: reference vector moved by a displacement of measured length."""
    moved = state["reference_vector"] + scale * F.normalize(delta, dim=1)
    return F.normalize(moved, dim=1)


def evaluate(args, state, anchors, device):
    """Official ranking of every query against its own gallery, one arm at a time."""
    bench, images = state["bench"], state["images"]
    records = {}
    for arm, anchor in anchors.items():
        rows = [None] * len(bench.queries)
        for category, gallery in bench.galleries.items():
            index = {n: i for i, n in enumerate(gallery)}
            columns = torch.tensor([state["names_index"][n] for n in gallery], device=device)
            table = images[columns]
            local = torch.tensor([i for i, q in enumerate(bench.queries) if q.category == category],
                                 device=device)
            for start in range(0, len(local), args.batch_size):
                chunk = local[start:start + args.batch_size]
                scores = anchor[chunk] @ table.T
                scores = scores.cpu().numpy()
                for j, position in enumerate(chunk.tolist()):
                    rows[position] = rank_query(bench.queries[position], gallery, scores[j], index)
            del table
        records[arm] = rows
    return {arm: summarize(args.dataset, rows)["metrics"] for arm, rows in records.items()}


def main(argv=None):
    args = parse(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_frozen(args, args.split, device)
    task = intent(args, data, device)
    state = build(data, task, device)
    state["names_index"] = {n: i for i, n in enumerate(data.names)}
    bench = state["bench"]
    print(f"{args.dataset} {args.split}: {len(bench.queries)} queries, "
          f"{len(data.names)} images", flush=True)

    fold = folds_by_reference(state["reference"], args.folds)
    predicted = torch.zeros_like(state["true"])
    explained = []
    # Both inputs are held once: the regression sees the reference vector and the composed
    # task vector side by side, and every fold reuses the same concatenation.
    x = torch.cat([state["reference_vector"], state["task"]], dim=1).float()
    del state["task"]
    y = state["true"].float()
    for k in range(args.folds):
        fit, test = (fold != k).nonzero().flatten(), (fold == k).nonzero().flatten()
        centre = x[fit].mean(0, keepdim=True)
        predicted[test], ratio, energy = predict(x, y, centre, fit, args.rank, args.ridge)
        explained.append(dict(fold=k, fit_rows=int(len(fit)), spread=ratio, energy=energy))
        print(f"fold {k}: {len(fit)} fit rows, target spread {ratio:.3f}, "
              f"energy {energy:.3f}", flush=True)
        del fit, test, centre
        torch.cuda.empty_cache()

    # The scale of the step is a measured ratio, not a tuned weight: the median label
    # displacement length relative to the reference vector, taken from the fit rows.
    scale = float((state["true"].norm(dim=1)).median())
    shuffled = torch.roll(predicted, shifts=1, dims=0)
    arms = {
        "current": anchored(state, state["current"], scale),
        "probe": anchored(state, predicted, scale),
        "probe_shuffled": anchored(state, shuffled, scale),
        "oracle": anchored(state, state["true"], scale),
    }
    quality = {arm: direction_quality(delta, state["true"]) for arm, delta in (
        ("current", state["current"]), ("probe", predicted), ("probe_shuffled", shuffled),
        ("oracle", state["true"]))}
    print("direction quality (cosine to label, norm ratio)", flush=True)
    for arm, (cos, ratio) in quality.items():
        print(f"  {arm:15s} cos {cos:.4f}  norm ratio {ratio:.3f}", flush=True)

    metrics = evaluate(args, state, arms, device)
    print(f"{args.dataset} metrics", flush=True)
    for arm, values in metrics.items():
        print(f"  {arm:15s} " + "  ".join(f"{k} {v:.2f}" for k, v in values.items()), flush=True)

    dest = args.runs / "_checks" / "platonic_direction_probe" / args.dataset
    write_json(dest / "summary.json", dict(
        protocol=PROTOCOL, dataset=args.dataset, split=args.split,
        queries=len(bench.queries), images=len(data.names), folds=args.folds,
        rank=args.rank, ridge=args.ridge, scale=scale,
        direction_quality={k: dict(cosine=v[0], norm_ratio=v[1]) for k, v in quality.items()},
        folds_detail=explained, metrics=metrics))
    print(f"written {dest}", flush=True)


if __name__ == "__main__":
    main()
