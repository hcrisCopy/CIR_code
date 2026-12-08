"""Probe the part-level change signal before any training happens.

Four questions, one cheap pass over the assets:

  1. discrimination - can "which parts kept a counterpart, and how far did they move"
     separate the target from other gallery images of the same category? AUC is reported
     for three normalisations, because the absolute dustbin mass carries a large per-pair
     offset (one pair of different garments has every part unmatched).
  2. hard distractors - the same AUC when distractors are the *most similar* gallery images
     (by CLIP whole-image cosine) instead of random ones. This is the decision that matters.
  3. localisation - per-part AUC, so a signal concentrated on two parts is visible.
  4. low rank - PCA over the target-side change vectors, with the loadings printed, because
     low rank can mean "recurring propagation patterns" or just "everything scales together".

Nothing here trains or loads a backbone: it reads `global` and `part` assets and writes to
../CIR_data/analysis/probe_edit/<dataset>/<split>/.

  python analysis/probe_edit.py --dataset cirr --split val --queries 200 --distractors 8
  python analysis/probe_edit.py --dataset fashioniq --split val --mining similar
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import assets  # noqa: E402
from data import load_split  # noqa: E402
from parts import assignment, change_stats  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--split", default="val", choices=["train", "val", "test1"])
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis"))
    parser.add_argument("--queries", type=int, default=200, help="How many queries to probe.")
    parser.add_argument("--distractors", type=int, default=8,
                        help="Same-category images per query, besides the target.")
    parser.add_argument("--mining", choices=["random", "similar"], default="random",
                        help="similar picks the closest gallery images by CLIP cosine.")
    parser.add_argument("--assignment", choices=["dustbin", "hard"], default="dustbin")
    parser.add_argument("--bin-cost", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


class Reader:
    """Part descriptors plus (optionally) the CLIP whole-image vectors, for mining."""

    def __init__(self, args, with_global=False):
        directory = assets.split_dir(args.assets_root, args.dataset, "part", args.split)
        self.ids = assets.read_index(directory)
        self.row = assets.row_of(self.ids)
        self.desc = assets.open_rows(directory, "desc", len(self.ids))
        self.global_matrix, self.global_row = None, None
        if with_global:
            global_dir = assets.split_dir(args.assets_root, args.dataset, "global", args.split)
            self.global_ids = assets.read_index(global_dir)
            self.global_row = assets.row_of(self.global_ids)
            self.global_matrix = torch.from_numpy(
                assets.open_rows(global_dir, "global", len(self.global_ids))[...].astype("float32"))

    def __call__(self, names):
        rows = [self.row[name] for name in names]
        tensor = torch.from_numpy(np.stack([self.desc[r] for r in rows]).astype("float32"))
        return F.normalize(tensor, dim=-1)

    def vectors(self, names):
        rows = [self.global_row[name] for name in names]
        return F.normalize(self.global_matrix[rows])

    def nearest(self, reference, candidates, count):
        score = self.vectors(candidates) @ self.vectors([reference])[0]
        order = torch.argsort(score, descending=True).cpu().numpy()
        return [candidates[i] for i in order[:count]]


def auc(scores, labels):
    """Rank-based AUC; ties are rare on continuous scores so they are left alone."""
    positive, negative = scores[labels], scores[~labels]
    if len(positive) == 0 or len(negative) == 0:
        raise ValueError("AUC needs both classes.")
    merged = np.concatenate([positive, negative])
    ranks = np.argsort(np.argsort(merged)) + 1.0
    return float((ranks[:len(positive)].sum() - len(positive) * (len(positive) + 1) / 2.0)
                 / (len(positive) * len(negative)))


def normalise(values, mode):
    """values [N,K] -> the same shape, with the per-pair offset removed."""
    if mode == "none":
        return values
    if mode == "relative":
        return values / values.mean(-1, keepdims=True).clip(1e-6)
    if mode == "zscore":
        centre = values.mean(-1, keepdims=True)
        scale = values.std(-1, keepdims=True).clip(1e-6)
        return (values - centre) / scale
    raise ValueError(f"Unknown normalisation {mode!r}")


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    bench = load_split(args.data_root, args.dataset, args.split, 0, True)
    reader = Reader(args, with_global=args.mining == "similar")

    labels, dust_rows, delta_rows, target_rows, assign_sum = [], [], [], [], []
    picked = 0
    for query in bench.queries:
        if picked >= args.queries:
            break
        if query.target is None:
            continue
        gallery = bench.galleries[query.category]
        pool = [n for n in gallery if n not in (query.reference, query.target)]
        if len(pool) < args.distractors:
            continue
        if args.mining == "similar":
            others = reader.nearest(query.reference, pool, args.distractors)
        else:
            others = [pool[i] for i in rng.choice(len(pool), args.distractors, replace=False)]
        ref = reader([query.reference])
        candidates = reader([query.target, *others])
        cost = 1.0 - torch.einsum("kd,bmd->bkm", ref[0], candidates)
        pi = assignment(cost, args.assignment, bin_cost=args.bin_cost)
        delta, dust = change_stats(cost, pi, args.bin_cost)

        dust_rows.append(dust.numpy())
        delta_rows.append(delta.numpy())
        target_rows.append(delta[0].numpy())   # PCA uses the target's change only
        assign_sum.append(pi.mean(0).numpy())
        labels.append(np.array([1] + [0] * len(others)))
        picked += 1

    labels = np.concatenate(labels).astype(bool)
    dust = np.concatenate(dust_rows)
    delta = np.concatenate(delta_rows)

    report = {"auc": {}, "auc_per_part": {}, "normalisations": {}}
    for mode in ("none", "relative", "zscore"):
        keep = 1.0 - normalise(dust, mode).mean(-1)
        moved = -normalise(delta, mode).mean(-1)
        report["normalisations"][mode] = {"keep": round(auc(keep, labels), 4),
                                          "moved": round(auc(moved, labels), 4)}
    # The headline numbers are the relative ones: that is what the method actually uses.
    headline = report["normalisations"]["relative"]
    report["auc"] = headline
    report["auc_per_part"] = {
        "dust": [round(auc(-dust[:, k], labels), 4) for k in range(dust.shape[1])],
        "delta": [round(auc(-delta[:, k], labels), 4) for k in range(delta.shape[1])],
    }

    matrix = np.stack(target_rows)
    centred = matrix - matrix.mean(0, keepdims=True)
    _, singular, vt = np.linalg.svd(centred, full_matrices=False)
    variance = singular ** 2
    report["change_rank"] = {
        "cumulative_explained": [round(float(x), 3) for x in np.cumsum(variance) / variance.sum()],
        "loadings": [[round(float(x), 3) for x in vt[k]] for k in range(min(3, len(vt)))],
        "pairs": int(len(matrix)),
    }
    report["mining"] = args.mining
    report["queries"] = picked

    output = Path(args.output_root) / "probe_edit" / args.dataset / args.split
    output.mkdir(parents=True, exist_ok=True)
    name = "report.json" if args.mining == "random" else f"report_{args.mining}.json"
    with (output / name).open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, indent=2), flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(1, 3, figsize=(13, 3.2))
    axis[0].imshow(np.mean(assign_sum, axis=0), cmap="viridis")
    axis[0].set_title(f"mean assignment ({args.mining})")
    axis[0].set_xlabel("candidate part (last col = dustbin)")
    axis[0].set_ylabel("reference part")
    axis[1].bar(np.arange(1, len(report["auc_per_part"]["delta"]) + 1),
                report["auc_per_part"]["delta"])
    axis[1].axhline(0.5, color="grey", lw=1)
    axis[1].set_title("per-part AUC (delta)")
    axis[1].set_xlabel("part")
    axis[1].grid(alpha=0.3)
    for k, loading in enumerate(report["change_rank"]["loadings"]):
        axis[2].plot(np.arange(1, len(loading) + 1), loading, marker="o", label=f"PC{k + 1}")
    axis[2].axhline(0, color="grey", lw=1)
    axis[2].set_title("change PCA loadings")
    axis[2].set_xlabel("part")
    axis[2].legend()
    axis[2].grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(output / ("probe.png" if args.mining == "random" else f"probe_{args.mining}.png"),
                   dpi=140)
    print(f"Written: {output}", flush=True)


if __name__ == "__main__":
    main()
