"""Probe the part-level change signal before any training happens.

Three questions, one cheap pass over the assets:

  1. discrimination - can "how much each part moved" separate the target from other gallery
     images of the same category? Reported as AUC per statistic.
  2. low rank       - do edits fall into a few recurring propagation patterns? PCA over the
     target-side change vectors, reported as cumulative explained variance.
  3. what it looks like - the mean assignment matrix and the per-part change profile for
     targets vs distractors, as PNGs.

Nothing here trains or loads a backbone: it reads `global` and `part` assets and prints/writes
to ../CIR_data/analysis/probe_edit/<dataset>/<split>/.

  python analysis/probe_edit.py --dataset cirr --split val --queries 200 --distractors 8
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
                        help="Random same-category images per query, besides the target.")
    parser.add_argument("--assignment", choices=["dustbin", "hard"], default="dustbin")
    parser.add_argument("--bin-cost", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


class Reader:
    def __init__(self, args):
        directory = assets.split_dir(args.assets_root, args.dataset, "part", args.split)
        self.ids = assets.read_index(directory)
        self.row = assets.row_of(self.ids)
        self.desc = assets.open_rows(directory, "desc", len(self.ids))

    def __call__(self, names):
        rows = [self.row[name] for name in names]
        tensor = torch.from_numpy(np.stack([self.desc[r] for r in rows]).astype("float32"))
        return F.normalize(tensor, dim=-1)


def auc(scores, labels):
    """Rank-based AUC; ties are rare on continuous scores so they are left alone."""
    positive = scores[labels]
    negative = scores[~labels]
    if len(positive) == 0 or len(negative) == 0:
        raise ValueError("AUC needs both classes.")
    merged = np.concatenate([positive, negative])
    ranks = np.argsort(np.argsort(merged)) + 1.0
    return float((ranks[:len(positive)].sum() - len(positive) * (len(positive) + 1) / 2.0)
                 / (len(positive) * len(negative)))


def explain(variance, total):
    cumulative = np.cumsum(variance) / max(total, 1e-9)
    return [round(float(x), 3) for x in cumulative]


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    bench = load_split(args.data_root, args.dataset, args.split, 0, True)
    reader = Reader(args)

    labels, keep, moved, spread, assign_sum = [], [], [], [], []
    target_change = []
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
        others = [pool[i] for i in rng.choice(len(pool), args.distractors, replace=False)]
        ref = reader([query.reference])
        candidates = reader([query.target, *others])
        cost = 1.0 - torch.einsum("kd,bmd->bkm", ref[0], candidates)
        pi = assignment(cost, args.assignment, bin_cost=args.bin_cost)
        delta, dust = change_stats(cost, pi, args.bin_cost)

        keep.append((1.0 - dust.mean(-1)).numpy())
        moved.append(delta.mean(-1).numpy())
        spread.append(dust.std(-1).numpy())
        assign_sum.append(pi.mean(0).numpy())
        target_change.append(delta[0].numpy())
        labels.append(np.array([1] + [0] * len(others)))
        picked += 1

    labels = np.concatenate(labels).astype(bool)
    statistics = {
        "keep": np.concatenate(keep),        # higher is better: parts survived
        "moved": -np.concatenate(moved),     # lower change is better for a distractor
        "spread": np.concatenate(spread),    # concentration of the dustbin mass
    }
    report = {name: round(auc(values, labels), 4) for name, values in statistics.items()}

    matrix = np.stack(target_change)
    centred = matrix - matrix.mean(0, keepdims=True)
    _, singular, _ = np.linalg.svd(centred, full_matrices=False)
    variance = singular ** 2
    rank = {"cumulative_explained": explain(variance, variance.sum()),
            "pairs": int(len(matrix))}

    output = Path(args.output_root) / "probe_edit" / args.dataset / args.split
    output.mkdir(parents=True, exist_ok=True)
    with (output / "report.json").open("w", encoding="utf-8") as handle:
        json.dump({"dataset": args.dataset, "split": args.split, "queries": picked,
                   "distractors": args.distractors, "assignment": args.assignment,
                   "bin_cost": args.bin_cost, "auc": report, "change_rank": rank},
                  handle, ensure_ascii=False, indent=2)
    print(json.dumps({"auc": report, **rank}, indent=2), flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mean_assign = np.mean(assign_sum, axis=0)
    figure, axis = plt.subplots(1, 2, figsize=(9, 3.4))
    axis[0].imshow(mean_assign, cmap="viridis")
    axis[0].set_title("mean assignment (target)")
    axis[0].set_xlabel("candidate part (last col = dustbin)")
    axis[0].set_ylabel("reference part")
    axis[1].plot(np.arange(1, len(matrix.mean(0)) + 1), matrix.mean(0), marker="o")
    axis[1].set_title("mean change per part (target)")
    axis[1].set_xlabel("part")
    axis[1].set_ylabel("delta")
    axis[1].grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(output / "probe.png", dpi=140)
    print(f"Written: {output}", flush=True)


if __name__ == "__main__":
    main()
