"""Patch-level edit verification, straight from `raw`.

The part-level probe failed in a way that looked like "DINO carries no local signal", but the
collapse from 441 patch tokens to 8 pooled vectors throws away most of the evidence and the
8 regions are cut by spectral clustering, not by semantics. This probe therefore works at
the native resolution: mutual nearest-neighbour matches between reference and candidate
patches, their residuals, and the spatial concentration of the outliers.

That is the classic geometric-verification statistic, and it only exists when there are
hundreds of samples -- with 8 parts there is nothing to be robust over.

Statistics per candidate:
  keep(tau)      fraction of reference patches whose residual is below tau (the "inlier" rate)
  concentration  share of the offending patches inside the single densest 3x3 cell block

  python analysis/probe_dense.py --dataset cirr --split val --space dino --mining similar
  python analysis/probe_dense.py --dataset cirr --split val --space clip --mining similar
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import assets  # noqa: E402
from common import auc  # noqa: E402
from data import load_split  # noqa: E402

GRID = 21                      # DINOv3 grid at 336 px
CLIP_GRID = 16                 # CLIP grid at 224 px
THRESHOLDS = (0.1, 0.2, 0.3)
BLOCK = 3                      # 3x3 cell blocks for the concentration statistic


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--split", default="val", choices=["train", "val", "test1"])
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=Path("../CIR_data/assets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis"))
    parser.add_argument("--space", choices=["dino", "clip"], default="dino")
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--distractors", type=int, default=8)
    parser.add_argument("--mining", choices=["random", "similar"], default="similar")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


class RawReader:
    """Patch tokens from the `raw` stage; nothing here is pooled or clustered."""

    def __init__(self, args):
        directory = assets.split_dir(args.assets_root, args.dataset, "raw", args.split)
        self.ids = assets.read_index(directory)
        self.row = assets.row_of(self.ids)
        name = "dpatch_last" if args.space == "dino" else "cpatch"
        path = directory / f"{name}.f16"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; run extract.py --stage raw first.")
        self.tokens = assets.open_rows(directory, name, len(self.ids))

    def __call__(self, name):
        return torch.from_numpy(self.tokens[self.row[name]].astype("float32"))


def mutual_residual(reference, candidate):
    """[P,D] x [P,D] -> residual per reference patch, only where the match is mutual."""
    similarity = reference @ candidate.T
    forward = similarity.argmax(1)
    backward = similarity.argmax(0)
    mutual = backward[forward] == torch.arange(len(forward))
    residual = 1.0 - similarity.max(1).values
    return residual, mutual


def concentration(offending, grid):
    """Share of offending patches inside the densest BLOCK x BLOCK cell block."""
    offending = offending.float()
    if offending.sum() == 0:
        return 0.0
    cells = offending.reshape(grid, grid)
    windows = cells.unfold(0, BLOCK, 1).unfold(1, BLOCK, 1).reshape(-1, BLOCK * BLOCK)
    return float(windows.sum(-1).max() / offending.sum())


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    grid = GRID if args.space == "dino" else CLIP_GRID
    bench = load_split(args.data_root, args.dataset, args.split, 0, True)
    reader = RawReader(args)

    ref_dir = assets.split_dir(args.assets_root, args.dataset, "global", args.split)
    global_ids = assets.read_index(ref_dir)
    global_row = assets.row_of(global_ids)
    global_matrix = torch.from_numpy(
        assets.open_rows(ref_dir, "global", len(global_ids))[...].astype("float32"))

    def vector(name):
        return torch.nn.functional.normalize(global_matrix[global_row[name]], dim=-1)

    records, labels = [], []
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
            candidates = torch.stack([vector(n) for n in pool])
            score = candidates @ vector(query.reference)
            order = torch.argsort(score, descending=True).cpu().numpy()
            others = [pool[i] for i in order[:args.distractors]]
        else:
            others = [pool[i] for i in rng.choice(len(pool), args.distractors, replace=False)]

        reference = reader(query.reference)
        rows = []
        for name in (query.target, *others):
            residual, mutual = mutual_residual(reference, reader(name))
            # The denominator is every reference patch, not only the mutual ones: a part
            # that found no partner at all is an outlier, not a missing measurement.
            kept = [mutual & (residual < tau) for tau in THRESHOLDS]
            entry = [float(mask.float().mean()) for mask in kept]
            entry.append(concentration(~kept[1], grid))
            entry.append(float(residual[mutual].mean()) if bool(mutual.any()) else 1.0)
            rows.append(entry)
        records.append(np.asarray(rows, dtype=np.float32))
        labels.append(np.array([1] + [0] * len(others)))
        picked += 1

    labels = np.concatenate(labels).astype(bool)
    table = np.concatenate(records)
    names = [f"keep_{tau}" for tau in THRESHOLDS] + ["concentration", "residual_mean"]
    report = {"dataset": args.dataset, "split": args.split, "space": args.space,
              "mining": args.mining, "queries": picked, "distractors": args.distractors,
              "auc": {name: round(auc(table[:, j], labels), 4)
                      for j, name in enumerate(names)},
              "mean_target": {name: round(float(table[labels, j].mean()), 4)
                              for j, name in enumerate(names)},
              "mean_distractor": {name: round(float(table[~labels, j].mean()), 4)
                                  for j, name in enumerate(names)}}
    output = Path(args.output_root) / "probe_dense" / args.dataset / args.split
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"report_{args.space}_{args.mining}.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, indent=2), flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(5.6, 3.2))
    axis.bar(names, [report["auc"][name] for name in names], color="tab:blue")
    axis.axhline(0.5, color="black", lw=1, ls="--")
    axis.set_ylim(0.3, 1.0)
    axis.set_ylabel("AUC (target vs distractors)")
    axis.set_title(f"{args.space} patches, {args.mining} mining")
    axis.tick_params(axis="x", labelrotation=20)
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(output / f"probe_{args.space}_{args.mining}.png", dpi=140)
    print(f"Written: {output}", flush=True)


if __name__ == "__main__":
    main()
