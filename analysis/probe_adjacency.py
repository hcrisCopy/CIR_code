"""Does part *arrangement* survive better than part *distance*?

The change-magnitude probe failed, and the reason matters: distance-like signals between
reference and candidate do not survive a change of distractor distribution. Cross-model
representational studies say only local neighbourhood order transfers, so this probe tests
the ordinal signal instead: is "which part sits next to which" preserved between the
reference and the target, more than between the reference and a hard distractor?

Scores are computed from part centroids (stored by the part stage), so nothing here needs a
backbone, text or training. Jaccard agreement over the k-nearest-neighbour graphs, both ways.

  python analysis/probe_adjacency.py --dataset cirr --split val --mining similar
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import Reader, auc  # noqa: E402
from data import load_split  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--split", default="val", choices=["train", "val", "test1"])
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=Path("../CIR_data/assets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis"))
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--distractors", type=int, default=8)
    parser.add_argument("--mining", choices=["random", "similar"], default="similar")
    parser.add_argument("--neighbours", type=int, default=2, help="Edges per part in the graph.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def graph(centroids, neighbours):
    """Binary k-NN graph [B,K,K], symmetrised: an edge if either side picked the other."""
    distance = torch.cdist(centroids, centroids)
    k = min(neighbours + 1, distance.shape[-1])
    index = distance.topk(k, dim=-1, largest=False).indices[..., 1:]
    adjacency = torch.zeros_like(distance)
    adjacency.scatter_(-1, index, 1.0)
    return ((adjacency + adjacency.transpose(-1, -2)) > 0).float()


def jaccard(left, right):
    """left [K,K], right [B,K,K] -> [B] agreement, ignoring self-loops."""
    mask = 1.0 - torch.eye(left.shape[-1], device=left.device)
    left = left[None] * mask
    right = right * mask
    intersection = (left * right).sum((-1, -2))
    union = ((left + right) > 0).float().sum((-1, -2))
    return intersection / union.clamp_min(1.0)


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    bench = load_split(args.data_root, args.dataset, args.split, 0, True)
    reader = Reader(args, need=("cent",), with_global=args.mining == "similar")

    scores, labels = [], []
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
        with torch.no_grad():
            reference_graph = graph(reader.cent([query.reference]), args.neighbours)[0]
            candidate_graph = graph(reader.cent([query.target, *others]), args.neighbours)
            scores.append(jaccard(reference_graph, candidate_graph).numpy())
        labels.append(np.array([1] + [0] * len(others)))
        picked += 1

    labels = np.concatenate(labels).astype(bool)
    values = np.concatenate(scores)
    report = {"dataset": args.dataset, "split": args.split, "mining": args.mining,
              "queries": picked, "distractors": args.distractors,
              "neighbours": args.neighbours,
              "auc": {"adjacency_jaccard": round(auc(values, labels), 4)},
              "mean_target": round(float(values[labels].mean()), 4),
              "mean_distractor": round(float(values[~labels].mean()), 4)}
    output = Path(args.output_root) / "probe_adjacency" / args.dataset / args.split
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"report_{args.mining}.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, indent=2), flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(4.2, 3.2))
    axis.hist([values[labels], values[~labels]], bins=20, label=["target", "distractor"])
    axis.set_xlabel("adjacency Jaccard with the reference")
    axis.set_ylabel("count")
    axis.set_title(f"{args.dataset}/{args.split}, {args.mining} mining")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / f"probe_{args.mining}.png", dpi=140)
    print(f"Written: {output}", flush=True)


if __name__ == "__main__":
    main()
