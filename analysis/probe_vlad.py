"""Is a VLAD-aggregated frozen descriptor a useful retrieval channel for composed retrieval?

Every hand-designed statistic tried so far compared the candidate *to* the reference (dustbin
mass, inlier ratio, 8x8 routing) and failed on the hardest distractors, because "close to the
reference" is not "the reference with the requested edit". This probe asks whether a different
use of the same frozen patches survives: aggregate them into one descriptor and retrieve with a
single inner product.

That is the classical answer in image retrieval (VLAD; ASMK adds a non-linear selectivity term)
and the current state of the art for training-free place recognition (AnyLoc: DINOv2 patch
features + plain VLAD beat trained VPR models by up to 4x Recall@1). The mechanism is a
*representation*, not a distance: residuals around a shared vocabulary, intra-normalised,
power-law scaled, L2-normalised.

Design note -- this evaluates on the full gallery, not on a handful of mined negatives. Mining
distractors with the channel under test and then asking whether that channel ranks the target
first is circular and guarantees failure; an earlier version of this file did exactly that and
reported a meaningless AUC of 0.25. Full-gallery recall has no such degeneracy and matches the
protocol the main experiments use.

Channels reported, all on the same gallery with the reference removed:
  vlad    DINOv3 (or CLIP) patch -> VLAD descriptor -> inner product
  coarse  zero-shot CLIP query unit(reference + text) -> inner product
  rrf     the two above fused in rank space, 1/(60+rank)

  python analysis/probe_vlad.py --dataset cirr --split val --space dino
  python analysis/probe_vlad.py --dataset cirr --split val --space clip
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import assets  # noqa: E402
from backbone import ClipTower  # noqa: E402
from data import load_split  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--split", default="val")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=Path("../CIR_data/assets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis"))
    parser.add_argument("--space", choices=["dino", "clip"], default="dino")
    parser.add_argument("--clusters", type=int, default=64, help="Vocabulary size K.")
    parser.add_argument("--train-images", type=int, default=1500,
                        help="Training-split images sampled to build the vocabulary.")
    parser.add_argument("--alpha", type=float, default=0.5, help="Power-law exponent.")
    parser.add_argument("--queries", type=int, default=0,
                        help="0 evaluates every query of the split.")
    parser.add_argument("--clip-path", type=Path,
                        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--no-coarse", action="store_true",
                        help="Skip the CLIP channel and the fusion; report VLAD alone.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


class TokenBank:
    """Frozen patch tokens for a split, loaded lazily one image at a time."""

    def __init__(self, root, dataset, split, space):
        directory = assets.split_dir(root, dataset, "raw", split)
        name = "dpatch_last" if space == "dino" else "cpatch"
        path = directory / f"{name}.f16"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; run extract.py --stage raw first.")
        self.ids = assets.read_index(directory)
        self.row = assets.row_of(self.ids)
        self.tokens = assets.open_rows(directory, name, len(self.ids))
        self.count = len(self.ids)

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        return torch.from_numpy(np.array(self.tokens[index])).float()


class GlobalBank:
    """CLIP global vectors, the semantic channel."""

    def __init__(self, root, dataset, split):
        directory = assets.split_dir(root, dataset, "global", split)
        self.ids = assets.read_index(directory)
        self.row = assets.row_of(self.ids)
        vectors = assets.open_rows(directory, "global", len(self.ids))[...].astype("float32")
        self.vectors = F.normalize(torch.from_numpy(np.array(vectors)), dim=-1)


def spherical_kmeans(data, clusters, iterations, seed):
    """Cosine k-means: every assignment is an inner product, every update a re-normalisation."""
    generator = torch.Generator().manual_seed(seed)
    centers = data[torch.randperm(len(data), generator=generator)[:clusters]].clone()
    for _ in range(iterations):
        assign = (data @ centers.T).argmax(-1)
        totals = torch.zeros_like(centers)
        totals.index_add_(0, assign, data)
        counts = torch.zeros(clusters)
        counts.index_add_(0, assign, torch.ones(len(data)))
        # An empty cluster keeps its previous centre instead of collapsing to zero.
        nonempty = counts > 0
        centers[nonempty] = F.normalize(totals[nonempty], dim=-1)
    return F.normalize(centers, dim=-1)


def build_vocabulary(bank, clusters, images, seed):
    """Sample patches across the training split and cluster them."""
    step = max(1, len(bank) // images)
    sample = []
    for index in range(0, len(bank), step):
        sample.append(F.normalize(bank[index], dim=-1))
        if len(sample) >= images:
            break
    data = torch.cat(sample)
    return spherical_kmeans(data, clusters, 20, seed), len(data)


def vlad(tokens, centers, alpha):
    """Residual aggregation with intra-normalisation and a power-law non-linearity."""
    assign = (tokens @ centers.T).argmax(-1)
    totals = torch.zeros_like(centers)
    totals.index_add_(0, assign, tokens)
    counts = torch.zeros(len(centers))
    counts.index_add_(0, assign, torch.ones(len(tokens)))
    residual = totals - counts[:, None] * centers
    residual = F.normalize(residual, dim=-1)          # intra-normalisation
    flat = residual.reshape(-1)
    flat = flat.sign() * flat.abs().pow(alpha)        # power-law, as in ASMK / AnyLoc
    return F.normalize(flat, dim=-1)


def ranks(scores):
    """0 = best, dense ranks so the reciprocal-rank fusion is well defined."""
    order = torch.argsort(scores, descending=True)
    out = torch.empty_like(order)
    out[order] = torch.arange(len(scores))
    return out.float()


def reciprocal_rank_fusion(left, right, k=60.0):
    """Fuse two channels in rank space.

    Rank fusion is used instead of summing standardised scores because the channels have
    incompatible units and, more importantly, because a weak channel that is merely correlated
    with the strong one drags a score sum down instead of adding anything.
    """
    return 1.0 / (k + ranks(left)) + 1.0 / (k + ranks(right))


def recall(rank_of_target, k):
    return float((rank_of_target < k).float().mean())


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_bank = TokenBank(args.assets_root, args.dataset, "train", args.space)
    centers, sampled = build_vocabulary(train_bank, args.clusters, args.train_images, args.seed)
    print(f"Vocabulary | {args.dataset}/{args.space} | K={args.clusters} | "
          f"{sampled} patches from {min(args.train_images, len(train_bank))} training images",
          flush=True)

    bench = load_split(args.data_root, args.dataset, args.split, 0, True)
    bank = TokenBank(args.assets_root, args.dataset, args.split, args.space)
    if set(bank.ids) != set(bench.image_paths):
        raise ValueError(f"{args.split} assets cover {len(bank.ids)} images but the split has "
                         f"{len(bench.image_paths)}; re-run extract.py for this split.")

    # One matrix for the whole gallery, built once: re-stacking per query would dominate the run.
    index = {name: i for i, name in enumerate(bank.ids)}
    descriptors = []
    for position in range(len(bank)):
        descriptors.append(vlad(F.normalize(bank[position], dim=-1), centers, args.alpha))
    gallery_vlad = torch.stack(descriptors)
    print(f"Described {len(bank)} images with {gallery_vlad.shape[1]}-d VLAD vectors", flush=True)

    gallery_global = None
    if not args.no_coarse:
        global_bank = GlobalBank(args.assets_root, args.dataset, args.split)
        if global_bank.ids != bank.ids:
            raise ValueError("global and raw assets disagree on the image index.")
        gallery_global = global_bank.vectors
        tower = ClipTower(args.clip_path, need_text=True, need_vision=False).to(device).eval()

    queries = [query for query in bench.queries if query.target is not None]
    if args.queries > 0:
        step = max(1, len(queries) // args.queries)
        queries = queries[::step][:args.queries]
    print(f"Queries | {len(queries)} | gallery | {len(bank)} images", flush=True)

    pooled = None
    if gallery_global is not None:
        with torch.inference_mode():
            encoded = tower.encode_text([query.caption for query in queries], device)
        pooled = [tensor.cpu() for tensor in encoded[2]]

    collected = {"vlad": [], "coarse": [], "rrf": []}
    for position, query in enumerate(queries):
        allowed = torch.zeros(len(bank), dtype=torch.bool)
        allowed[[index[name] for name in bench.galleries[query.category]]] = True
        allowed[index[query.reference]] = False
        target_at = index[query.target]

        # Similarity to the reference, not to the target: this channel carries no instruction.
        channels = {"vlad": gallery_vlad @ gallery_vlad[index[query.reference]]}

        if gallery_global is not None:
            composed = F.normalize(gallery_global[index[query.reference]] + pooled[position],
                                   dim=-1)
            coarse_scores = gallery_global @ composed
            channels["coarse"] = coarse_scores
            channels["rrf"] = reciprocal_rank_fusion(channels["vlad"], coarse_scores)

        for name, scores in channels.items():
            masked = scores.masked_fill(~allowed, float("-inf"))
            collected[name].append(int((masked > masked[target_at]).sum()))

    report = {"dataset": args.dataset, "split": args.split, "space": args.space,
              "clusters": args.clusters, "alpha": args.alpha, "queries": len(queries),
              "gallery": len(bank)}
    for name, ranks_of_target in collected.items():
        if not ranks_of_target:
            continue
        tensor = torch.tensor(ranks_of_target, dtype=torch.float)
        report[name] = {"r@1": recall(tensor, 1), "r@5": recall(tensor, 5),
                        "r@10": recall(tensor, 10), "median_rank": float(tensor.median())}
    if "coarse" in report and "rrf" in report:
        report["lift"] = {key: report["rrf"][key] - report["coarse"][key]
                          for key in ("r@1", "r@5", "r@10")}

    output = Path(args.output_root) / "probe_vlad" / args.dataset / args.space
    output.mkdir(parents=True, exist_ok=True)
    with (output / "report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    print(f"Written: {output}", flush=True)


if __name__ == "__main__":
    main()
