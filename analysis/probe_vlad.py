"""Does a VLAD-aggregated DINOv3 descriptor work as an instance-level retrieval channel?

Every hand-designed statistic so far (dustbin mass, inlier ratio, part routing) compared the
candidate *to* the reference and failed on the hardest distractors, because "close to the
reference" is not "the reference with the requested edit". This probe asks whether a different
use of the same frozen patches survives: aggregate them into one descriptor instead of comparing
them.

That is the classical image-retrieval answer (VLAD; ASMK adds a non-linear selectivity term on
top) and the current state of the art for training-free place recognition (AnyLoc: DINOv2 patch
features + plain VLAD beats trained VPR models by up to 4x Recall@1). The mechanism is a
*representation*, not a distance: residuals around a shared vocabulary, intra-normalised,
power-law scaled, L2-normalised.

The open question for CIR is whether it survives the same trap. A target is "the reference,
edited", so it is *less* similar to the reference than a near-duplicate is. If this channel also
inverts on the hardest distractors, then the reference is not a usable retrieval anchor without
the instruction, and DINOv3 keeps only its partition and near-duplicate roles.

  python analysis/probe_vlad.py --dataset cirr --split val --space dino --mining similar
  python analysis/probe_vlad.py --dataset cirr --split val --space clip --mining similar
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
from common import auc  # noqa: E402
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
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--distractors", type=int, default=8)
    parser.add_argument("--mining", choices=["coarse", "random", "self"], default="coarse",
                        help="How the distractor pool is chosen. 'coarse' uses the CLIP composed "
                             "query, i.e. the candidates the coarse stage would actually return; "
                             "'random' is the unbiased control; 'self' ranks by the VLAD score "
                             "being evaluated and is a circular diagnostic (it must fail).")
    parser.add_argument("--clip-path", type=Path,
                        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--no-coarse", action="store_true",
                        help="Skip the CLIP channel and the fusion; report VLAD alone.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


class GlobalBank:
    """CLIP global vectors, the semantic channel of the fusion."""

    def __init__(self, root, dataset, split):
        directory = assets.split_dir(root, dataset, "global", split)
        self.ids = assets.read_index(directory)
        self.row = assets.row_of(self.ids)
        vectors = assets.open_rows(directory, "global", len(self.ids))[...].astype("float32")
        self.vectors = F.normalize(torch.from_numpy(np.array(vectors)), dim=-1)

    def __call__(self, names):
        return self.vectors[[self.row[name] for name in names]]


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

    def many(self, names):
        return [F.normalize(self[self.row[name]], dim=-1) for name in names]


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


def describe(bank, centers, alpha, cache):
    """VLAD descriptor per image, memoised by id."""
    out = {}
    for index, name in enumerate(bank.ids):
        if name in cache:
            out[name] = cache[name]
            continue
        out[name] = vlad(F.normalize(bank[index], dim=-1), centers, alpha)
        cache[name] = out[name]
    return out


def pick_queries(bench, count):
    queries = [query for query in bench.queries if query.target is not None]
    step = max(1, len(queries) // count)
    return queries[::step][:count]


def candidates(query, bench, descriptors, mining, distractors, coarse_scores):
    """Distractors for one query.

    The pool must be built by a signal other than the one being evaluated, otherwise the probe
    is circular: ranking "is the target above the eight images this channel likes most" is
    guaranteed to fail, and says nothing about the channel. 'coarse' therefore uses the CLIP
    composed query -- what the coarse stage would really return -- and 'self' is kept only to
    demonstrate that circularity.
    """
    names = bench.galleries[query.category]
    pool = [name for name in names if name != query.reference and name != query.target]
    if mining == "random":
        generator = torch.Generator().manual_seed(hash(query.key) % (2 ** 31))
        order = torch.randperm(len(pool), generator=generator)[:distractors].tolist()
    elif mining == "self":
        reference = descriptors[query.reference]
        matrix = torch.stack([descriptors[name] for name in pool])
        order = torch.topk(matrix @ reference, distractors).indices.tolist()
    else:
        if coarse_scores is None:
            raise ValueError("--mining coarse needs the CLIP channel; drop --no-coarse.")
        order = torch.topk(coarse_scores, distractors).indices.tolist()
    return [pool[i] for i in order]


def ranks(scores):
    """0 = best, dense ranks so the reciprocal-rank fusion is well defined."""
    order = torch.argsort(scores, descending=True)
    out = torch.empty_like(order)
    out[order] = torch.arange(len(scores))
    return out.float()


def reciprocal_rank_fusion(left, right, k=60.0):
    """Fuse two channels in rank space.

    Rank fusion is used instead of summing standardised scores because the two channels have
    incompatible units and, more importantly, because a weak channel that is merely correlated
    with the strong one drags a score sum down instead of adding anything.
    """
    return 1.0 / (k + ranks(left)) + 1.0 / (k + ranks(right))


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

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

    cache = {}
    descriptors = describe(bank, centers, args.alpha, cache)
    print(f"Described {len(descriptors)} images with {next(iter(descriptors.values())).numel()}-d "
          f"VLAD vectors", flush=True)

    queries = pick_queries(bench, args.queries)

    global_bank = pooled = None
    if not args.no_coarse:
        global_bank = GlobalBank(args.assets_root, args.dataset, args.split)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tower = ClipTower(args.clip_path, need_text=True, need_vision=False).to(device).eval()
        with torch.inference_mode():
            encoded = tower.encode_text([query.caption for query in queries], device)
        pooled = [tensor.cpu() for tensor in encoded[2]]
        print(f"Semantic channel ready | {len(pooled)} captions encoded", flush=True)

    vlad_rows, coarse_rows, fused_rows, labels = [], [], [], []
    for index, query in enumerate(queries):
        reference = descriptors[query.reference]
        names = bench.galleries[query.category]
        pool = [name for name in names if name != query.reference and name != query.target]

        pool_coarse = None
        if global_bank is not None:
            # The semantic channel is the zero-shot CLIP query the rest of the pipeline uses,
            # so the fusion is judged on the same footing as the trained model.
            query_vector = F.normalize(global_bank([query.reference])[0] + pooled[index], dim=-1)
            pool_coarse = global_bank(pool) @ query_vector

        picked = [query.target, *candidates(query, bench, descriptors, args.mining,
                                            args.distractors, pool_coarse)]
        vlad_scores = torch.stack([descriptors[name] @ reference for name in picked])
        vlad_rows.append(vlad_scores)
        labels.append([1] + [0] * (len(picked) - 1))
        if pool_coarse is not None:
            coarse_scores = global_bank(picked) @ query_vector
            coarse_rows.append(coarse_scores)
            fused_rows.append(reciprocal_rank_fusion(vlad_scores, coarse_scores))

    vlad_table = torch.stack(vlad_rows)
    label_table = np.array(labels, dtype=bool)
    report = {
        "dataset": args.dataset, "split": args.split, "space": args.space,
        "clusters": args.clusters, "alpha": args.alpha, "mining": args.mining,
        "queries": len(vlad_table), "distractors": args.distractors,
        "vlad": {"auc": auc(vlad_table.numpy().reshape(-1), label_table.reshape(-1)),
                 "top1": float((vlad_table.argmax(1) == 0).float().mean()),
                 "mean_target": float(vlad_table[:, 0].mean()),
                 "mean_distractor": float(vlad_table[:, 1:].mean())},
    }
    if coarse_rows:
        coarse_table = torch.stack(coarse_rows)
        fused_table = torch.stack(fused_rows)
        report["coarse"] = {
            "auc": auc(coarse_table.numpy().reshape(-1), label_table.reshape(-1)),
            "top1": float((coarse_table.argmax(1) == 0).float().mean())}
        report["rrf"] = {
            "auc": auc(fused_table.numpy().reshape(-1), label_table.reshape(-1)),
            "top1": float((fused_table.argmax(1) == 0).float().mean())}
    output = Path(args.output_root) / "probe_vlad" / args.dataset / args.space
    output.mkdir(parents=True, exist_ok=True)
    tag = "" if args.mining == "coarse" else f"_{args.mining}"
    with (output / f"report{tag}.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    print(f"Written: {output}", flush=True)


if __name__ == "__main__":
    main()
