"""Which patch tensor should a part token be built from?

Observation. Pooling CLIP's `last_hidden_state` patches into eight part tokens and matching them
against word tokens gives R@1 0.052, while the whole-image composed query gives 0.170. The
tempting reading -- "CLIP patches carry no language" -- is wrong. TextRegion (arXiv 2505.23769)
builds a *region* token as

    y_r = sum_i (m_{r,i} * v_i)

where `v_i` is the **value** of the last attention layer, and calls the result "a region-aware
analogue of the global [CLS] token", explicitly compatible with the text embedding space. The
global [CLS] is itself an attention-weighted sum of those same values. Pooling the post-MLP
`last_hidden_state` instead mixes in a transform the CLS never sees, which is what pushed the
part tokens out of the text space.

This probe reads both tensors from disk -- `raw/cpatch` (post-MLP) and `value/cvalue` (attention
values) -- holds the partition, the word tokens, the gallery and the scoring fixed, and only
changes what is pooled:

  hidden_mean   mean of post-MLP patches         (the existing part pipeline)
  value_mean    mean of attention values         (TextRegion's masked sum, up to normalisation)
  value_max     per-part max of attention values (R-MAC's regional max pooling)

Anchors to read against: `coarse` (whole-image composed query, 0.170) and 0.052 for the current
pipeline. If either value variant lands near or above 0.170, the part route was never wrong --
only the pooled tensor was -- and the fix is one re-extraction, no training.

Needs `--stage value` to have been extracted for this split:

  python -m torch.distributed.run --standalone --nproc_per_node=1 -- extract.py \
    --dataset cirr --split val --stage value
  python analysis/probe_value.py --dataset cirr --split val --queries 500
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
from extract import partition  # noqa: E402
from spec import CLIP_GRID, DINO_GRID  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--split", default="val")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=Path("../CIR_data/assets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis"))
    parser.add_argument("--clip-path", type=Path,
                        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--queries", type=int, default=500)
    parser.add_argument("--images", type=int, default=0, help="0 uses the whole gallery.")
    return parser.parse_args()


class Banks:
    """Patch tensors, global vectors and the reference partition for one split."""

    def __init__(self, root, dataset, split):
        raw_dir = assets.split_dir(root, dataset, "raw", split)
        self.ids = assets.read_index(raw_dir)
        self.row = assets.row_of(self.ids)
        self.post_mlp = assets.open_rows(raw_dir, "cpatch", len(self.ids))
        self.dino = assets.open_rows(raw_dir, "dpatch_mid", len(self.ids))

        value_dir = assets.split_dir(root, dataset, "value", split)
        if not (value_dir / "index.json").is_file():
            raise FileNotFoundError(f"{value_dir} is missing; run extract.py --stage value first.")
        if assets.read_index(value_dir) != self.ids:
            raise ValueError("value and raw assets disagree on the image index.")
        self.value = assets.open_rows(value_dir, "cvalue", len(self.ids))

        global_dir = assets.split_dir(root, dataset, "global", split)
        if assets.read_index(global_dir) != self.ids:
            raise ValueError("global and raw assets disagree on the image index.")
        self.global_vectors = F.normalize(torch.from_numpy(
            np.array(assets.open_rows(global_dir, "global", len(self.ids))).astype("float32")),
            dim=-1)


def masks_of(dino_patches, image_id):
    """Eight boolean masks on the CLIP grid, lifted from the DINOv3 partition by coordinate."""
    masks = []
    for group in partition(dino_patches, image_id):
        rows = torch.div(group, DINO_GRID, rounding_mode="floor")
        cols = group - rows * DINO_GRID
        clip_rows = torch.div(rows * CLIP_GRID, DINO_GRID, rounding_mode="floor")
        clip_cols = torch.div(cols * CLIP_GRID, DINO_GRID, rounding_mode="floor")
        index = torch.unique(clip_rows * CLIP_GRID + clip_cols)
        mask = torch.zeros(CLIP_GRID * CLIP_GRID, dtype=torch.bool)
        mask[index] = True
        masks.append(mask)
    return masks


def pool(features, masks, mode):
    """Part tokens; 'mean' matches TextRegion's masked sum, 'max' matches R-MAC."""
    tokens = []
    for mask in masks:
        selected = features[mask]
        tokens.append(selected.max(0).values if mode == "max" else selected.mean(0))
    return F.normalize(torch.stack(tokens), dim=-1)


def recall(ranks_of_target, k):
    return float((ranks_of_target < k).float().mean())


def main():
    args = parse_args()
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    banks = Banks(args.assets_root, args.dataset, args.split)
    bench = load_split(args.data_root, args.dataset, args.split, 0, True)
    if set(banks.ids) != set(bench.image_paths):
        raise ValueError(f"{args.split} assets cover {len(banks.ids)} images but the split has "
                         f"{len(bench.image_paths)}; re-run extract.py for this split.")
    total = len(banks.ids) if args.images <= 0 else min(args.images, len(banks.ids))

    built = {name: [] for name in ("hidden_mean", "value_mean", "value_max")}
    for position in range(total):
        name = banks.ids[position]
        dino_patches = F.normalize(torch.from_numpy(np.array(banks.dino[position])).float(),
                                   dim=-1)
        masks = masks_of(dino_patches, name)
        # Both tensors are stored L2-normalised by extract.py, so no renormalisation is needed.
        post = torch.from_numpy(np.array(banks.post_mlp[position])).float()
        value = torch.from_numpy(np.array(banks.value[position])).float()
        built["hidden_mean"].append(pool(post, masks, "mean"))
        built["value_mean"].append(pool(value, masks, "mean"))
        built["value_max"].append(pool(value, masks, "max"))
        if position % 500 == 0:
            print(f"pooled {position}/{total}", flush=True)

    gallery = {name: torch.stack(rows) for name, rows in built.items()}
    index = {name: i for i, name in enumerate(banks.ids[:total])}
    print(f"Gallery | {total} images | parts 8 | three pooled tensors", flush=True)

    queries = [query for query in bench.queries if query.target is not None]
    if args.queries > 0:
        step = max(1, len(queries) // args.queries)
        queries = queries[::step][:args.queries]
    queries = [query for query in queries if query.target in index and query.reference in index]

    tower = ClipTower(args.clip_path, need_text=True, need_vision=False).to(device).eval()
    with torch.inference_mode():
        encoded = tower.encode_text([query.caption for query in queries], device)
    words, word_masks, pooled = encoded[0].cpu(), encoded[1].cpu(), encoded[2].cpu()

    ranks = {name: [] for name in ("coarse", *gallery)}
    for position, query in enumerate(queries):
        reference = index[query.reference]
        target_at = index[query.target]
        allowed = torch.zeros(total, dtype=torch.bool)
        allowed[[index[name] for name in bench.galleries[query.category] if name in index]] = True
        allowed[reference] = False
        word = F.normalize(words[position][word_masks[position].bool()], dim=-1)
        if len(word) == 0:
            raise ValueError(f"{query.key} has an empty caption.")

        scores = {"coarse": banks.global_vectors[:total] @ F.normalize(
            banks.global_vectors[reference] + pooled[position], dim=-1)}
        for name, matrix in gallery.items():
            # Word-to-part max, summed over words (SCAN / ColBERT late interaction).
            similarity = word @ matrix.reshape(-1, matrix.shape[-1]).T
            similarity = similarity.reshape(len(word), total, matrix.shape[1])
            scores[name] = similarity.max(-1).values.sum(0)

        for name, values in scores.items():
            masked = values.masked_fill(~allowed, float("-inf"))
            ranks[name].append(int((masked > masked[target_at]).sum()))

    report = {"dataset": args.dataset, "split": args.split, "queries": len(queries),
              "gallery": total}
    for name, found in ranks.items():
        tensor = torch.tensor(found, dtype=torch.float)
        report[name] = {"r@1": recall(tensor, 1), "r@5": recall(tensor, 5),
                        "r@10": recall(tensor, 10), "median_rank": float(tensor.median())}
    report["lift_over_coarse"] = {key: {name: report[name][key] - report["coarse"][key]
                                        for name in gallery}
                                  for key in ("r@1", "r@5", "r@10")}

    output = Path(args.output_root) / "probe_value" / args.dataset
    output.mkdir(parents=True, exist_ok=True)
    with (output / "report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    print(f"Written: {output}", flush=True)


if __name__ == "__main__":
    main()
