"""Why is part-level MaxSim so weak? Because the wrong feature was pooled.

Observation. Pooling CLIP's `last_hidden_state` patches into eight part tokens and matching them
against word tokens gives R@1 0.052, while the whole-image composed query gives 0.170. The
obvious reading -- "CLIP patches carry no language" -- is wrong. TextRegion (arXiv 2505.23769)
builds a *region* token as

    y_r = sum_i (m_{r,i} * v_i)

where `v_i` is the **value** of the last attention layer, and calls the result "a region-aware
analogue of the global [CLS] token", explicitly compatible with the text embedding space. The
global [CLS] is itself an attention-weighted sum of those same values. So a part token has to be
a masked sum of `v`, not a mean of the post-MLP hidden states -- mixing the two is what threw the
part tokens out of the text space.

This probe holds everything else fixed (same eight DINOv3 parts, same word tokens, same gallery,
same scoring) and only changes which patch feature is pooled and how:

  hidden_mean   mean of last_hidden_state patches, then visual_projection   (current pipeline)
  value_mean    mean of last-layer attention values, then projection
  value_max     per-part max of those values (R-MAC's regional max pooling), then projection
  value_ln      mean of the values, then post_layernorm, then projection

Read it against two anchors: `coarse` (whole-image composed query, 0.170) and the 0.052 that the
current pipeline produces. If any value variant lands near or above 0.170, the part route was
never wrong -- only the pooled tensor was -- and the fix costs one re-extraction, no training.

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
    parser.add_argument("--images", type=int, default=0, help="0 encodes the whole gallery.")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


class ValueTower:
    """CLIP vision tower that also exposes the last attention layer's values."""

    def __init__(self, path, device):
        self.device = device
        self.clip = ClipTower(path, need_text=True, need_vision=True).to(device).eval()
        self.model = self.clip.model
        self.processor = self.clip.processor
        capture = {}

        def hook(module, inputs, output):
            capture["value"] = output

        try:
            target = self.model.vision_model.encoder.layers[-1].self_attn.v_proj
        except AttributeError as error:
            raise RuntimeError("Cannot find the last vision attention value projection; the "
                               "transformers layout changed.") from error
        target.register_forward_hook(hook)
        self.capture = capture

    @torch.inference_mode()
    def encode(self, images):
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"]
        out = self.model.vision_model(pixel_values=pixels.to(self.device),
                                      output_hidden_states=True, return_dict=True)
        hidden = out.last_hidden_state[:, 1:, :]                  # [B,N,1280] post-MLP
        value = self.capture["value"][:, 1:, :]                   # [B,N,1280] attention values
        if value.shape[1] != hidden.shape[1]:
            raise ValueError(f"value has {value.shape[1]} tokens, hidden has {hidden.shape[1]}.")
        normed = self.model.vision_model.post_layernorm(value)
        project = self.model.visual_projection
        return (F.normalize(project(hidden), dim=-1),
                F.normalize(project(value), dim=-1),
                F.normalize(project(normed), dim=-1))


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
    """Eight part tokens; 'mean' matches TextRegion's masked sum, 'max' matches R-MAC."""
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

    raw_dir = assets.split_dir(args.assets_root, args.dataset, "raw", args.split)
    ids = assets.read_index(raw_dir)
    row = assets.row_of(ids)
    dino = assets.open_rows(raw_dir, "dpatch_mid", len(ids))
    global_dir = assets.split_dir(args.assets_root, args.dataset, "global", args.split)
    if assets.read_index(global_dir) != ids:
        raise ValueError("global and raw assets disagree on the image index.")
    vectors = F.normalize(torch.from_numpy(
        np.array(assets.open_rows(global_dir, "global", len(ids))).astype("float32")), dim=-1)

    bench = load_split(args.data_root, args.dataset, args.split, 0, True)
    paths = [bench.image_paths[name] for name in ids]
    total = len(ids) if args.images <= 0 else min(args.images, len(ids))

    tower = ValueTower(args.clip_path, device)
    from PIL import Image

    collected = {name: [] for name in ("hidden_mean", "value_mean", "value_max", "value_ln")}
    for start in range(0, total, args.batch_size):
        batch = ids[start:start + args.batch_size]
        images = [Image.open(paths[start + i]).convert("RGB") for i in range(len(batch))]
        hidden, value, normed = tower.encode(images)
        for offset, name in enumerate(batch):
            dino_patches = F.normalize(torch.from_numpy(np.array(dino[row[name]])).float(), dim=-1)
            masks = masks_of(dino_patches, name)
            h, v, n = hidden[offset].cpu(), value[offset].cpu(), normed[offset].cpu()
            collected["hidden_mean"].append(pool(h, masks, "mean"))
            collected["value_mean"].append(pool(v, masks, "mean"))
            collected["value_max"].append(pool(v, masks, "max"))
            collected["value_ln"].append(pool(n, masks, "mean"))
        if (start // args.batch_size) % 10 == 0:
            print(f"encoded {min(start + args.batch_size, total)}/{total}", flush=True)

    gallery = {name: torch.stack(collected[name][:total]) for name in collected}
    index = {name: i for i, name in enumerate(ids[:total])}
    print(f"Gallery | {total} images | parts 8", flush=True)

    queries = [query for query in bench.queries if query.target is not None]
    if args.queries > 0:
        step = max(1, len(queries) // args.queries)
        queries = queries[::step][:args.queries]
    queries = [query for query in queries if query.target in index and query.reference in index]

    with torch.inference_mode():
        encoded = tower.clip.encode_text([query.caption for query in queries], device)
    words, word_masks, pooled = encoded[0].cpu(), encoded[1].cpu(), encoded[2].cpu()

    ranks = {name: [] for name in ("coarse", *gallery)}
    for position, query in enumerate(queries):
        reference = index[query.reference]
        target_at = index[query.target]
        allowed = torch.zeros(total, dtype=torch.bool)
        allowed[[index[name] for name in bench.galleries[query.category] if name in index]] = True
        allowed[reference] = False
        word = F.normalize(words[position][word_masks[position].bool()], dim=-1)

        scores = {"coarse": vectors[:total] @ F.normalize(vectors[reference] + pooled[position],
                                                         dim=-1)}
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
    if "coarse" in report:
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
