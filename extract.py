"""Extract frozen CLIP and DINOv3 features into ../CIR_data/assets.

Three stages. They differ a lot in disk and compute, so they are separate commands:

  --stage global   CLIP pooled image vector (1024) + DINOv3 CLS (1024).      4 KB/image, GPU.
                   Used for recall, shortlists and the near-duplicate check.
  --stage raw      CLIP last-layer patch tokens (256x1024) and DINOv3 patch tokens at depth 18
                   and at the last layer (441x1024 each).                     2.3 MB/image, GPU.
                   Kept so the part stage never has to touch a backbone again.
  --stage value    CLIP patch tokens taken from the last attention layer's value projection
                   (256x1024). 0.5 MB/image, GPU. Only the CLIP tower runs, so it is about
                   twice as fast as `raw`, and it never touches the existing raw directory.
  --stage part     8 part tokens (8x1024, CLIP patches pooled inside each part) and
                   8 part descriptors (8x1024, DINOv3 depth-18 space).      32 KB/image, CPU.
                   Derived from `raw` with the same ids; run `--stage raw` first.

Because `part` is a pure derivation, changing the number of parts or the partition rule is a
CPU rerun, not a re-extraction.

Blocks are fixed size and claimed by `block_index % world_size`, so a resumed run with a
different GPU count still skips exactly the blocks that were finished.

Example (run from CIR_code/):

  python -m torch.distributed.run --standalone --nproc_per_node=8 -- extract.py \
    --dataset fashioniq --split val --stage global
  python -m torch.distributed.run --standalone --nproc_per_node=8 -- extract.py \
    --dataset fashioniq --split val --stage raw
  python -m torch.distributed.run --standalone --nproc_per_node=8 -- extract.py \
    --dataset fashioniq --split val --stage part
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import torch.nn.functional as F
from tqdm import tqdm

import assets
from backbone import ClipTower, DinoTower
from data import load_split
from runtime import distributed, synchronize
from spec import CLIP_DIM, CLIP_GRID, CLIP_TOKENS, DINO_GRID, DINO_TOKENS, MID_DEPTH
from spec import MIN_PART, PARTS


def config_of(args, count, raw_config=None):
    config = {
        "dataset": args.dataset,
        "split": args.split,
        "stage": args.stage,
        "count": count,
        "clip_tokens": CLIP_TOKENS,
        "dino_tokens": DINO_TOKENS,
        "dino_mid_depth": MID_DEPTH,
        "seed": 42,
    }
    if raw_config is not None:
        config["raw"] = raw_config
    if args.stage == "part":
        # Changing the number of parts must invalidate the derived stage.
        config["parts"] = PARTS
        config["min_part"] = MIN_PART
        config["partition"] = "recursive normalized cut"
        # Record which raw array fed each job. Two splits derived with different layers look
        # identical on disk otherwise, and the mismatch would only show up in the scores.
        # Listing the arrays makes a changed asset layout loud instead of silently
        # skipping a file that older runs never produced.
        config["arrays"] = sorted(assets.shapes_for("part"))
        config["partition_layer"] = "dpatch_mid"
        config["desc_layer"] = f"dpatch_{args.desc_layer}"
    elif args.stage == "value":
        config["clip"] = args.clip_path.name
        config["tensor"] = "last attention value projection"
    else:
        config["clip"] = args.clip_path.name
        config["dino"] = args.dino_path.name
    return config


def choose_ids(bench, args):
    """Deterministic order; --ids-from restricts the stage to what a consumer will read."""
    order = sorted(bench.image_paths)
    if args.ids_from:
        with open(args.ids_from, encoding="utf-8") as handle:
            wanted = json.load(handle)["ids"]
        missing = sorted(set(wanted) - set(order))
        if missing:
            raise ValueError(f"{len(missing)} ids in {args.ids_from} are not in this split, "
                             f"e.g. {missing[:3]}")
        keep = set(wanted)
        order = [name for name in order if name in keep]
    if args.limit:
        order = order[:args.limit]
    return order


def bisect(feature):
    """One normalized-cut split; returns a boolean side or None when degenerate."""
    affinity = torch.clamp(feature @ feature.T, min=0.0)
    affinity.fill_diagonal_(0.0)
    degree = affinity.sum(1)
    inverse = torch.zeros_like(degree)
    positive = degree > 0
    inverse[positive] = degree[positive].rsqrt()
    laplacian = torch.eye(len(feature), dtype=feature.dtype) - affinity * inverse[:, None] * inverse[None, :]
    vector = torch.linalg.eigh(laplacian).eigenvectors[:, 1]
    for side in (vector > 0, vector > vector.median()):
        count = int(side.sum())
        if 0 < count < len(side):
            return side
    half = len(feature) // 2
    order = torch.argsort(vector)
    side = torch.zeros(len(feature), dtype=torch.bool)
    side[order[:half]] = True
    return side if 0 < half < len(feature) else None


def partition(feature, image_id):
    """Recursive normalized cut down to PARTS groups; raises instead of returning fewer."""
    groups = [torch.arange(len(feature))]
    while len(groups) < PARTS:
        sizes = [len(g) for g in groups]
        splittable = [i for i, size in enumerate(sizes) if size >= 2 * MIN_PART]
        if not splittable:
            raise RuntimeError(f"{image_id}: only {len(groups)} parts with >= {2 * MIN_PART} "
                               f"patches; lower PARTS or check the image.")
        target = max(splittable, key=lambda i: sizes[i])
        group = groups.pop(target)
        side = bisect(feature[group])
        if side is None:
            raise RuntimeError(f"{image_id}: normalized cut degenerated on a group of {len(group)} patches.")
        groups.append(group[side])
        groups.append(group[~side])
    groups.sort(key=lambda g: int(g[0]))
    return groups


@torch.inference_mode()
def parts_of(patch_dino, patch_desc, patch_clip, image_id):
    """One CLIP-space token and one DINOv3-space descriptor per part.

    Two different DINOv3 depths do two different jobs:
      * the partition is cut on the mid-depth grid, where edit localisation is strongest;
      * the descriptor comes from the depth chosen by --desc-layer, by default the last layer,
        which is what DINOv3's own dense-correspondence evaluations (NAVI / SPair) use.
    The partition is then lifted onto the CLIP grid so the pooled tokens stay in the CLIP
    space the text tower is aligned with.
    """
    tokens, descriptors, centroids = [], [], []
    for group in partition(patch_dino, image_id):
        # Map every DINOv3 grid cell onto a CLIP grid cell by coordinate. Nearest-neighbour
        # resizing would silently drop cells (21 -> 16 is a downsampling) and can leave a thin
        # part with no CLIP patch at all; this mapping cannot come out empty and simply lets
        # neighbouring parts share a boundary cell.
        rows = torch.div(group, DINO_GRID, rounding_mode="floor")
        cols = group - rows * DINO_GRID
        clip_rows = torch.div(rows * CLIP_GRID, DINO_GRID, rounding_mode="floor")
        clip_cols = torch.div(cols * CLIP_GRID, DINO_GRID, rounding_mode="floor")
        index = torch.unique(clip_rows * CLIP_GRID + clip_cols)
        tokens.append(F.normalize(patch_clip[index].mean(0), dim=-1))
        descriptors.append(F.normalize(patch_desc[group].mean(0), dim=-1))
        rows = torch.div(group, DINO_GRID, rounding_mode="floor").float()
        cols = (group - rows.long() * DINO_GRID).float()
        centroids.append(torch.stack([rows.mean() / (DINO_GRID - 1),
                                     cols.mean() / (DINO_GRID - 1)]))
    return torch.stack(tokens), torch.stack(descriptors), torch.stack(centroids)


def prepare(directory, ids, config, args, rank):
    """Rank 0 publishes the index and pre-sizes the flat files; everyone waits after."""
    if rank == 0:
        assets.write_config(directory, config, args.clean)
        known = assets.read_index(directory) if (directory / "index.json").is_file() else None
        if known is not None and known != ids:
            raise ValueError(f"{directory / 'index.json'} lists different images. Use --clean.")
        assets.write_index(directory, ids)
        for name in assets.shapes_for(args.stage):
            assets.allocate(directory, name, len(ids))
    synchronize()
    if args.clean and rank == 0:
        folder = directory / "done"
        if folder.is_dir():
            for path in folder.glob("*.json"):
                path.unlink()
    synchronize()


def run_blocks(directory, ids, args, rank, world, handler):
    """Claim blocks by `block % world`, skip finished ones, mark each when it lands."""
    blocks = (len(ids) + args.block - 1) // args.block
    finished = assets.completed_blocks(directory)
    mine = [b for b in range(blocks) if b % world == rank and b not in finished]
    with tqdm(total=len(mine), desc=f"{args.stage} (rank 0 share)", unit="block",
              disable=rank != 0) as bar:
        for block in mine:
            start, end = block * args.block, min((block + 1) * args.block, len(ids))
            handler(start, end)
            assets.mark_block(directory, block, start, end)
            bar.update(1)


def run_backbone_stage(args, rank, world, device):
    bench = load_split(args.data_root, args.dataset, args.split, 0, rank == 0)
    ids = choose_ids(bench, args)
    if not ids:
        raise ValueError("No images selected for extraction.")
    directory = assets.split_dir(args.assets_root, args.dataset, args.stage, args.split)
    prepare(directory, ids, config_of(args, len(ids)), args, rank)
    if rank == 0:
        blocks = (len(ids) + args.block - 1) // args.block
        print(f"Extract {args.stage} | {args.dataset}/{args.split} | {len(ids)} images in "
              f"{blocks} blocks | {world} GPU(s) | {directory}", flush=True)

    tables = {name: assets.open_rows(directory, name, len(ids), mode="r+")
              for name in assets.shapes_for(args.stage)}
    clip = ClipTower(args.clip_path, need_text=False, need_vision=True).to(device).eval()
    if clip.dim != CLIP_DIM:
        raise ValueError(f"{args.clip_path} projects to {clip.dim}d but spec.CLIP_DIM is {CLIP_DIM}. "
                         "Change spec.CLIP_DIM (and spec.CLIP_RESOLUTION if needed) and re-extract "
                         "every stage with --clean.")
    # The value stage only needs the CLIP tower; skipping DINOv3 halves its cost.
    dino = None if args.stage == "value" else DinoTower(args.dino_path).to(device).eval()
    if rank == 0:
        if dino is None:
            print(f"Backbones | CLIP -> {clip.dim}d | values only, "
                  f"{CLIP_TOKENS} tokens", flush=True)
        else:
            print(f"Backbones | CLIP -> {clip.dim}d | DINOv3 {dino.dim}d, "
                  f"1 CLS + {dino.registers} registers | CLIP {CLIP_TOKENS} patches, "
                  f"DINOv3 {DINO_TOKENS} patches", flush=True)

    @torch.inference_mode()
    def handle(start, end):
        def host(tensor):
            """Asset tables are host memmaps; both towers answer on the GPU."""
            return tensor.cpu().numpy().astype(np.float16)

        for offset in range(start, end, args.batch_size):
            names = ids[offset:min(offset + args.batch_size, end)]
            images = [Image.open(bench.image_paths[name]).convert("RGB") for name in names]
            if args.stage == "value":
                cvalue = clip.encode_values(images, device)
            else:
                pooled, cpatch = clip.encode_images(images, device)
                cls, mid, last = dino.encode(images, device, need_parts=args.stage == "raw")
            del images
            rows = slice(offset, offset + len(names))
            # Each stage owns its own tables; writing one that this stage does not declare
            # is a KeyError, so the branch is explicit rather than "write what we have".
            if args.stage == "global":
                tables["global"][rows] = host(pooled)
                tables["cls"][rows] = host(cls)
            elif args.stage == "value":
                tables["cvalue"][rows] = host(cvalue)
            else:
                tables["cpatch"][rows] = host(cpatch)
                tables["dpatch_mid"][rows] = host(mid)
                tables["dpatch_last"][rows] = host(last)
        for table in tables.values():
            table.flush()

    run_blocks(directory, ids, args, rank, world, handle)
    for table in tables.values():
        table.flush()
    synchronize()
    if rank == 0:
        print(f"Done: {directory}", flush=True)


def run_part_stage(args, rank, world):
    """Pure CPU derivation from `raw`: no backbone is loaded here."""
    if args.ids_from or args.limit:
        raise ValueError("The part stage follows the raw stage's index; pass --ids-from / --limit "
                         "to --stage raw instead.")
    raw_dir = assets.split_dir(args.assets_root, args.dataset, "raw", args.split)
    ids = assets.read_index(raw_dir)
    with (raw_dir / "config.json").open(encoding="utf-8") as handle:
        raw_config = json.load(handle)
    directory = assets.split_dir(args.assets_root, args.dataset, "part", args.split)
    prepare(directory, ids, config_of(args, len(ids), raw_config), args, rank)
    if rank == 0:
        blocks = (len(ids) + args.block - 1) // args.block
        print(f"Derive part | {args.dataset}/{args.split} | {len(ids)} images in {blocks} blocks "
              f"| CPU | {directory}", flush=True)

    clip_patches = assets.open_rows(raw_dir, "cpatch", len(ids))
    partition_patches = assets.open_rows(raw_dir, "dpatch_mid", len(ids))
    if args.desc_layer == "mid":
        desc_patches = partition_patches
    else:
        desc_patches = assets.open_rows(raw_dir, f"dpatch_{args.desc_layer}", len(ids))
    tables = {name: assets.open_rows(directory, name, len(ids), mode="r+")
              for name in assets.shapes_for("part")}

    def handle(start, end):
        for offset in range(start, end, args.batch_size):
            stop = min(offset + args.batch_size, end)
            # np.array copies out of the read-only memmap, so torch does not warn about a
            # non-writable tensor (nothing here writes back, but the warning is pure noise).
            clip_rows = torch.from_numpy(np.array(clip_patches[offset:stop])).float()
            part_rows = torch.from_numpy(np.array(partition_patches[offset:stop])).float()
            if args.desc_layer == "mid":
                desc_rows = part_rows
            else:
                desc_rows = torch.from_numpy(np.array(desc_patches[offset:stop])).float()
            for i in range(stop - offset):
                token, desc, cent = parts_of(F.normalize(part_rows[i], dim=-1),
                                       F.normalize(desc_rows[i], dim=-1),
                                       F.normalize(clip_rows[i], dim=-1), ids[offset + i])
                tables["ptok"][offset + i] = token.numpy().astype(np.float16)
                tables["desc"][offset + i] = desc.numpy().astype(np.float16)
                tables["cent"][offset + i] = cent.numpy().astype(np.float16)
        for table in tables.values():
            table.flush()

    run_blocks(directory, ids, args, rank, world, handle)
    for table in tables.values():
        table.flush()
    synchronize()
    if rank == 0:
        print(f"Done: {directory}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--split", required=True, choices=["train", "val", "test1"])
    parser.add_argument("--stage", required=True, choices=["global", "raw", "value", "part"])
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--clip-path", type=Path, default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--dino-path", type=Path, default=Path("../CIR_data/pretrained/dinov3-vitl16-pretrain-lvd1689m"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block", type=int, default=512, help="Images per resumable block.")
    parser.add_argument("--ids-from", type=Path,
                        help="JSON with an 'ids' list (global and raw stages only).")
    parser.add_argument("--limit", type=int, default=0, help="First N images only (debug).")
    parser.add_argument("--clean", action="store_true", help="Discard this stage and redo it.")
    parser.add_argument("--desc-layer", choices=["mid", "last"], default="last",
                        help="Which DINOv3 depth feeds the part descriptors (part stage only). "
                             "last is what dense-correspondence evaluation uses; mid is the "
                             "array the partition itself is cut on.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.block < 1:
        raise ValueError("--batch-size and --block must be positive.")
    if args.stage != "part" and args.desc_layer != "last":
        raise ValueError("--desc-layer only affects --stage part; the raw stage always stores "
                         "both depths.")
    with distributed() as runtime:
        rank, world, device = runtime
        if args.stage == "part":
            run_part_stage(args, rank, world)
        else:
            run_backbone_stage(args, rank, world, device)


if __name__ == "__main__":
    main()
