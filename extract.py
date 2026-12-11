"""Extract frozen CLIP and DINOv3 features into ../CIR_data/assets.

Three stages. They differ a lot in disk and compute, so they are separate commands:

  --stage global   CLIP pooled image vector (1024) + DINOv3 CLS (1024).      4 KB/image, GPU.
                   Used for recall, shortlists and the near-duplicate check.
  --stage raw      CLIP last-layer patch tokens (256x1024) and DINOv3 patch tokens at depth 18
                   and at the last layer (441x1024 each).                     2.3 MB/image, GPU.
                   Only needed as the input of derive.py --what modes (DINOv3 last layer).
  --stage value    CLIP patch tokens taken from the last attention layer's value projection
                   (256x1024). 0.5 MB/image, GPU. Only the CLIP tower runs, so it is about
                   twice as fast as `raw`, and it never touches the existing raw directory.

Blocks are fixed size and claimed by `block_index % world_size`, so a resumed run with a
different GPU count still skips exactly the blocks that were finished.

Example (run from CIR_code/):

  python -m torch.distributed.run --standalone --nproc_per_node=8 -- extract.py \
    --dataset fashioniq --split val --stage global
  python -m torch.distributed.run --standalone --nproc_per_node=8 -- extract.py \
    --dataset fashioniq --split val --stage raw
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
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
    if args.stage == "value":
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

    def _load_rgb(name):
        with Image.open(bench.image_paths[name]) as img:
            return img.convert("RGB")

    pool = ThreadPoolExecutor(max_workers=args.num_workers) if args.num_workers > 1 else None

    @torch.inference_mode()
    def handle(start, end):
        def host(tensor):
            """Asset tables are host memmaps; both towers answer on the GPU."""
            return tensor.cpu().numpy().astype(np.float16)

        for offset in range(start, end, args.batch_size):
            names = ids[offset:min(offset + args.batch_size, end)]
            images = list(pool.map(_load_rgb, names)) if pool is not None else [_load_rgb(n) for n in names]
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

    try:
        run_blocks(directory, ids, args, rank, world, handle)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    for table in tables.values():
        table.flush()
    synchronize()
    if rank == 0:
        print(f"Done: {directory}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr", "shoes", "circo"])
    parser.add_argument("--split", required=True, choices=["train", "val", "test1", "test", "gallery"])
    parser.add_argument("--stage", required=True, choices=["global", "raw", "value"])
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--clip-path", type=Path, default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--dino-path", type=Path, default=Path("../CIR_data/pretrained/dinov3-vitl16-pretrain-lvd1689m"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8, help="Threads for parallel PIL decoding.")
    parser.add_argument("--block", type=int, default=512, help="Images per resumable block.")
    parser.add_argument("--ids-from", type=Path,
                        help="JSON with an 'ids' list (global and raw stages only).")
    parser.add_argument("--limit", type=int, default=0, help="First N images only (debug).")
    parser.add_argument("--clean", action="store_true", help="Discard this stage and redo it.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.block < 1:
        raise ValueError("--batch-size and --block must be positive.")
    with distributed() as runtime:
        rank, world, device = runtime
        run_backbone_stage(args, rank, world, device)


if __name__ == "__main__":
    main()
