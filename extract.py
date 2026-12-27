"""Extract frozen CLIP global embeddings into ../CIR_data/assets/<dataset>/global/<split>/.

Only required once on the train split for spherical Voronoi visual-neighborhood batching
(if `global.f16` already exists from earlier preparation, no re-extraction is needed).
Supports single-GPU and single-node multi-GPU DDP, resumable block caching, and `--clean`.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

import assets
from backbone import ClipTower
from data import load_split
from runtime import distributed, synchronize
from spec import CLIP_DIM, CLIP_TOKENS


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr", "shoes", "circo"])
    parser.add_argument("--split", required=True, choices=["train", "val", "test1", "test", "gallery"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--block", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0, help="Limit images for debug (0 = all).")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument(
        "--clip-path",
        type=Path,
        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"),
    )
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.batch_size < 1 or args.block < 1:
        raise ValueError("--batch-size and --block must be positive.")

    with distributed() as runtime:
        rank, world, device = runtime
        bench = load_split(args.data_root, args.dataset, args.split, 0, show_progress=(rank == 0))
        ids = sorted(bench.image_paths)
        if args.limit > 0:
            ids = ids[: args.limit]
        if not ids:
            raise ValueError("No images selected for extraction.")

        directory = assets.split_dir(args.assets_root, args.dataset, args.split)
        config = {
            "dataset": args.dataset,
            "split": args.split,
            "count": len(ids),
            "clip": args.clip_path.name,
            "clip_dim": CLIP_DIM,
            "clip_tokens": CLIP_TOKENS,
            "seed": 42,
        }
        if rank == 0:
            assets.write_config(directory, config, args.clean)
            known = assets.read_index(directory) if (directory / "index.json").is_file() else None
            if known is not None and known != ids:
                raise ValueError(f"{directory / 'index.json'} lists different images; use --clean.")
            assets.write_index(directory, ids)
            assets.allocate_global(directory, len(ids))
        synchronize()

        table = assets.open_global(directory, len(ids), mode="r+")
        clip = ClipTower(args.clip_path, need_text=False, need_vision=True).to(device).eval()

        if rank == 0:
            print(
                f"抽取冻结 CLIP 全局特征 | {args.dataset}/{args.split} | "
                f"images={len(ids)} | gpus={world} | {directory}",
                flush=True,
            )

        def _load_rgb(name):
            with Image.open(bench.image_paths[name]) as img:
                return img.convert("RGB")

        pool = ThreadPoolExecutor(max_workers=args.num_workers) if args.num_workers > 1 else None
        blocks = (len(ids) + args.block - 1) // args.block
        finished = assets.completed_blocks(directory)
        mine = [b for b in range(blocks) if b % world == rank and b not in finished]

        try:
            with tqdm(total=len(mine), desc="Extract global", unit="block", disable=(rank != 0)) as bar:
                for block in mine:
                    start = block * args.block
                    end = min(start + args.block, len(ids))
                    for offset in range(start, end, args.batch_size):
                        names = ids[offset : min(offset + args.batch_size, end)]
                        imgs = list(pool.map(_load_rgb, names)) if pool else [_load_rgb(n) for n in names]
                        pooled = clip.encode_global_images(imgs, device)
                        table[offset : offset + len(names)] = pooled.cpu().numpy().astype(np.float16)
                    table.flush()
                    assets.mark_block(directory, block, start, end)
                    bar.update(1)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

        table.flush()
        synchronize()
        if rank == 0:
            print(f"完成特征抽取 -> {directory}", flush=True)


if __name__ == "__main__":
    main()
