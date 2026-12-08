"""Extract frozen CLIP and DINOv3 features into ../CIR_data/assets.

Two stages, because the two consumers need very different amounts of data:

  --stage global   CLIP pooled image vector (768) + DINOv3 CLS (1024).
                   Tiny (3.5 KB/image). Used for recall, shortlists and the near-duplicate check.
  --stage part     8 part tokens (8x768, CLIP patches pooled inside each part)
                   + 8 part descriptors (8x1024, DINOv3 space). ~28 KB/image.
                   Only needed for images that enter a shortlist or a rerank pool.

Neither the raw CLIP patch tensor nor the raw DINOv3 patch tensor is written to disk. Both are
consumed once, inside this script, to build the two arrays above, and then dropped. That is
the 30x storage decision: 28 KB instead of ~0.9 MB per image.

Blocks are fixed size and claimed by `block_index % world_size`, so a resumed run with a
different GPU count still skips exactly the blocks that were finished.

Example (run from CIR_code/):

  python -m torch.distributed.run --standalone --nproc_per_node=8 -- extract.py \
    --dataset fashioniq --split val --stage global
  python -m torch.distributed.run --standalone --nproc_per_node=8 -- extract.py \
    --dataset fashioniq --split val --stage part
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

import assets
from data import load_split
from runtime import distributed, synchronize

CLIP_GRID = 24                 # 336 / 14
CLIP_TOKENS = CLIP_GRID ** 2   # 576
DINO_GRID = 21                 # 336 / 16
DINO_TOKENS = DINO_GRID ** 2   # 441
PARTS = 8
MID_DEPTH = 18                 # 0.75 * 24 layers, see README section 3
MIN_PART = 4                   # smallest part in patches


def config_of(args, split_ids):
    return {
        "dataset": args.dataset,
        "split": args.split,
        "stage": args.stage,
        "count": len(split_ids),
        "clip": args.clip_path.name,
        "dino": args.dino_path.name,
        "clip_tokens": CLIP_TOKENS,
        "dino_tokens": DINO_TOKENS,
        "parts": PARTS,
        "dino_mid_depth": MID_DEPTH,
        "seed": 42,
    }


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


def load_models(args, device, rank):
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPImageProcessor

    clip = CLIPModel.from_pretrained(args.clip_path).to(device).eval()
    clip_processor = CLIPImageProcessor.from_pretrained(args.clip_path)
    dino = AutoModel.from_pretrained(args.dino_path).to(device).eval()
    dino_processor = AutoImageProcessor.from_pretrained(args.dino_path)

    registers = int(getattr(dino.config, "num_register_tokens", 0))
    prefix = 1 + registers
    if dino.config.hidden_size != 1024:
        raise ValueError(f"Expected a DINOv3 ViT-L backbone (hidden 1024), got {dino.config.hidden_size}.")
    if clip.config.projection_dim != 768:
        raise ValueError(f"Expected CLIP projection_dim 768, got {clip.config.projection_dim}.")
    if rank == 0:
        print(f"DINOv3 prefix tokens = 1 CLS + {registers} registers", flush=True)
    return clip, clip_processor, dino, dino_processor, prefix


@torch.inference_mode()
def encode_block(paths, clip, clip_processor, dino, dino_processor, prefix, device, need_parts):
    """One block of images through both backbones. Returns CPU tensors in split dtype.

    need_parts=False skips the CLIP patch projection and the DINOv3 mid-depth read, which is
    most of the cost of the global stage.
    """
    images = [Image.open(p).convert("RGB") for p in paths]
    clip_pixels = clip_processor(images=images, return_tensors="pt")["pixel_values"].to(device)
    dino_pixels = dino_processor(images=images, return_tensors="pt")["pixel_values"].to(device)
    del images

    vision = clip.vision_model(pixel_values=clip_pixels, output_hidden_states=True)
    hidden = vision.last_hidden_state
    if hidden.shape[1] != CLIP_TOKENS + 1:
        raise ValueError(f"CLIP produced {hidden.shape[1]} tokens, expected {CLIP_TOKENS + 1}. "
                         "Check the resolution of --clip-path.")
    global_vector = clip.visual_projection(hidden[:, 0, :])
    patch = None
    if need_parts:
        patch = F.normalize(clip.visual_projection(hidden[:, 1:, :]).float(), dim=-1)

    out = dino(pixel_values=dino_pixels, output_hidden_states=need_parts, return_dict=True)
    mid = None
    if need_parts:
        layers = out.hidden_states
        if len(layers) <= MID_DEPTH:
            raise ValueError(f"DINOv3 returned {len(layers)} hidden states, cannot read depth {MID_DEPTH}.")
        mid = layers[MID_DEPTH][:, prefix:, :]
        if mid.shape[1] != DINO_TOKENS:
            raise ValueError(f"DINOv3 gave {mid.shape[1]} patch tokens, expected {DINO_TOKENS}. "
                             "Check --dino-path resolution and the register count.")
        mid = F.normalize(mid.float(), dim=-1)
    return (F.normalize(global_vector.float(), dim=-1).cpu(),
            F.normalize(out.last_hidden_state[:, 0, :].float(), dim=-1).cpu(),
            None if patch is None else patch.cpu(),
            None if mid is None else mid.cpu())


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
        candidates = [i for i, size in enumerate(sizes) if size >= 2 * MIN_PART]
        if not candidates:
            raise RuntimeError(f"{image_id}: only {len(groups)} parts with >= {2 * MIN_PART} "
                               f"patches; reduce --parts or check the image.")
        target = max(candidates, key=lambda i: sizes[i])
        group = groups.pop(target)
        side = bisect(feature[group])
        if side is None:
            raise RuntimeError(f"{image_id}: normalized cut degenerated on a group of {len(group)} patches.")
        groups.append(group[side])
        groups.append(group[~side])
    groups.sort(key=lambda g: int(g[0]))
    return groups


@torch.inference_mode()
def parts_of(patch_dino, patch_clip, image_id):
    """One CLIP-space token and one DINOv3-space descriptor per part.

    The partition is computed on the DINOv3 grid, then lifted to the CLIP grid by nearest
    neighbour so the pooled tokens stay in the CLIP space the text tower is aligned with.
    """
    tokens, descriptors = [], []
    for group in partition(patch_dino, image_id):
        mask_grid = torch.zeros(DINO_GRID * DINO_GRID, dtype=torch.float32)
        mask_grid[group] = 1.0
        resized = F.interpolate(mask_grid.reshape(1, 1, DINO_GRID, DINO_GRID),
                                size=(CLIP_GRID, CLIP_GRID), mode="nearest").reshape(-1) > 0.5
        if int(resized.sum()) < 1:
            raise RuntimeError(f"{image_id}: a part selected no CLIP patch after upsampling.")
        tokens.append(F.normalize(patch_clip[resized].mean(0), dim=-1))
        descriptors.append(F.normalize(patch_dino[group].mean(0), dim=-1))
    return torch.stack(tokens), torch.stack(descriptors)


def run(args, rank, world, device):
    bench = load_split(args.data_root, args.dataset, args.split, 0, rank == 0)
    ids = choose_ids(bench, args)
    if not ids:
        raise ValueError("No images selected for extraction.")
    directory = assets.split_dir(args.assets_root, args.dataset, args.stage, args.split)
    config = config_of(args, ids)
    blocks = (len(ids) + args.block - 1) // args.block

    if rank == 0:
        assets.write_config(directory, config, args.clean)
        known = assets.read_index(directory) if (directory / "index.json").is_file() else None
        if known is not None and known != ids:
            raise ValueError(f"{directory / 'index.json'} lists different images. Use --clean.")
        assets.write_index(directory, ids)
        for name in assets.shapes_for(args.stage):
            assets.allocate(directory, name, len(ids))
        print(f"Extract {args.stage} | {args.dataset}/{args.split} | {len(ids)} images "
              f"in {blocks} blocks | {world} GPU(s) | {directory}", flush=True)
    synchronize()

    if args.clean:
        folder = directory / "done"
        if rank == 0 and folder.is_dir():
            for path in folder.glob("*.json"):
                path.unlink()
        synchronize()
    finished = assets.completed_blocks(directory)

    tables = {name: assets.open_rows(directory, name, len(ids), mode="r+")
              for name in assets.shapes_for(args.stage)}
    clip, clip_processor, dino, dino_processor, prefix = load_models(args, device, rank)

    mine = [b for b in range(blocks) if b % world == rank and b not in finished]
    with tqdm(total=len(mine), desc=f"Extract {args.stage} (rank 0 share)", unit="block",
              disable=rank != 0) as bar:
        for block in mine:
            start = block * args.block
            end = min(start + args.block, len(ids))
            for offset in range(start, end, args.batch_size):
                names = ids[offset:min(offset + args.batch_size, end)]
                paths = [bench.image_paths[name] for name in names]
                pooled, cls, patch, mid = encode_block(paths, clip, clip_processor, dino,
                                                       dino_processor, prefix, device,
                                                       need_parts=args.stage == "part")
                rows = slice(offset, offset + len(names))
                if args.stage == "global":
                    tables["global"][rows] = pooled.numpy().astype(np.float16)
                    tables["cls"][rows] = cls.numpy().astype(np.float16)
                    continue
                ptok_out = np.zeros((len(names), PARTS, 768), dtype=np.float16)
                desc_out = np.zeros((len(names), PARTS, 1024), dtype=np.float16)
                for i, name in enumerate(names):
                    token, desc = parts_of(mid[i], patch[i], name)
                    ptok_out[i] = token.numpy().astype(np.float16)
                    desc_out[i] = desc.numpy().astype(np.float16)
                tables["ptok"][rows] = ptok_out
                tables["desc"][rows] = desc_out
            for table in tables.values():
                table.flush()
            assets.mark_block(directory, block, start, end)
            bar.update(1)
    for table in tables.values():
        table.flush()
    del tables
    synchronize()
    if rank == 0:
        print(f"Done: {directory}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--split", required=True, choices=["train", "val", "test1"])
    parser.add_argument("--stage", required=True, choices=["global", "part"])
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--clip-path", type=Path, default=Path("../CLIP/clip-vit-large-patch14-336"))
    parser.add_argument("--dino-path", type=Path, default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block", type=int, default=512, help="Images per resumable block.")
    parser.add_argument("--ids-from", type=Path,
                        help="JSON with an 'ids' list. Restrict this stage to those images.")
    parser.add_argument("--limit", type=int, default=0, help="First N images only (debug).")
    parser.add_argument("--clean", action="store_true", help="Discard this stage and re-extract.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.block < 1:
        raise ValueError("--batch-size and --block must be positive.")
    with distributed() as runtime:
        run(args, *runtime)


if __name__ == "__main__":
    main()
