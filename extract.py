"""Extract frozen CLIP and DINOv3 features into ../CIR_data/assets.

Three stages. They differ a lot in disk and compute, so they are separate commands:

  --stage global   CLIP pooled image vector (768) + DINOv3 CLS (1024).      3.5 KB/image, GPU.
                   Used for recall, shortlists and the near-duplicate check.
  --stage raw      CLIP last-layer patch tokens (576x768) and DINOv3 patch tokens at depth 18
                   and at the last layer (441x1024 each).                     2.7 MB/image, GPU.
                   Kept so the part stage never has to touch a backbone again.
  --stage part     8 part tokens (8x768, CLIP patches pooled inside each part) and
                   8 part descriptors (8x1024, DINOv3 depth-18 space).      28 KB/image, CPU.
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
RESOLUTION = 336               # both backbones; the token counts above depend on it
MIN_PART = 4                   # smallest part in patches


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


def check_clip_layout(path):
    """Refuse an open_clip checkpoint instead of failing deep inside transformers."""
    config = Path(path) / "config.json"
    if not config.is_file():
        if (Path(path) / "open_clip_pytorch_model.bin").is_file():
            raise ValueError(
                f"{path} is an open_clip checkpoint. This pipeline reads per-token text hidden "
                "states, which open_clip does not expose, so it needs transformers-format weights. "
                "Download e.g. openai/clip-vit-large-patch14-336 into ../CIR_data/pretrained/.")
        raise FileNotFoundError(f"No config.json in {path}; is --clip-path a transformers CLIP?")
    with config.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("model_type", "clip") != "clip":
        raise ValueError(f"{config} is not a CLIP config (model_type={payload.get('model_type')!r}).")


def load_models(args, device, rank):
    from transformers import AutoImageProcessor, AutoModel, CLIPImageProcessor, CLIPModel

    check_clip_layout(args.clip_path)
    clip = CLIPModel.from_pretrained(args.clip_path).to(device).eval()
    clip_processor = CLIPImageProcessor.from_pretrained(args.clip_path)
    # Pin both towers to the same square resolution so the token counts above stay valid
    # even if the downloaded processor defaults to 224.
    clip_processor.size = {"height": RESOLUTION, "width": RESOLUTION}
    dino = AutoModel.from_pretrained(args.dino_path).to(device).eval()
    dino_processor = AutoImageProcessor.from_pretrained(args.dino_path)
    dino_processor.size = {"height": RESOLUTION, "width": RESOLUTION}
    if getattr(dino_processor, "crop_size", None) is not None:
        dino_processor.crop_size = {"height": RESOLUTION, "width": RESOLUTION}

    registers = int(getattr(dino.config, "num_register_tokens", 0))
    prefix = 1 + registers
    if dino.config.hidden_size != 1024:
        raise ValueError(f"Expected a DINOv3 ViT-L backbone (hidden 1024), got {dino.config.hidden_size}.")
    if clip.config.projection_dim != 768:
        raise ValueError(f"Expected CLIP projection_dim 768, got {clip.config.projection_dim}.")
    if rank == 0:
        print(f"Backbones | CLIP {clip.config.vision_config.hidden_size}d -> "
              f"{clip.config.projection_dim}d | DINOv3 {dino.config.hidden_size}d, "
              f"1 CLS + {registers} registers | {RESOLUTION}px", flush=True)
    return clip, clip_processor, dino, dino_processor, prefix


@torch.inference_mode()
def encode_block(paths, clip, clip_processor, dino, dino_processor, prefix, device, need_parts):
    """One block of images through both backbones. Patch tensors are None without need_parts.

    need_parts=False skips the CLIP patch projection and every hidden-state read, which is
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
    pooled = F.normalize(clip.visual_projection(hidden[:, 0, :]).float(), dim=-1).cpu()

    out = dino(pixel_values=dino_pixels, output_hidden_states=need_parts, return_dict=True)
    cls = F.normalize(out.last_hidden_state[:, 0, :].float(), dim=-1).cpu()
    if not need_parts:
        return pooled, cls, None, None, None

    cpatch = F.normalize(clip.visual_projection(hidden[:, 1:, :]).float(), dim=-1).cpu()
    last = out.last_hidden_state[:, prefix:, :]
    if last.shape[1] != DINO_TOKENS:
        raise ValueError(f"DINOv3 gave {last.shape[1]} patch tokens, expected {DINO_TOKENS}. "
                         "Check --dino-path resolution and the register count.")
    layers = out.hidden_states
    if len(layers) <= MID_DEPTH:
        raise ValueError(f"DINOv3 returned {len(layers)} hidden states, cannot read depth {MID_DEPTH}.")
    mid = layers[MID_DEPTH][:, prefix:, :]
    if mid.shape[1] != DINO_TOKENS:
        raise ValueError(f"DINOv3 depth {MID_DEPTH} gave {mid.shape[1]} patch tokens, "
                         f"expected {DINO_TOKENS}.")
    return (pooled, cls, cpatch,
            F.normalize(mid.float(), dim=-1).cpu(),
            F.normalize(last.float(), dim=-1).cpu())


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
    clip, clip_processor, dino, dino_processor, prefix = load_models(args, device, rank)

    def handle(start, end):
        for offset in range(start, end, args.batch_size):
            names = ids[offset:min(offset + args.batch_size, end)]
            pooled, cls, cpatch, mid, last = encode_block(
                [bench.image_paths[name] for name in names], clip, clip_processor, dino,
                dino_processor, prefix, device, need_parts=args.stage == "raw")
            rows = slice(offset, offset + len(names))
            tables["global"][rows] = pooled.numpy().astype(np.float16)
            tables["cls"][rows] = cls.numpy().astype(np.float16)
            if args.stage == "raw":
                tables["cpatch"][rows] = cpatch.numpy().astype(np.float16)
                tables["dpatch_mid"][rows] = mid.numpy().astype(np.float16)
                tables["dpatch_last"][rows] = last.numpy().astype(np.float16)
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
    if args.ids_from:
        raise ValueError("--ids-from is decided by the raw stage; pass it there instead.")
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
    dino_patches = assets.open_rows(raw_dir, "dpatch_mid", len(ids))
    tables = {name: assets.open_rows(directory, name, len(ids), mode="r+")
              for name in assets.shapes_for("part")}

    def handle(start, end):
        for offset in range(start, end, args.batch_size):
            stop = min(offset + args.batch_size, end)
            clip_rows = torch.from_numpy(np.ascontiguousarray(clip_patches[offset:stop])).float()
            dino_rows = torch.from_numpy(np.ascontiguousarray(dino_patches[offset:stop])).float()
            for i in range(stop - offset):
                token, desc = parts_of(F.normalize(dino_rows[i], dim=-1),
                                       F.normalize(clip_rows[i], dim=-1), ids[offset + i])
                tables["ptok"][offset + i] = token.numpy().astype(np.float16)
                tables["desc"][offset + i] = desc.numpy().astype(np.float16)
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
    parser.add_argument("--stage", required=True, choices=["global", "raw", "part"])
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--clip-path", type=Path, default=Path("../CIR_data/pretrained/clip-vit-large-patch14-336"))
    parser.add_argument("--dino-path", type=Path, default=Path("../CIR_data/pretrained/dinov3-vitl16-pretrain-lvd1689m"))
    parser.add_argument("--batch-size", type=int, default=32)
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
        if args.stage == "part":
            run_part_stage(args, rank, world)
        else:
            run_backbone_stage(args, rank, world, device)


if __name__ == "__main__":
    main()
