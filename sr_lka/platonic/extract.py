"""Cache the frozen DINOv3-L CLS token and four region means on the original splits."""

import argparse
from functools import partial
from importlib.metadata import version
from pathlib import Path

from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from data import load_split
from gallery_cache import shard_file, shards
from runtime import (digest_file, distributed, inputs_signature, model_signature, read_json,
                     save_tensor, stage_directory, synchronize, write_json)
from sr_lka.features import image_names


class GalleryImages(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return image.convert("RGB")


def preprocess(images, processor):
    return processor(images=images, return_tensors="pt").pixel_values


@torch.inference_mode()
def describe_images(model, pixels, device):
    # The official DINOv3 ViT output starts with CLS, then registers, then raster-order patches.
    # https://huggingface.co/docs/transformers/model_doc/dinov3#notes
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = model(pixel_values=pixels.to(device, non_blocking=True)).last_hidden_state
    patch = model.config.patch_size
    rows, cols = pixels.shape[-2] // patch, pixels.shape[-1] // patch
    first_patch = 1 + model.config.num_register_tokens
    if hidden.shape != (len(pixels), first_patch + rows * cols, 1024) or min(rows, cols) < 2:
        raise ValueError(f"Unexpected DINOv3 image/patch geometry: {pixels.shape}, {hidden.shape}")
    grid = hidden[:, first_patch:].float().unflatten(1, (rows, cols)).permute(0, 3, 1, 2)
    regions = F.adaptive_avg_pool2d(grid, (2, 2)).flatten(2).transpose(1, 2)
    return hidden[:, 0].to(device="cpu", dtype=torch.float16).contiguous(), regions.to(
        device="cpu", dtype=torch.float16).contiguous()


def pack(directory, ids, batch_size):
    cls = torch.empty((len(ids), 1024), dtype=torch.float16)
    regions = torch.empty((len(ids), 4, 1024), dtype=torch.float16)
    for a, b in tqdm(shards(len(ids), batch_size), desc="Verify DINO image shards"):
        path = shard_file(directory / "parts", a, b, "pt")
        part = torch.load(path, weights_only=True, map_location="cpu")
        if part["ids"] != ids[a:b]:
            raise ValueError(f"Mismatched DINO image IDs in {path}")
        for key, dest in (("cls", cls), ("regions", regions)):
            tensor = part[key]
            if (tensor.shape != dest[a:b].shape or tensor.dtype != dest.dtype
                    or not tensor.isfinite().all() or tensor.abs().amax(-1).eq(0).any()):
                raise ValueError(f"Invalid DINO {key} in {path}")
            dest[a:b] = tensor
    path = directory / "features.pt"
    save_tensor(path, {"ids": ids, "cls": cls, "regions": regions})
    write_json(directory / "complete.json", {"rows": len(ids), "sha256": digest_file(path)})


def remove_packed_shards(directory, count, batch_size):
    parts = directory / "parts"
    if parts.exists():
        for a, b in shards(count, batch_size):
            shard_file(parts, a, b, "pt").unlink(missing_ok=True)
        parts.rmdir()


def extract(args, split, rank, world, device, checkpoint, processor, model):
    bench = load_split(args.data_root, args.dataset, split)
    ids = image_names(bench.queries) if split == "train" else list(bench.image_paths)
    directory = args.output_root / args.dataset
    if args.limit_images:
        ids = ids[:args.limit_images]
        directory = directory / f"first-{args.limit_images}-images"
    directory = directory / split
    config = {}
    if rank == 0:
        config = dict(dataset=args.dataset, split=split, rows=len(ids), limit_images=args.limit_images,
                      inputs=inputs_signature(args, bench), model=checkpoint, source=digest_file(Path(__file__)),
                      precision="float32 weights, bfloat16 autocast, float16 cache", batch_size=args.batch_size,
                      torch=str(torch.__version__), gpu=torch.cuda.get_device_name(device),
                      packages={k: version(k) for k in ("transformers", "torchvision", "Pillow")}, seed=42)
    with stage_directory(directory, config, args.clean, rank):
        complete = directory / "complete.json"
        if complete.is_file():
            if rank == 0:
                if read_json(complete) != {"rows": len(ids), "sha256": digest_file(directory / "features.pt")}:
                    raise ValueError(f"Published DINO cache has changed: {directory}")
                remove_packed_shards(directory, len(ids), args.batch_size)
                print(f"Verified {len(ids)} cached images: {directory / 'features.pt'}", flush=True)
            return
        ranges = [(a, b) for a, b in shards(len(ids), args.batch_size, rank, world)
                  if not shard_file(directory / "parts", a, b, "pt").is_file()]
        if ranges:
            data = GalleryImages([bench.image_paths[name] for name in ids])
            loader = DataLoader(data, batch_sampler=[range(a, b) for a, b in ranges],
                                num_workers=args.workers, collate_fn=partial(preprocess, processor=processor),
                                pin_memory=True)
            with tqdm(total=sum(b - a for a, b in ranges), unit="img", disable=rank != 0,
                      desc=f"DINO {args.dataset} {split} (rank 0 share)") as progress:
                for (a, b), pixels in zip(ranges, loader, strict=True):
                    cls, regions = describe_images(model, pixels, device)
                    save_tensor(shard_file(directory / "parts", a, b, "pt"),
                                {"ids": ids[a:b], "cls": cls, "regions": regions})
                    progress.update(b - a)
        synchronize()
        if rank == 0:
            pack(directory, ids, args.batch_size)
            remove_packed_shards(directory, len(ids), args.batch_size)
            print(f"Saved {len(ids)} images: {directory / 'features.pt'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--split", nargs="+", choices=("train", "val"), default=("train", "val"))
    parser.add_argument("--model-path", type=Path, default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs/../assets/dino/regions"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4, help="Image preprocessing workers per GPU.")
    parser.add_argument("--limit-images", type=int, default=0, help="First N image IDs per split (0 = all).")
    parser.add_argument("--clean", action="store_true", help="Rebuild the selected DINO feature cache.")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.workers < 0 or args.limit_images < 0:
        parser.error("batch-size must be positive and workers/limit-images nonnegative")
    if not (args.model_path / "model.safetensors").is_file():
        parser.error(f"Expected the local DINOv3-L checkpoint in {args.model_path}")
    with distributed() as (rank, world, device):
        checkpoint = model_signature(args.model_path) if rank == 0 else None
        processor = AutoImageProcessor.from_pretrained(args.model_path, local_files_only=True, use_fast=True)
        model = AutoModel.from_pretrained(args.model_path, local_files_only=True, dtype=torch.float32,
                                          attn_implementation="sdpa").to(device).eval()
        if (model.config.model_type, model.config.hidden_size, model.config.patch_size) != ("dinov3_vit", 1024, 16):
            raise ValueError(f"Expected DINOv3 ViT-L/16 at {args.model_path}")
        for split in args.split:
            extract(args, split, rank, world, device, checkpoint, processor, model)


if __name__ == "__main__":
    main()
