"""Cache sixteen spatial DINO descriptors per image in a train-only patch PCA basis."""

import argparse
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from data import load_split
from gallery_cache import shard_file, shards
from runtime import (digest_file, distributed, inputs_signature, model_signature, read_json,
                     save_tensor, stage_directory, synchronize, write_json)
from sr_lka.features import image_names, load_tensor
from sr_lka.platonic.extract import GalleryImages, preprocess, remove_packed_shards


WIDTH, GRID, SAMPLE_IMAGES, SAMPLE_PATCHES = 64, 4, 1024, 16


def image_loader(ids, paths, ranges, processor, workers):
    data = GalleryImages([paths[name] for name in ids])
    return DataLoader(data, batch_sampler=[range(a, b) for a, b in ranges], num_workers=workers,
                      pin_memory=True, collate_fn=partial(preprocess, processor=processor))


def patch_grid(model, pixels, device):
    # HF DINOv3 outputs CLS, registers, then row-major visual patches.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = model(pixel_values=pixels.to(device, non_blocking=True)).last_hidden_state
    height, width = (x // model.config.patch_size for x in pixels.shape[-2:])
    first = 1 + model.config.num_register_tokens
    if min(height, width) < GRID or hidden.shape != (len(pixels), first + height * width, 1024):
        raise ValueError(f"Invalid DINOv3-L patch grid: {pixels.shape}, {hidden.shape}")
    return F.normalize(hidden[:, first:].float(), dim=-1).unflatten(1, (height, width))


def fit_patch_basis(args, bench, ids, config, root, model, processor, device, rank):
    path = root / "basis/projection.pt"
    with stage_directory(path.parent, {**config, "split": "train", "sample_images": SAMPLE_IMAGES,
                                       "patches_per_image": SAMPLE_PATCHES}, args.clean, rank):
        if rank == 0 and not path.exists():
            rng = torch.Generator().manual_seed(42)
            indices = torch.randperm(len(ids), generator=rng)[:SAMPLE_IMAGES].tolist()
            sampled = [ids[i] for i in indices]
            ranges = list(shards(len(sampled), args.batch_size))
            loader = image_loader(sampled, bench.image_paths, ranges, processor, args.workers)
            selected, positions = [], []
            for pixels in tqdm(loader, desc="Sample training patches for PCA"):
                patches = patch_grid(model, pixels, device).flatten(1, 2)
                count = patches.size(1)
                pos = torch.stack([torch.randperm(count, generator=rng)[:SAMPLE_PATCHES] for _ in pixels])
                rows = torch.arange(len(pixels), device=device)[:, None]
                selected.append(patches[rows, pos.to(device)].flatten(0, 1).cpu())
                positions.append(pos)
            values = torch.cat(selected).double()
            if len(values) <= WIDTH:
                raise ValueError(f"Need more than {WIDTH} sampled training patches for PCA")
            mean = values.mean(0)
            values -= mean
            matrix = values.T @ values / (len(values) - 1)
            eigenvalues, vectors = torch.linalg.eigh(matrix)
            energy = eigenvalues[-WIDTH:].flip(0)
            if not torch.isfinite(energy).all() or energy[-1] <= 0:
                raise ValueError("Degenerate train patch covariance")
            axes = vectors[:, -WIDTH:].flip(1).contiguous()
            axes *= axes[axes.abs().argmax(0), torch.arange(WIDTH)].sign()
            save_tensor(path, dict(center=mean.float(), axes=axes.float(), eigenvalues=energy.float(),
                                   total_variance=float(eigenvalues.sum()), image_ids=sampled,
                                   patch_indices=torch.cat(positions)))
    basis = load_tensor(path)
    return basis["center"].to(device), basis["axes"].to(device), digest_file(path)


def publish(directory, ids, batch_size, basis_hash):
    path = directory / "features.pt"
    features = torch.empty(len(ids), GRID**2, WIDTH, dtype=torch.float16)
    for a, b in tqdm(shards(len(ids), batch_size), desc="Verify compressed patch shards"):
        shard = load_tensor(shard_file(directory / "parts", a, b, "pt"))
        patches = shard["patches"]
        if (shard["ids"] != ids[a:b] or patches.dtype != features.dtype or patches.shape != features[a:b].shape
                or not (patches.float().norm(dim=-1) - 1.).abs().lt(.002).all()):
            raise ValueError(f"Invalid dense patch cache rows [{a}, {b})")
        features[a:b] = patches
    save_tensor(path, dict(ids=ids, patches=features, basis_sha256=basis_hash))
    write_json(directory / "complete.json", dict(rows=len(ids), sha256=digest_file(path)))


def cache_split(args, bench, ids, config, directory, basis, model, processor, rank, world, device):
    center, axes, basis_hash = basis
    config = dict(config, basis_sha256=basis_hash, rows=len(ids), split=bench.split)
    with stage_directory(directory, config, args.clean, rank):
        if (directory / "complete.json").is_file():
            if rank == 0:
                expected = dict(rows=len(ids), sha256=digest_file(directory / "features.pt"))
                if read_json(directory / "complete.json") != expected:
                    raise ValueError(f"Published patch cache changed: {directory}")
                remove_packed_shards(directory, len(ids), args.batch_size)
            return
        ranges = [(a, b) for a, b in shards(len(ids), args.batch_size, rank, world)
                  if not shard_file(directory / "parts", a, b, "pt").is_file()]
        if ranges:
            loader = image_loader(ids, bench.image_paths, ranges, processor, args.workers)
            for (a, b), pixels in tqdm(zip(ranges, loader, strict=True), total=len(ranges), disable=rank != 0,
                                       desc=f"Cache {bench.dataset}/{bench.split} dense patches (rank 0 share)"):
                grid = patch_grid(model, pixels, device).permute(0, 3, 1, 2)
                pooled = F.adaptive_avg_pool2d(grid, (GRID, GRID)).flatten(2).transpose(1, 2)
                compressed = F.normalize((pooled - center) @ axes, dim=-1)
                save_tensor(shard_file(directory / "parts", a, b, "pt"),
                            dict(ids=ids[a:b], patches=compressed.half().cpu().contiguous()))
        synchronize()
        if rank == 0:
            publish(directory, ids, args.batch_size, basis_hash)
            remove_packed_shards(directory, len(ids), args.batch_size)
            print(f"Saved {len(ids)} compressed patch grids: {directory / 'features.pt'}", flush=True)


@torch.inference_mode()
def run(args, rank, world, device):
    processor = AutoImageProcessor.from_pretrained(args.model_path, local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(args.model_path, local_files_only=True, dtype=torch.float32,
                                      attn_implementation="sdpa").to(device).eval()
    if (model.config.model_type, model.config.hidden_size, model.config.patch_size) != ("dinov3_vit", 1024, 16):
        raise ValueError(f"Expected DINOv3 ViT-L/16 at {args.model_path}")
    root = args.output_root / args.dataset
    if args.limit_images:
        root = root / f"first-{args.limit_images}-images"
    train = load_split(args.data_root, args.dataset, "train")
    names = image_names(train.queries)
    if args.limit_images:
        names = names[:args.limit_images]
    base = {}
    if rank == 0:
        base = dict(dataset=args.dataset, model=model_signature(args.model_path), source=digest_file(Path(__file__)),
                    reader=digest_file(Path(__file__).with_name("extract.py")), grid=GRID, width=WIDTH, whiten=False,
                    seed=42, limit_images=args.limit_images, batch_size=args.batch_size, torch=str(torch.__version__),
                    gpu=torch.cuda.get_device_name(device), packages={k: version(k) for k in ("transformers", "torchvision", "Pillow")})
    train_config = dict(base, inputs=inputs_signature(args, train) if rank == 0 else None)
    basis = fit_patch_basis(args, train, names, train_config, root, model, processor, device, rank)
    for split in args.split:
        bench, ids, config = train, names, train_config
        if split == "val":
            bench = load_split(args.data_root, args.dataset, split)
            ids = list(bench.image_paths)
            if args.limit_images:
                ids = ids[:args.limit_images]
            config = dict(base, inputs=inputs_signature(args, bench) if rank == 0 else None)
        cache_split(args, bench, ids, config, root / split, basis, model, processor, rank, world, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cirr", "fashioniq"), required=True)
    parser.add_argument("--split", nargs="+", choices=("train", "val"), default=("train", "val"))
    parser.add_argument("--model-path", type=Path, default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs/_checks/platonic_dense"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit-images", type=int, default=0)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if args.limit_images < 0 or args.workers < 0 or args.batch_size < 1:
        parser.error("Invalid image limit, workers or batch size")
    with distributed() as (rank, world, device):
        run(args, rank, world, device)
