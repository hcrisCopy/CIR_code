"""Cache every native DINOv3-L/16 patch in a train-fitted PCA basis."""

import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from data import load_split
from gallery_cache import shard_file, shards
from runtime import (atomic_file, digest_file, distributed, inputs_signature, model_signature,
                     read_json, save_tensor, stage_directory, synchronize, write_json)
from sr_lka.features import image_names, load_tensor
from sr_lka.platonic.dense_cache import SAMPLE_IMAGES, SAMPLE_PATCHES, image_loader, patch_grid
from sr_lka.platonic.extract import remove_packed_shards


GRID = 14
PAYLOAD = "patches.f16"


def native_grid(model, pixels, device):
    # The checkpoint processor defines the view. Keep every output token in raster order.
    grid = patch_grid(model, pixels, device)
    if grid.shape[1:3] != (GRID, GRID):
        raise ValueError(f"Expected a {GRID}x{GRID} patch map, got {tuple(grid.shape[1:3])}")
    return grid.flatten(1, 2)


def fit_basis(args, bench, ids, processor, model, root, config, rank, device):
    directory = root / "basis"
    path = directory / "projection.pt"
    identity = dict(config, split="train", sample_images=SAMPLE_IMAGES, patches_per_image=SAMPLE_PATCHES)
    with stage_directory(directory, identity, args.clean, rank):
        if rank == 0 and not path.exists():
            rng = torch.Generator().manual_seed(42)
            sampled = [ids[i] for i in torch.randperm(len(ids), generator=rng)[:SAMPLE_IMAGES].tolist()]
            ranges = list(shards(len(sampled), args.batch_size))
            loader = image_loader(sampled, bench.image_paths, ranges, processor, args.workers)
            selected, positions = [], []
            for pixels in tqdm(loader, desc="Fit PCA on training patches"):
                patches = native_grid(model, pixels, device)
                pos = torch.stack([torch.randperm(GRID**2, generator=rng)[:SAMPLE_PATCHES] for _ in pixels])
                rows = torch.arange(len(pixels), device=device)[:, None]
                selected.append(patches[rows, pos.to(device)].flatten(0, 1).cpu())
                positions.append(pos)
            values = torch.cat(selected).double()
            if len(values) <= args.width:
                raise ValueError(f"Need more than {args.width} sampled training patches for PCA")
            center = values.mean(0)
            values -= center
            eigenvalues, vectors = torch.linalg.eigh(values.T @ values / (len(values) - 1))
            eigen = eigenvalues[-args.width:].flip(0)
            if not eigen.isfinite().all() or eigen[-1] <= 0:
                raise ValueError("Degenerate training patch covariance")
            axes = vectors[:, -args.width:].flip(1).contiguous()
            axes *= axes[axes.abs().argmax(0), torch.arange(args.width)].sign()
            fraction = float(eigen.sum() / eigenvalues.sum())
            save_tensor(path, dict(center=center.float(), axes=axes.float(), eigenvalues=eigen.float(),
                                   retained_variance=fraction, image_ids=sampled, patch_indices=torch.cat(positions)))
            print(f"Training patch variance retained at width {args.width}: {fraction:.4f}", flush=True)
    basis = load_tensor(path)
    return basis["center"].to(device), basis["axes"].to(device), digest_file(path)


def load_native_patches(directory, names, device="cpu", *, verify=False):
    """Read [image, 196, width] FP16 patches ordered by image ID; CPU in cache order uses mmap."""
    directory, names = Path(directory), list(names)
    meta = read_json(directory / "complete.json")
    ids, width, basis_hash = meta["ids"], meta["width"], meta["basis_sha256"]
    config = read_json(directory / "config.json")
    if (meta["grid"] != GRID or width != config["width"] or basis_hash != config["basis_sha256"]
            or len(ids) != config["rows"] or len(set(ids)) != len(ids)
            or config["ids_sha256"] != ordered_ids_digest(ids)):
        raise ValueError(f"Invalid native patch index or PCA identity in {directory}")
    path = directory / PAYLOAD
    elements = len(ids) * GRID**2 * width
    if path.stat().st_size != 2 * elements or (verify and digest_file(path) != meta["sha256"]):
        raise ValueError(f"Invalid native patch payload in {directory}")
    table = torch.from_file(str(path), shared=False, size=elements, dtype=torch.float16).view(len(ids), GRID**2, width)
    if names != ids:
        index = {name: i for i, name in enumerate(ids)}
        selection = torch.tensor([index[name] for name in names], dtype=torch.long)
        table = table.index_select(0, selection)
    return table.to(device), basis_hash


def ordered_ids_digest(ids):
    digest = hashlib.sha256()
    for name in ids:
        value = name.encode("utf-8")
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)
    return digest.hexdigest()


def pack(directory, ids, width, batch, basis_hash):
    # Write sequentially. The published array is mmap-able, without a second RAM-sized allocation.
    digest = hashlib.sha256()
    with atomic_file(directory / PAYLOAD, "wb") as writer:
        for a, b in tqdm(shards(len(ids), batch), desc="Verify and pack native patches"):
            part = load_tensor(shard_file(directory / "parts", a, b, "pt"))
            x = part["patches"]
            if (part["ids"] != ids[a:b] or part["basis_sha256"] != basis_hash or x.dtype != torch.float16
                    or x.shape != (b - a, GRID**2, width) or not x.is_contiguous()
                    or not (x.float().norm(dim=-1) - 1.).abs().lt(.002).all()):
                raise ValueError(f"Invalid native patch shard [{a}, {b}) in {directory}")
            data = memoryview(x.numpy()).cast("B")
            writer.write(data)
            digest.update(data)
    write_json(directory / "complete.json", dict(ids=ids, grid=GRID, width=width, basis_sha256=basis_hash,
                                                  sha256=digest.hexdigest()))


def cache_split(args, bench, ids, processor, model, basis, directory, config, rank, world, device):
    center, axes, basis_hash = basis
    identity = dict(config, split=bench.split, rows=len(ids), ids_sha256=ordered_ids_digest(ids),
                    basis_sha256=basis_hash)
    with stage_directory(directory, identity, args.clean, rank):
        if (directory / "complete.json").is_file():
            if rank == 0:
                load_native_patches(directory, ids, verify=True)
                remove_packed_shards(directory, len(ids), args.batch_size)
            return
        ranges = [(a, b) for a, b in shards(len(ids), args.batch_size, rank, world)
                  if not shard_file(directory / "parts", a, b, "pt").exists()]
        if ranges:
            loader = image_loader(ids, bench.image_paths, ranges, processor, args.workers)
            for (a, b), pixels in tqdm(zip(ranges, loader, strict=True), total=len(ranges), disable=rank != 0,
                                       desc=f"Cache native patches {bench.dataset}/{bench.split} (rank 0 share)"):
                patches = native_grid(model, pixels, device)
                projected = F.normalize((patches - center) @ axes, dim=-1)
                save_tensor(shard_file(directory / "parts", a, b, "pt"),
                            dict(ids=ids[a:b], patches=projected.half().cpu().contiguous(), basis_sha256=basis_hash))
        synchronize()
        if rank == 0:
            pack(directory, ids, args.width, args.batch_size, basis_hash)
            remove_packed_shards(directory, len(ids), args.batch_size)
            print(f"Saved {len(ids)} x {GRID**2} x {args.width} patches in {directory}", flush=True)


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
    base = {}
    if rank == 0:
        base = dict(dataset=args.dataset, model=model_signature(args.model_path), width=args.width, grid=GRID,
                    whiten=False, seed=42, batch_size=args.batch_size, limit_images=args.limit_images,
                    source={p: digest_file(Path(__file__).with_name(p))
                            for p in ("native_patches.py", "dense_cache.py", "extract.py")},
                    torch=str(torch.__version__), gpu=torch.cuda.get_device_name(device),
                    packages={k: version(k) for k in ("transformers", "torchvision", "Pillow")})
    train = load_split(args.data_root, args.dataset, "train")
    names = image_names(train.queries)[:args.limit_images or None]
    train_config = dict(base, inputs=inputs_signature(args, train) if rank == 0 else None)
    basis = fit_basis(args, train, names, processor, model, root, train_config, rank, device)
    for split in args.split:
        bench, ids, config = train, names, train_config
        if split == "val":
            bench = load_split(args.data_root, args.dataset, split)
            ids = list(bench.image_paths)[:args.limit_images or None]
            config = dict(base, inputs=inputs_signature(args, bench) if rank == 0 else None)
        cache_split(args, bench, ids, processor, model, basis, root / split, config, rank, world, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cirr", "fashioniq"), required=True)
    parser.add_argument("--split", nargs="+", choices=("train", "val"), default=("train", "val"))
    parser.add_argument("--model-path", type=Path, default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs/_checks/platonic_native_patches"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit-images", type=int, default=0)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if args.limit_images < 0 or args.workers < 0 or args.batch_size < 1 or not 1 <= args.width <= 1024:
        parser.error("Invalid image limit, workers, batch size or PCA width")
    with distributed() as (rank, world, device):
        run(args, rank, world, device)
