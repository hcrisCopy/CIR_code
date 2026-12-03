"""Gaussian kernel mean of every visual token of each standalone training image.

Random Fourier features: https://papers.nips.cc/paper_files/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html
Kernel means: https://jmlr.org/papers/v13/gretton12a.html
"""

import argparse
from collections import defaultdict
from contextlib import ExitStack, nullcontext
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import scope_signature
from runtime import (digest_file, distributed, inputs_signature, read_json,
                     save_tensor, stage_directory, synchronize, write_json)
from sr_lka.cache import _ranges, _read, _validate
from sr_lka.provenance import package_sources


LAYER, DIM, SEED = 28, 256, 42
PAIRS, WIDTH = 4096, 128


def _destination(root, dataset):
    return Path(root) / dataset / "main/cache/math-patch-means/layer-28-rff256"


def _names(bench):
    if (bench.split != "train" or len(bench.queries) != bench.total_queries
            or any(q.target is None for q in bench.queries)):
        raise ValueError("Patch means require the complete labeled training split")
    return list(dict.fromkeys(name for q in bench.queries for name in (q.reference, q.target)))


def _digest(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _unit(patches):
    values = patches.float()
    lengths = torch.linalg.vector_norm(values, dim=1, keepdim=True)
    if not (torch.isfinite(lengths) & (lengths > 0)).all():
        raise ValueError("A visual token has a non-finite or zero norm")
    return values / lengths


def _bandwidth(source, ranges, names, hidden, config_hash):
    # Sample ordered, distinct image pairs uniformly. Each endpoint supplies one uniform patch.
    n = len(names)
    if n < 2:
        raise ValueError("Bandwidth requires at least two distinct training images")
    rng = torch.Generator().manual_seed(SEED)
    left = torch.randint(n, (PAIRS,), generator=rng)
    right = torch.randint(n - 1, (PAIRS,), generator=rng)
    right += (right >= left).long()
    image_rows = torch.cat((left, right))
    u = torch.rand(2 * PAIRS, generator=rng, dtype=torch.float64)
    order = torch.argsort(image_rows, stable=True)
    sorted_rows = image_rows[order]
    sampled = torch.empty((2 * PAIRS, hidden), dtype=torch.bfloat16)
    selected = torch.empty(2 * PAIRS, dtype=torch.long)
    # Only touch sampled patch pages in the training HS memory maps.
    for a, b in tqdm(ranges, desc="Sample distinct-image patch distances"):
        lo, hi = torch.searchsorted(sorted_rows, torch.tensor([a, b])).tolist()
        if lo == hi:
            continue
        dest = order[lo:hi]
        raw = _read(shard_file(source, a, b, "pt"))
        _validate(raw, names[a:b], hidden, "images")
        offsets = raw["visual_offsets"]
        local = sorted_rows[lo:hi] - a
        within = (u[dest] * offsets.diff()[local]).long()
        selected[dest] = within
        sampled[dest] = raw["visual"][offsets[local] + within]
    normalized = _unit(sampled)
    distances = (normalized[:PAIRS] - normalized[PAIRS:]).norm(dim=1)
    q10, sigma, q90 = torch.quantile(distances, torch.tensor([.1, .5, .9])).tolist()
    if not (math.isfinite(sigma) and sigma > 0):
        raise ValueError("Training inter-image patch median distance is zero or non-finite")
    return dict(config_sha256=config_hash, sigma=sigma, q10=q10, q90=q90, pairs=PAIRS,
                distinct_image_ids=int(image_rows.unique().numel()),
                sampled_image_indices_and_patch_indices_sha256=_digest([image_rows.tolist(), selected.tolist()]))


def _basis(hidden, sigma, device):
    rng = torch.Generator().manual_seed(SEED)
    weight = torch.randn(hidden, DIM, generator=rng) / sigma
    phase = torch.rand(DIM, generator=rng) * (2 * math.pi)
    h = hashlib.sha256(weight.numpy().tobytes() + phase.numpy().tobytes()).hexdigest()
    return weight.to(device), phase.to(device), h


def _write_shard(path, ranges, names, source, hidden, weight, phase, config_hash, basis_hash):
    means, counts = [], []
    for a, b in ranges:
        raw = _read(shard_file(source, a, b, "pt"))
        _validate(raw, names[a:b], hidden, "images")
        tokens = _unit(raw["visual"].to(weight.device))
        features = ((tokens @ weight) + phase).cos_().mul_(math.sqrt(2 / DIM))
        offsets = raw["visual_offsets"].tolist()
        means.extend(features[start:end].mean(0) for start, end in zip(offsets, offsets[1:]))
        counts.extend(raw["visual_offsets"].diff().tolist())
    start, end = ranges[0][0], ranges[-1][1]
    save_tensor(path, dict(ids=names[start:end], means=torch.stack(means).cpu(), counts=torch.tensor(counts),
                           config_sha256=config_hash, basis_sha256=basis_hash))


def _part(path, names, config_hash, basis_hash):
    part = _read(path)
    means, counts = part["means"], part["counts"]
    if (part["ids"] != names or part["config_sha256"] != config_hash or part["basis_sha256"] != basis_hash
            or means.shape != (len(names), DIM) or means.dtype != torch.float32 or not means.isfinite().all()
            or counts.shape != (len(names),) or counts.dtype != torch.long or (counts < 1).any()):
        raise ValueError(f"Invalid patch-mean shard or training image order in {path}")
    return means, counts


def load_patch_means(output_root, dataset, train_bench):
    """Return train-image IDs, their CPU FP32 kernel means [G,256], and the verification metadata."""
    dest = _destination(output_root, dataset)
    names = _names(train_bench)
    config, status = read_json(dest / "config.json"), read_json(dest / "verified.json")
    if (dataset != train_bench.dataset or config["dataset"] != dataset
            or config["scope_sha256"] != scope_signature(train_bench) or config["ids_sha256"] != _digest(names)
            or status["images"] != len(names) or status["config_sha256"] != digest_file(dest / "config.json")
            or status["bandwidth_sha256"] != digest_file(dest / "bandwidth.json")):
        raise ValueError("Patch means have a different scope, source, image order or bandwidth")
    parts = []
    for a, b in shards(len(names), WIDTH):
        path = shard_file(dest / "images", a, b, "pt")
        if digest_file(path) != status["shards_sha256"][path.name]:
            raise ValueError(f"Changed patch-mean shard: {path}")
        means, _ = _part(path, names[a:b], status["config_sha256"], status["basis_sha256"])
        parts.append(means)
    return names, torch.cat(parts), {**config, **status}


@torch.inference_mode()
def build(args, rank, world, device):
    bench = load_split(args.data_root, args.dataset, "train")
    names = _names(bench)
    dest = _destination(args.output_root, args.dataset)
    raw_stage = args.output_root / args.dataset / "main/cache/sr_lka/layer-28/all"
    source = raw_stage / "raw/images"
    with ExitStack() as locks:
        if rank == 0:
            import fcntl
            lease = locks.enter_context((raw_stage.parent / ".all.readers.lock").open("a"))
            fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
        raw = read_json(raw_stage / "config.json")
        hidden = raw["hidden_size"]
        if (raw["kind"] != "sr_lka_raw" or raw["layer"] != LAYER or hidden != 2048
                or (rank == 0 and raw["inputs"] != inputs_signature(args, bench))):
            raise ValueError("Standalone image HS do not match the full training split and layer")
        ranges = _ranges(len(names), raw["batch_size"])
        groups = defaultdict(list)
        for a, b in ranges:
            groups[a // WIDTH].append((a, b))
        config = {}
        if rank == 0:
            stats = []
            for a, b in ranges:
                path = shard_file(source, a, b, "pt")
                stat = path.stat()
                stats.append((path.name, stat.st_size, stat.st_mtime_ns))
            config = dict(dataset=args.dataset, split="train", scope_sha256=scope_signature(bench),
                          ids_sha256=_digest(names), raw_manifest_sha256=digest_file(raw_stage / "config.json"),
                          raw_shard_stats_sha256=_digest(stats), code=package_sources("patch_mean_cache.py", "cache.py"),
                          torch=str(torch.__version__), device_type=device.type, layer=LAYER, dim=DIM,
                          seed=SEED, bandwidth_pairs=PAIRS, kernel="exp(-||unit(x)-unit(y)||^2/(2*sigma^2))")
        locks.enter_context(stage_directory(dest, config, args.clean, rank))
        config_hash = digest_file(dest / "config.json")
        if (dest / "verified.json").is_file():
            if rank == 0:
                load_patch_means(args.output_root, args.dataset, bench)
                print(f"Verified existing training patch means: {dest}", flush=True)
            return
        bw_path = dest / "bandwidth.json"
        if rank == 0 and not bw_path.is_file():
            write_json(bw_path, _bandwidth(source, ranges, names, hidden, config_hash))
        synchronize()
        bandwidth = read_json(bw_path)
        if bandwidth["config_sha256"] != config_hash:
            raise ValueError("Bandwidth belongs to another training scope")
        weight, phase, basis_hash = _basis(hidden, bandwidth["sigma"], device)
        for a, b in tqdm(list(shards(len(names), WIDTH, rank, world)), desc="Pool all training patches",
                         disable=rank != 0):
            path = shard_file(dest / "images", a, b, "pt")
            if path.is_file():
                _part(path, names[a:b], config_hash, basis_hash)
            else:
                _write_shard(path, groups[a // WIDTH], names, source, hidden, weight, phase, config_hash, basis_hash)
        synchronize()
        if rank == 0:
            all_counts, hashes = [], {}
            for a, b in shards(len(names), WIDTH):
                path = shard_file(dest / "images", a, b, "pt")
                _, counts = _part(path, names[a:b], config_hash, basis_hash)
                all_counts.extend(counts.tolist())
                hashes[path.name] = digest_file(path)
            status = dict(config_sha256=config_hash, bandwidth_sha256=digest_file(bw_path), basis_sha256=basis_hash,
                          images=len(names), total_patches=sum(all_counts), min_patches=min(all_counts),
                          max_patches=max(all_counts), sigma=bandwidth["sigma"], shards_sha256=hashes)
            write_json(dest / "verified.json", status)
            print(f"{args.dataset}: {len(names)} images, {sum(all_counts)} patches, sigma={status['sigma']:.6f}",
                  flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["cirr", "fashioniq"])
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if args.device == "cpu" and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        parser.error("Distributed cache construction uses CUDA")
    torch.set_float32_matmul_precision("highest")
    with (distributed() if args.device == "cuda" else nullcontext((0, 1, torch.device("cpu")))) as runtime:
        build(args, *runtime)
