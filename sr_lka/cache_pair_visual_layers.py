"""Cache two language-backbone visual states of independent target images from 512 fixed validation pairs."""

import argparse
from dataclasses import replace
import hashlib
from importlib.metadata import version
from pathlib import Path
import shutil

from filelock import FileLock
import numpy as np
from PIL import Image
from qwen_vl_utils.vision_process import smart_resize
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from evaluate import frozen_gallery_root
from gallery_cache import gallery_inputs, shard_file, shards
from metrics import normalized_features, scope_signature
from model import CIRModel, MAX_PIXELS, MIN_PIXELS
from runtime import (digest_file, distributed, model_signature, read_json, save_tensor,
                     stage_directory, synchronize, write_json)
from sr_lka.cache import _read
from sr_lka.math_val_cache import BATCH, CONTROL, _control
from sr_lka.probe_pooled_pairs import sample_rows
from sr_lka.provenance import package_sources


EARLY, LATE, HIDDEN = 14, 28, 2048
RESERVE = 8 * 2**30


def cache_directory(root, dataset):
    return Path(root) / dataset / "main/cache/paired-visual-layers/val"


def _selection(root, bench, gallery):
    pairs, _, sample_sha = sample_rows(root, bench, {"gallery": gallery})
    wanted = {name for pair in pairs for name in pair["targets"]}
    order = list(bench.image_paths)
    selected = [key for key in order if key in wanted]
    if len(selected) != len(wanted):
        raise ValueError("An annotated pair target is outside the original complete image index")
    batches = []
    for a, b in shards(len(order), BATCH):
        positions = [i for i, key in enumerate(order[a:b]) if key in wanted]
        if positions:
            batches.append((a, b, positions))
    return order, selected, batches, sample_sha


def _size(path):
    # Exactly the resizing rule used by check_model.select_pair for Qwen-3 VL with 16x16 patches and 2x2 merge.
    with Image.open(path) as im:
        w, h = im.size
    h, w = smart_resize(h, w, factor=32, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    return h * w // 32**2


def _check(part, ids, counts, verify_values=False):
    offsets, early, late = part["offsets"], part["layer14"], part["layer28"]
    total = sum(counts)
    if (part["ids"] != ids or offsets.dtype != torch.long or offsets.shape != (len(ids)+1,)
            or offsets[0] != 0 or offsets[-1] != total or offsets.diff().tolist() != counts or min(counts) < 1
            or early.shape != (total, HIDDEN) or late.shape != early.shape
            or early.dtype != torch.bfloat16 or late.dtype != torch.bfloat16):
        raise ValueError(f"Invalid paired visual states, image IDs or offsets for {ids[:2]}")
    if verify_values and (not early.isfinite().all() or not late.isfinite().all()):
        raise ValueError(f"Nonfinite paired visual states for {ids[:2]}")


def _hash(value):
    return hashlib.sha256(value.contiguous().numpy()).hexdigest()


def load_pair_visual_layers(output_root, dataset, bench):
    """Return image-ID -> {14: BF16[P,2048], 28: BF16[P,2048]} on CPU and verified metadata."""
    dest = cache_directory(output_root, dataset)
    cfg, status = read_json(dest / "config.json"), read_json(dest / "verified.json")
    if (bench.dataset != dataset or bench.split != "val" or len(bench.queries) != bench.total_queries
            or cfg["dataset"] != dataset or cfg["scope_sha256"] != scope_signature(bench)
            or status["config_sha256"] != digest_file(dest / "config.json")):
        raise ValueError("Visual cache does not belong to this complete validation scope")
    order, selected, batches, sample_sha = _selection(Path(output_root) / dataset, bench, cfg["gallery"])
    if cfg["selected_ids"] != selected or cfg["sample_sha256"] != sample_sha or status["images"] != len(selected):
        raise ValueError("Visual target IDs or fixed validation pairs differ from the cache")
    result = {}
    for a, b, positions in batches:
        path = shard_file(dest / "images", a, b, "pt")
        if digest_file(path) != status["shards_sha256"][path.name]:
            raise ValueError(f"Changed visual cache shard: {path}")
        part = _read(path)
        ids = [order[a+i] for i in positions]
        _check(part, ids, [cfg["patch_counts"][key] for key in ids])
        offsets = part["offsets"].tolist()
        for key, start, end in zip(ids, offsets[:-1], offsets[1:], strict=True):
            result[key] = {EARLY: part["layer14"][start:end], LATE: part["layer28"][start:end]}
    return result, {**cfg, **status}


@torch.inference_mode()
def _encode(model, paths, positions):
    inputs, layout = model._inputs(paths, None)
    index = torch.tensor(positions, device=model.backbone.device)
    valid = layout.visual.valid[index]
    columns = layout.visual.columns[index][valid]
    image_rows = index[:, None].expand_as(valid)[valid]
    captured = []

    def tap(_module, args):
        # Input to block 15 includes block 14's output. Clone only the selected image positions.
        captured.append(args[0][image_rows, columns])

    hook = model.backbone.language_model.layers[EARLY].register_forward_pre_hook(tap)
    try:
        final = model.backbone(**inputs, use_cache=False, return_dict=True).last_hidden_state
    finally:
        hook.remove()
    if len(captured) != 1 or final.dtype != torch.bfloat16 or captured[0].dtype != torch.bfloat16:
        raise ValueError("Expected one BF16 block-14 capture and a native BF16 final RMSNorm output")
    late = final[image_rows, columns]
    terminal = final[torch.arange(len(paths), device=final.device), layout.terminal]
    native = F.normalize(terminal, dim=-1).float().cpu()
    counts = valid.sum(1).cpu()
    return native, dict(layer14=captured[0].cpu(), layer28=late.cpu(),
                        offsets=torch.cat((counts.new_zeros(1), counts.cumsum(0))))


def _check_space(directory, need):
    free = shutil.disk_usage(directory).free
    if free < need + RESERVE:
        raise OSError(f"Paired visual-cache write needs {need/2**30:.3f} GiB, {free/2**30:.2f} GiB free; "
                      "8 GiB must remain free")
    return free


def build(args, rank, world, device):
    bench = load_split(args.data_root, args.dataset, "val")
    root = args.output_root / args.dataset
    control, scope = _control(args.output_root, bench)
    gallery = control["gallery"]
    order, selected, batches, sample_sha = _selection(root, bench, gallery)
    base_root = frozen_gallery_root(root / CONTROL, "val", gallery, False, rank, world)
    matches = [p.parent for p in base_root.glob("*/config.json") if read_json(p) == gallery]
    if len(matches) != 1:
        raise ValueError(f"Expected the original unique frozen gallery for validation in {base_root}")
    raw_dir = matches[0]
    val_dir = root / "main/analysis/sr_lka/math-val-features"
    val_config, replay = read_json(val_dir / "config.json"), read_json(val_dir / "replay.json")
    eval_bank = _read(val_dir / "gallery.pt")
    if (val_config["gallery"] != gallery or replay["config_sha256"] != digest_file(val_dir / "config.json")
            or replay["parity"] == "metric_mismatch" or eval_bank["ids"] != order
            or eval_bank["vectors"].shape != (len(order), HIDDEN) or eval_bank["vectors"].dtype != torch.float32):
        raise ValueError("Verified validation gallery or image order differs from the gallery producer")
    counts = {key: _size(bench.image_paths[key]) for key in selected}
    if rank == 0:
        index_bench = replace(bench, galleries=bench.index_galleries or bench.galleries)
        if (gallery_inputs(index_bench, args.data_root) != gallery["images"]
                or model_signature(args.model_path) != gallery["base_model"]
                or torch.cuda.get_device_name(device) != gallery["gpu"] or str(torch.__version__) != gallery["torch"]
                or torch.version.cuda != gallery["cuda"]
                or any(version(k) != v for k,v in {**gallery["packages"], **gallery["image_packages"]}.items())):
            raise ValueError("Current gallery images, model weights, GPU or software differ from the frozen replay")
    dest = cache_directory(args.output_root, args.dataset)
    cfg = dict(dataset=args.dataset, split="val", scope_sha256=scope, gallery=gallery, sample_sha256=sample_sha,
               selected_ids=selected, patch_counts=counts, layers=[EARLY,LATE], hidden=HIDDEN, batch_size=BATCH,
               val_cache_sha256=replay["config_sha256"], native_gallery_sha256=digest_file(raw_dir / "config.json"),
               source={**package_sources("cache_pair_visual_layers.py", "probe_pooled_pairs.py"),
                       "model.py": digest_file(Path(__file__).resolve().parents[1] / "model.py")})
    spatial_bytes = 2 * 2 * HIDDEN

    def estimate(a, positions):
        return spatial_bytes * sum(counts[order[a+i]] for i in positions) + 16384

    with stage_directory(dest, cfg, args.clean, rank):
        config_sha = digest_file(dest / "config.json")
        if rank == 0:
            pending = sum(estimate(a,pos) for a,b,pos in batches if not shard_file(dest / "images", a,b,"pt").exists())
            free = _check_space(dest, pending) if pending else shutil.disk_usage(dest).free
            print(f"{args.dataset}: {len(selected)} unique targets, {sum(counts.values())} patches per layer, "
                  f"{len(batches)} original gallery batches, pending {pending/2**30:.3f} GiB, "
                  f"{free/2**30:.2f} GiB free; reserve 8 GiB", flush=True)
        synchronize()
        model = None
        for a, b, positions in tqdm(batches[rank::world], desc="Replay complete original gallery batches", disable=rank != 0):
            path = shard_file(dest / "images", a, b, "pt")
            if path.is_file():
                continue
            if model is None:
                model = CIRModel(args.model_path, mode="base").to(device).eval()
                if model.depth != LATE or model.hidden_size != HIDDEN:
                    raise ValueError("Expected the 28-block, 2048-dimensional Qwen language backbone")
            native, part = _encode(model, [bench.image_paths[key] for key in order[a:b]], positions)
            start = a // 32 * 32
            raw = _read(shard_file(raw_dir, start, min(start+32,len(order)), "pt"))
            original = raw["features"][a-start:b-start]
            if (raw["ids"][a-start:b-start] != order[a:b] or original.dtype != torch.float32
                    or not torch.equal(native, original)):
                raise ValueError(f"Original BF16-normalized gallery vector differs in batch {a}:{b}")
            if not np.array_equal(normalized_features(native), eval_bank["vectors"][a:b].numpy()):
                raise ValueError(f"Official FP32 row normalization differs in gallery batch {a}:{b}")
            ids = [order[a+i] for i in positions]
            part.update(ids=ids, native_batch_sha256=_hash(original), config_sha256=config_sha)
            _check(part, ids, [counts[key] for key in ids], verify_values=True)
            # All writers of this cache family share a disk reservation across datasets and ranks.
            with FileLock(args.output_root / ".paired-visual-write.lock"):
                _check_space(dest, estimate(a, positions))
                save_tensor(path, part)
        synchronize()
        if rank == 0:
            old = read_json(dest / "verified.json") if (dest / "verified.json").is_file() else None
            hashes = {}
            for a, b, positions in tqdm(batches, desc="Verify dual-layer target shards"):
                path = shard_file(dest / "images", a, b, "pt")
                part = _read(path)
                ids = [order[a+i] for i in positions]
                _check(part, ids, [counts[key] for key in ids])
                start = a // 32 * 32
                raw = _read(shard_file(raw_dir, start, min(start+32,len(order)), "pt"))
                original = raw["features"][a-start:b-start]
                hashes[path.name] = digest_file(path)
                if (part["config_sha256"] != config_sha or raw["ids"][a-start:b-start] != order[a:b]
                        or part["native_batch_sha256"] != _hash(original)
                        or not np.array_equal(normalized_features(original), eval_bank["vectors"][a:b].numpy())
                        or (old is not None and old["shards_sha256"][path.name] != hashes[path.name])):
                    raise ValueError(f"Published native gallery parity, source or digest changed for {path}")
            write_json(dest / "verified.json", dict(config_sha256=config_sha, images=len(selected), reference_pairs=512,
                       patches_per_layer=sum(counts.values()), all_target_patch_counts_match=True,
                       exact_bf16_normalized_and_fp32_ranking_rows=sum(b-a for a,b,_ in batches),
                       shards_sha256=hashes))
            print(f"Verified {len(selected)} paired target images: {dest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["cirr", "fashioniq"], required=True)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    with distributed() as runtime:
        build(args, *runtime)
