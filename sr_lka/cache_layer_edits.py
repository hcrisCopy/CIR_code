"""Cache intermediate Qwen edit-token and terminal states in original query order."""

import argparse
from dataclasses import replace
import hashlib
import math
from pathlib import Path
import shutil

import torch
from tqdm import tqdm

from data import load_split
from gallery_cache import gallery_inputs, shard_file, shards
from metrics import scope_signature
from runtime import (digest_file, distributed, inputs_signature, model_signature, read_json,
                     save_tensor, stage_directory, synchronize, write_json)
from sr_lka.cache import BLOCK, _ranges, _read
from sr_lka.encoder import FrozenReadout
from sr_lka.math_val_cache import BATCH as FILE_ROWS, LAYER as FINAL_LAYER
from sr_lka.provenance import package_sources


def cache_directory(root, dataset, split, layer, limit=0):
    scope = f"first-{limit}" if limit else "all"
    return Path(root) / dataset / "main/cache/layer-edits" / f"layer-{layer}" / split / scope


def _hash(tensor):
    return hashlib.sha256(tensor.contiguous().numpy()).hexdigest()


def _reference(args, bench, count, rank):
    base = args.output_root / args.dataset / "main"
    training = bench.split == "train"
    if training:
        source = base / f"cache/sr_lka/layer-{FINAL_LAYER}/all"
        cfg = read_json(source / "config.json")
        if (cfg["kind"] != "sr_lka_raw" or cfg["layer"] != FINAL_LAYER or cfg["batch_size"] < 1
                or (rank == 0 and cfg["inputs"] != inputs_signature(args, bench))):
            raise ValueError("Layer-28 training cache does not match the full training inputs")
        width, weights = cfg["batch_size"], cfg["base_model"]
        batches = _ranges(len(bench.queries), width)
        directory = source / "raw/queries"
    else:
        source = base / "analysis/sr_lka/math-val-features"
        cfg, replay = read_json(source / "config.json"), read_json(source / "replay.json")
        if (cfg["dataset"] != bench.dataset or cfg["split"] != "val" or cfg["layer"] != FINAL_LAYER
                or cfg["batch_size"] != FILE_ROWS or cfg["scope_sha256"] != scope_signature(bench)
                or replay["config_sha256"] != digest_file(source / "config.json") or replay["parity"] == "metric_mismatch"):
            raise ValueError("Validation native reference or original query scope is incompatible")
        if rank == 0:
            index = replace(bench, galleries=bench.index_galleries or bench.galleries)
            if gallery_inputs(index, args.data_root) != cfg["gallery"]["images"]:
                raise ValueError("Validation images differ from the verified native reference")
        width, weights = FILE_ROWS, cfg["gallery"]["base_model"]
        batches = list(shards(len(bench.queries), width))
        directory = source / "queries"
    if rank == 0 and model_signature(args.model_path) != weights:
        raise ValueError("The model files differ from those used for the native layer-28 reference")
    batches = [(a, b) for a, b in batches if a < count]
    vectors, counts = [], []
    for a, b in tqdm(batches, desc="Read native references", disable=rank != 0):
        gold = _read(shard_file(directory, a, b, "pt"))
        q0 = gold["q0"]
        lengths = gold["text_offsets"].diff() if training else gold["text_counts"]
        if (gold["ids"] != [row.key for row in bench.queries[a:b]] or q0.dtype != torch.float32
                or q0.shape != (b-a, 2048) or lengths.shape != (b-a,) or lengths.dtype != torch.long
                or lengths.lt(0).any() or not q0.isfinite().all()):
            raise ValueError(f"Invalid layer-28 native reference in {directory}, rows {a} to {b}")
        n = min(b, count) - a
        # Copy only the small reference arrays, releasing the training HS memory map.
        vectors.append(q0[:n].clone())
        counts.append(lengths[:n].clone())
    return batches, torch.cat(vectors), torch.cat(counts), width, digest_file(source / "config.json"), weights


def _estimate(counts, hidden):
    # Include offsets, archive headers and filesystem allocation overhead in each 8-row file.
    return 2 * hidden * (len(counts) + int(counts.sum())) + 8 * (len(counts) + 1) + 8192


def _space(dest, need, reserve):
    free = shutil.disk_usage(dest).free
    if free < need + reserve:
        raise OSError(f"Insufficient disk space in {dest}: {free/2**30:.2f} GiB free, "
                      f"{need/2**30:.2f} GiB pending, {reserve/2**30:.2f} GiB reserved")
    return free


def _check(part, keys, hidden):
    terminal, tokens, offsets = part["terminal"], part["tokens"], part["offsets"]
    if (part["ids"] != keys or terminal.dtype != torch.bfloat16 or terminal.shape != (len(keys), hidden)
            or tokens.dtype != torch.bfloat16 or tokens.ndim != 2 or tokens.shape[1] != hidden
            or offsets.dtype != torch.long or offsets.shape != (len(keys)+1,) or offsets[0] != 0
            or offsets[-1] != len(tokens) or offsets.diff().lt(0).any()
            or not terminal.isfinite().all() or not tokens.isfinite().all()):
        raise ValueError(f"Invalid intermediate edit states or offsets for {keys[:2]}")


def load_layer_edits(output_root, dataset, split, layer, bench, limit=0):
    """Return full-split-prefix IDs, raw BF16 terminals, FP32 edit means, and verified metadata."""
    if (split not in ("train", "val") or bench.dataset != dataset or bench.split != split
            or len(bench.queries) != bench.total_queries or limit < 0):
        raise ValueError("Supply the complete matching benchmark; limit selects a prefix in its original order")
    dest = cache_directory(output_root, dataset, split, layer, limit)
    cfg, status = read_json(dest / "config.json"), read_json(dest / "verified.json")
    n = min(limit or bench.total_queries, bench.total_queries)
    if ((cfg["dataset"], cfg["split"], cfg["layer"], cfg["limit"]) != (dataset, split, layer, limit)
            or cfg["full_scope_sha256"] != scope_signature(bench) or status["queries"] != n
            or status["config_sha256"] != digest_file(dest / "config.json")):
        raise ValueError(f"Incompatible intermediate edit cache: {dest}")
    keys = [row.key for row in bench.queries[:n]]
    terminal = torch.empty((n, cfg["hidden"]), dtype=torch.bfloat16)
    means = torch.zeros((n, cfg["hidden"]), dtype=torch.float32)
    for a, b in shards(n, FILE_ROWS):
        path = shard_file(dest / "queries", a, b, "pt")
        if status["shards_sha256"][path.name] != digest_file(path):
            raise ValueError(f"Intermediate edit file was changed: {path}")
        part = _read(path)
        _check(part, keys[a:b], cfg["hidden"])
        terminal[a:b].copy_(part["terminal"])
        offsets = part["offsets"].tolist()
        for i, (start, end) in enumerate(zip(offsets, offsets[1:]), a):
            if start < end:
                means[i] = part["tokens"][start:end].mean(0, dtype=torch.float32)
    return keys, terminal, means, {**cfg, **status}


@torch.inference_mode()
def build(args, rank, world, device):
    bench = load_split(args.data_root, args.dataset, args.split)
    count = min(args.limit or bench.total_queries, bench.total_queries)
    keys = [row.key for row in bench.queries[:count]]
    batches, native, counts, width, source_hash, weights = _reference(args, bench, count, rank)
    hidden = native.size(1)
    dest = cache_directory(args.output_root, args.dataset, args.split, args.layer, args.limit)
    reserve = math.ceil(args.reserve_gib * 2**30)
    config = dict(dataset=args.dataset, split=args.split, layer=args.layer, limit=args.limit,
                  hidden=hidden, full_scope_sha256=scope_signature(bench), file_rows=FILE_ROWS,
                  native_batch_size=width, native_source_sha256=source_hash, base_model=weights,
                  native_q0_sha256=_hash(native), native_counts_sha256=_hash(counts),
                  tap="input to next decoder block, before final RMSNorm", torch=str(torch.__version__),
                  source={**package_sources("cache_layer_edits.py", "encoder.py", "cache.py"),
                          "model.py": digest_file(Path(__file__).resolve().parents[1] / "model.py")})
    by_block = {}
    for a, b in batches:
        by_block.setdefault(a // BLOCK, []).append((a, b))
    with stage_directory(dest, config, args.clean, rank):
        config_sha = digest_file(dest / "config.json")
        if rank == 0:
            estimates = [_estimate(counts[a:b], hidden) for a, b in shards(count, FILE_ROWS)
                         if not shard_file(dest / "queries", a, b, "pt").is_file()]
            need = sum(estimates)
            free = _space(dest, need, reserve) if need else shutil.disk_usage(dest).free
            print(f"{args.dataset}/{args.split}: {count} rows, {int(counts.sum())} edit tokens, "
                  f"native batch={width}, pending={need/2**30:.3f} GiB, free={free/2**30:.2f} GiB", flush=True)
        synchronize()
        model = None
        for begin, end in tqdm(list(shards(count, BLOCK, rank, world)), disable=rank != 0, desc="Cache layer edits"):
            ranges = [(a, min(a+FILE_ROWS, end)) for a in range(begin, end, FILE_ROWS)]
            missing = [(a, b) for a, b in ranges
                       if not shard_file(dest / "queries", a, b, "pt").is_file()]
            if not missing:
                continue
            if model is None:
                model = FrozenReadout(args.model_path, args.layer).to(device).eval()
                if model.depth != FINAL_LAYER or not 1 <= args.layer < model.depth:
                    raise ValueError("Expected an intermediate readout of the frozen 28-block language backbone")
            terminals, edits, matched = {}, {}, {}
            for a, b in by_block[begin // BLOCK]:
                if not any(a < stop and start < b for start, stop in missing):
                    continue
                # A limited run still uses the complete original native microbatch, including its padding context.
                rows = bench.queries[a:b]
                feat = model.read_features([bench.image_paths[q.reference] for q in rows], [q.caption for q in rows])
                n = min(b, count) - a
                current, mask = feat["q0"][:n].cpu(), feat["text_mask"][:n]
                lengths = mask.sum(1).cpu()
                if not torch.equal(lengths, counts[a:a+n]) or not torch.equal(current, native[a:a+n]):
                    bad = (current != native[a:a+n]).any(1) | (lengths != counts[a:a+n])
                    first = bad.nonzero(as_tuple=True)[0][0].item()
                    error = (current[first] - native[a+first]).abs().max().item()
                    raise ValueError(f"Layer-28 parity failed for {keys[a+first]}: max |q0 error|={error}, "
                                     f"edit tokens {int(lengths[first])} vs {int(counts[a+first])}, native batch {a}:{b}")
                if feat["terminal"].dtype != torch.bfloat16 or feat["text"].dtype != torch.bfloat16:
                    raise ValueError("Expected native BF16 language hidden states")
                terminal = feat["terminal"][:n].cpu()
                packed = feat["text"][:n][mask].cpu().split(lengths.tolist())
                for i in range(n):
                    terminals[a+i], edits[a+i], matched[a+i] = terminal[i], packed[i], current[i]
            for a, b in missing:
                lengths = counts[a:b]
                part = dict(ids=keys[a:b], terminal=torch.stack([terminals[i] for i in range(a, b)]),
                            tokens=torch.cat([edits[i] for i in range(a, b)]),
                            offsets=torch.cat((lengths.new_zeros(1), lengths.cumsum(0))),
                            q0_sha256=_hash(torch.stack([matched[i] for i in range(a, b)])), config_sha256=config_sha)
                _check(part, keys[a:b], hidden)
                _space(dest, _estimate(lengths, hidden), reserve)
                save_tensor(shard_file(dest / "queries", a, b, "pt"), part)
        synchronize()
        if rank == 0:
            old = read_json(dest / "verified.json") if (dest / "verified.json").is_file() else None
            hashes = {}
            for a, b in tqdm(list(shards(count, FILE_ROWS)), desc="Verify ordered states and native parity"):
                path = shard_file(dest / "queries", a, b, "pt")
                part = _read(path)
                _check(part, keys[a:b], hidden)
                hashes[path.name] = digest_file(path)
                if (part["config_sha256"] != config_sha or part["q0_sha256"] != _hash(native[a:b])
                        or not torch.equal(part["offsets"].diff(), counts[a:b])
                        or (old is not None and old["shards_sha256"][path.name] != hashes[path.name])):
                    raise ValueError(f"Intermediate states, native parity or published digest changed in {path}")
            write_json(dest / "verified.json", dict(queries=count, tokens=int(counts.sum()),
                       empty_edit_queries=int(counts.eq(0).sum()), q0_and_counts_exact_rows=count,
                       config_sha256=config_sha, shards_sha256=hashes))
            print(f"Verified exact layer-28 q0 and edit lengths for {count} rows: {dest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["cirr", "fashioniq"], required=True)
    parser.add_argument("--split", choices=["train", "val"], required=True)
    parser.add_argument("--layer", type=int, default=14)
    parser.add_argument("--limit", type=int, default=0, help="Prefix of the complete original query order")
    parser.add_argument("--reserve-gib", type=float, default=.25, help="Free disk space to retain while writing")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.layer < FINAL_LAYER or args.limit < 0 or not math.isfinite(args.reserve_gib) or args.reserve_gib < 0:
        parser.error("Expected an intermediate (1-based) block, nonnegative limit and finite nonnegative disk reserve")
    with distributed() as runtime:
        build(args, *runtime)
