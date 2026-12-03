"""Pack every valid layer-28 edit token, preserving the original train/validation query order."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch
from tqdm import tqdm

from data import load_split
from gallery_cache import gallery_inputs, shard_file, shards
from metrics import scope_signature
from runtime import (digest_file, distributed, inputs_signature, model_signature, read_json,
                     save_tensor, stage_directory, synchronize, write_json)
from sr_lka.cache import _ranges
from sr_lka.encoder import FrozenReadout
from sr_lka.math_val_cache import BATCH, LAYER, _control
from sr_lka.provenance import package_sources


def _dest(root, dataset, split):
    return Path(root) / dataset / f"main/cache/math-edit-tokens/layer-{LAYER}" / split


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def load_packed_tokens(output_root, dataset, split, bench):
    """Read the verified packed BF16 tensor and its query-aligned int64 segment boundaries."""
    dest = _dest(output_root, dataset, split)
    status = read_json(dest / "verified.json")
    config = read_json(dest / "config.json")
    if (split not in ("train", "val") or bench.split != split or bench.dataset != dataset
            or len(bench.queries) != bench.total_queries or config["scope_sha256"] != scope_signature(bench)
            or status["config_sha256"] != digest_file(dest / "config.json")
            or status["packed_sha256"] != digest_file(dest / "packed.pt")):
        raise ValueError(f"Token cache identity mismatch: {dest}")
    data = _load(dest / "packed.pt")
    offsets, tokens = data["offsets"], data["tokens"]
    if (data["ids"] != [q.key for q in bench.queries] or tokens.dtype != torch.bfloat16
            or tokens.shape != (status["tokens"], status["hidden"]) or offsets.dtype != torch.long
            or offsets.shape != (len(bench.queries) + 1,) or offsets[0] != 0
            or offsets[-1] != len(tokens) or offsets.diff().lt(0).any()):
        raise ValueError(f"Invalid packed tokens or query order in {dest}")
    return data


def _check(part, ids, hidden, gold=None):
    offsets, tokens, query = part["text_offsets"], part["text"], part["q0"]
    if (part["ids"] != ids or tokens.dtype != torch.bfloat16 or tokens.ndim != 2 or tokens.size(1) != hidden
            or offsets.shape != (len(ids) + 1,) or offsets.dtype != torch.long or offsets[0] != 0
            or offsets[-1] != len(tokens) or offsets.diff().lt(0).any()
            or query.dtype != torch.float32 or query.shape != (len(ids), hidden)
            or not tokens.isfinite().all() or not query.isfinite().all()):
        raise ValueError(f"Invalid layer-28 raw token batch for {ids}")
    if gold is not None:
        means = torch.zeros_like(query)
        bounds = offsets.tolist()
        for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
            if a < b:
                means[i] = tokens[a:b].mean(0, dtype=torch.float32)
        if (not torch.equal(query, gold["q0"]) or not torch.equal(means, gold["text"])
                or ("text_counts" in gold and not torch.equal(offsets.diff(), gold["text_counts"]))):
            qerr = (query - gold["q0"]).abs().max().item()
            terr = (means - gold["text"]).abs().max().item()
            raise ValueError(f"Token parity mismatch for {ids}: max native query error {qerr}, max edit mean error {terr}")


@torch.inference_mode()
def _val_shards(args, bench, source, dest, rank, world, device):
    pending = [(a, b) for a, b in shards(len(bench.queries), BATCH, rank, world)
               if not shard_file(dest / "queries", a, b, "pt").is_file()]
    model = None
    for a, b in tqdm(pending, desc="Extract validation edit tokens", disable=rank != 0):
        rows = bench.queries[a:b]
        ids = [q.key for q in rows]
        gold = _load(shard_file(source / "queries", a, b, "pt"))
        if gold["ids"] != ids:
            raise ValueError(f"Validation mean cache has different queries at {a}")
        previous_raw = shard_file(source / "raw/queries", a, b, "pt")
        if previous_raw.is_file():
            raw = _load(previous_raw)
            part = {key: raw[key] for key in ("ids", "q0", "text", "text_offsets")}
        else:
            if model is None:
                model = FrozenReadout(args.model_path, LAYER).to(device).eval()
            feat = model.read_features([bench.image_paths[q.reference] for q in rows], [q.caption for q in rows])
            mask = feat["text_mask"]
            counts = mask.sum(1).cpu()
            part = dict(ids=ids, q0=feat["q0"].cpu(), text=feat["text"][mask].cpu(),
                        text_offsets=torch.cat((counts.new_zeros(1), counts.cumsum(0))))
        _check(part, ids, gold["text"].shape[1], gold)
        save_tensor(shard_file(dest / "queries", a, b, "pt"), part)


def _assemble(bench, batches, queries_dir, source, dest, hidden, train_gold):
    ids = [q.key for q in bench.queries]
    pieces, counts = [], []
    for a, b in tqdm(batches, desc=f"Verify and pack {bench.split} edit tokens"):
        part = _load(shard_file(queries_dir, a, b, "pt"))
        if bench.split == "val":
            gold = _load(shard_file(source / "queries", a, b, "pt"))
            if gold["ids"] != ids[a:b]:
                raise ValueError(f"Validation query IDs changed at {a}")
        elif train_gold is not None:
            gold = dict(q0=train_gold["q"][a:b], text=train_gold["text"][a:b])
        else:
            gold = None
        _check(part, ids[a:b], hidden, gold)
        # Clone only the text storage; release the much larger mmap for train visual states.
        pieces.append(part["text"].clone())
        counts.append(part["text_offsets"].diff())
    counts = torch.cat(counts)
    packed = dict(ids=ids, tokens=torch.cat(pieces), offsets=torch.cat((counts.new_zeros(1), counts.cumsum(0))))
    save_tensor(dest / "packed.pt", packed)
    status = dict(queries=len(ids), tokens=len(packed["tokens"]), hidden=hidden,
                  empty_edit_query_ids=[ids[i] for i in (counts == 0).nonzero().flatten().tolist()],
                  q0_and_text_means_exactly_replayed=bench.split == "val" or train_gold is not None,
                  source="existing_train_raw" if bench.split == "train" else "validated_val_readout",
                  packed_sha256=digest_file(dest / "packed.pt"), config_sha256=digest_file(dest / "config.json"))
    write_json(dest / "verified.json", status)
    print(f'{bench.dataset}/{bench.split} | {len(ids)} queries | {status["tokens"]} BF16 edit tokens | {dest}', flush=True)


def build(args, split, rank, world, device):
    bench = load_split(args.data_root, args.dataset, split)
    base = args.output_root / args.dataset / "main"
    dest = _dest(args.output_root, args.dataset, split)
    scope = scope_signature(bench)
    train_gold = None
    if split == "train":
        source = base / f"cache/sr_lka/layer-{LAYER}/all"
        manifest = read_json(source / "config.json")
        if (manifest["kind"] != "sr_lka_raw" or manifest["layer"] != LAYER
                or (rank == 0 and manifest["inputs"] != inputs_signature(args, bench))):
            raise ValueError("Training HS identity differs from the full training split")
        hidden = manifest["hidden_size"]
        batches = _ranges(len(bench.queries), manifest["batch_size"])
        queries_dir = source / "raw/queries"
        pooled = base / "cache/math-head/layer28-train-means.pt"
        if rank == 0 and pooled.is_file():
            train_gold = _load(pooled)
            if train_gold["identity"]["scope"] != scope or train_gold["identity"]["raw_config"] != digest_file(source / "config.json"):
                raise ValueError("Pooled train readout is from another raw cache")
    else:
        source = base / "analysis/sr_lka/math-val-features"
        manifest, replay = read_json(source / "config.json"), read_json(source / "replay.json")
        control, control_scope = _control(args.output_root, bench)
        if (manifest["layer"] != LAYER or manifest["batch_size"] != BATCH or manifest["gallery"] != control["gallery"]
                or manifest["scope_sha256"] != scope or control_scope != scope or replay["parity"] == "metric_mismatch"
                or replay["config_sha256"] != digest_file(source / "config.json")):
            raise ValueError("Validation mean cache or independent native replay is incompatible")
        if rank == 0:
            index = replace(bench, galleries=bench.index_galleries or bench.galleries)
            if (model_signature(args.model_path) != manifest["gallery"]["base_model"]
                    or gallery_inputs(index, args.data_root) != manifest["gallery"]["images"]):
                raise ValueError("Validation image or model identity differs from the cached readout")
        batches = list(shards(len(bench.queries), BATCH))
        hidden = _load(shard_file(source / "queries", *batches[0], "pt"))["q0"].size(1)
        queries_dir = dest / "queries"
    config = dict(dataset=args.dataset, split=split, scope_sha256=scope, layer=LAYER,
                  source_manifest=digest_file(source / "config.json"), hidden=hidden,
                  code=package_sources("math_token_cache.py", "encoder.py"))
    with stage_directory(dest, config, args.clean, rank):
        if (dest / "verified.json").is_file():
            load_packed_tokens(args.output_root, args.dataset, split, bench)
        else:
            if split == "val":
                _val_shards(args, bench, source, dest, rank, world, device)
            synchronize()
            if rank == 0:
                _assemble(bench, batches, queries_dir, source, dest, hidden, train_gold)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["cirr", "fashioniq"], required=True)
    parser.add_argument("--split", choices=["train", "val", "both"], default="both")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    with distributed() as runtime:
        for split in (("train", "val") if args.split == "both" else (args.split,)):
            build(args, split, *runtime)
