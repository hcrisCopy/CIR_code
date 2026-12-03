"""Frozen training inputs for the aligned-token head. All rows come from the training split."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch
from tqdm import tqdm

from gallery_cache import shard_file, shards
from metrics import scope_signature
from runtime import digest_file, read_json, save_tensor, stage_directory, synchronize
from sr_lka.encoder import FrozenReadout
from sr_lka.visual_cache import edit_directions, visual_responses


def load_tensor(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


@dataclass
class Features:
    query: torch.Tensor
    images: torch.Tensor
    late: torch.Tensor
    early: torch.Tensor
    offsets: torch.Tensor
    directions: torch.Tensor | None = None
    responses: torch.Tensor | None = None

    def batch(self, rows):
        starts = self.offsets[rows, None]
        lengths = self.offsets[rows + 1] - self.offsets[rows]
        width = max(1, int(lengths.max())) if len(rows) else 1
        pos = torch.arange(width, device=rows.device)[None, :]
        valid = pos < lengths[:, None]
        if not len(self.late):
            empty = self.late.new_zeros((len(rows), width, self.late.size(1)))
            return empty, empty, valid
        idx = (starts + pos).clamp_max(len(self.late) - 1)
        return self.late[idx], self.early[idx], valid

    def on(self, device):
        return Features(*(tensor.to(device) if tensor is not None else None for tensor in
                          (self.query, self.images, self.late, self.early, self.offsets,
                           self.directions, self.responses)))


def image_names(rows):
    return list(dict.fromkeys(name for query in rows for name in (query.reference, query.target)))


def _verify(features, rows, names):
    q, images, late, early, offsets = (features.query, features.images, features.late,
                                        features.early, features.offsets)
    if (q.ndim != 2 or q.shape[0] != len(rows) or images.shape != (len(names), q.shape[1])
            or q.dtype != torch.float32 or images.dtype != torch.float32
            or offsets.dtype != torch.long or offsets.shape != (len(rows) + 1,)
            or offsets[0] != 0 or offsets[-1] != len(late) or offsets.diff().lt(0).any()
            or late.shape != (len(late), q.shape[1]) or late.shape != early.shape
            or late.dtype != torch.bfloat16 or early.dtype != torch.bfloat16):
        raise ValueError("Frozen features disagree on training rows, token offsets, or hidden dimension")
    for matrix in (q, images, late, early):
        if not all(chunk.isfinite().all() for chunk in matrix.split(8192)):
            raise ValueError("Nonfinite frozen training features")
    if q.norm(dim=1).eq(0).any() or images.norm(dim=1).eq(0).any():
        raise ValueError("Empty Base retrieval vector in frozen training features")
    return features


def _legacy(base, bench, names, inputs, signature, rank):
    raw = base / "sr_lka/layer-28/all/config.json"
    pooled = base / "math-head/layer28-train-means.pt"
    last = base / "math-edit-tokens/layer-28/train"
    middle = base / "layer-edits/layer-14/train/all"
    if not all(p.is_file() for p in (raw, pooled, last / "verified.json", middle / "verified.json")):
        return None
    native = read_json(raw)
    if native["inputs"] != inputs or native["base_model"] != signature:
        return None
    late_cfg, early_cfg = (read_json(folder / "config.json") for folder in (last, middle))
    late_ok, early_ok = (read_json(folder / "verified.json") for folder in (last, middle))
    scope = scope_signature(bench)
    raw_sha = digest_file(raw)
    if (native["kind"] != "sr_lka_raw" or native["layer"] != 28 or late_cfg["scope_sha256"] != scope
            or late_cfg["source_manifest"] != raw_sha or early_cfg["native_source_sha256"] != raw_sha
            or early_cfg["full_scope_sha256"] != scope or early_cfg["base_model"] != signature
            or (early_cfg["dataset"], early_cfg["split"], early_cfg["layer"], early_cfg["limit"])
            != (bench.dataset, "train", 14, 0)
            or late_ok["config_sha256"] != digest_file(last / "config.json")
            or early_ok["config_sha256"] != digest_file(middle / "config.json")
            or late_ok["packed_sha256"] != digest_file(last / "packed.pt")):
        raise ValueError("Archived hidden states disagree with the Base model or training inputs")
    native_vectors = load_tensor(pooled)
    packed = load_tensor(last / "packed.pt")
    q, images = native_vectors["q"], native_vectors["images"]
    late, offsets = packed["tokens"], packed["offsets"]
    ids = [row.key for row in bench.queries]
    if (native_vectors["identity"]["scope"] != scope or native_vectors["identity"]["raw_config"] != raw_sha
            or packed["ids"] != ids or early_ok["q0_and_counts_exact_rows"] != len(ids)
            or early_ok["tokens"] != len(late)
            or early_cfg["native_q0_sha256"] != hashlib.sha256(q.contiguous().numpy()).hexdigest()
            or early_cfg["native_counts_sha256"] != hashlib.sha256(offsets.diff().contiguous().numpy()).hexdigest()):
        raise ValueError("Archived query vectors and their edit-token positions disagree")
    early = torch.empty_like(late)
    for a, b in tqdm(shards(len(ids), early_cfg["file_rows"]), desc="Read aligned training tokens",
                     disable=rank != 0):
        file = shard_file(middle / "queries", a, b, "pt")
        if digest_file(file) != early_ok["shards_sha256"][file.name]:
            raise ValueError(f"Archived token shard changed: {file}")
        part = load_tensor(file)
        start, end = int(offsets[a]), int(offsets[b])
        if (part["ids"] != ids[a:b] or part["config_sha256"] != early_ok["config_sha256"]
                or part["tokens"].shape != (end - start, late.size(1))
                or part["tokens"].dtype != torch.bfloat16
                or not torch.equal(part["offsets"], offsets[a:b+1] - start)):
            raise ValueError(f"Archived token positions disagree: {file}")
        early[start:end].copy_(part["tokens"])
    return _verify(Features(q, images, late, early, offsets), bench.queries, names)


@torch.inference_mode()
def _extract(args, directory, bench, names, rank, world, device):
    model = None
    centers = None
    for kind, rows in (("queries", bench.queries), ("images", names)):
        if kind == "images" and getattr(args, "factors", None):
            # Each single-image pass produces native and local features together.
            synchronize()
            center_path = directory / "directions.pt"
            if rank == 0 and not center_path.is_file():
                tokens = []
                for a, b in shards(len(bench.queries), args.cache_batch_size):
                    part = load_tensor(shard_file(directory / "queries", a, b, "pt"))
                    if part["ids"] != [q.key for q in bench.queries[a:b]]:
                        raise ValueError(f"Training edit-token rows disagree at offset {a}")
                    tokens.append(part["late"].clone())
                directions = edit_directions(torch.cat(tokens), args.factors, device)
                save_tensor(center_path, directions.cpu())
                del tokens
            synchronize()
            centers = load_tensor(center_path).to(device)
        batches = shards(len(rows), args.cache_batch_size, rank, world)
        for a, b in tqdm(batches, desc=f"Cache train {kind}", disable=rank != 0):
            path = shard_file(directory / kind, a, b, "pt")
            if path.exists():
                continue
            if model is None:
                model = FrozenReadout(args.model_path, layer=14).to(device).eval()
                if model.depth != 28:
                    raise ValueError("This aligned-token head requires the 28-block Qwen Base backbone")
            batch = rows[a:b]
            if kind == "images":
                paths = [bench.image_paths[name] for name in batch]
                if centers is None:
                    vectors = model.encode_gallery(paths)
                else:
                    vectors, visual, mask = model.read_gallery_tokens(paths)
                data = dict(ids=batch, images=vectors.cpu())
                if centers is not None:
                    data["responses"] = visual_responses(visual, mask, centers).cpu()
            else:
                paths = [bench.image_paths[row.reference] for row in batch]
                q, late, early, mask = model.read_edit_layers(paths, [row.caption for row in batch])
                data = dict(ids=[row.key for row in batch], query=q.cpu(), lengths=mask.sum(1).cpu(),
                            late=late[mask].cpu(), early=early[mask].cpu())
            save_tensor(path, data)
    del model
    torch.cuda.empty_cache()
    synchronize()


def _collect(directory, bench, names, batch_size, factors):
    arrays = {key: [] for key in ("query", "images", "late", "early", "lengths")}
    image_keys = ("images", "responses") if factors else ("images",)
    if factors:
        arrays["responses"] = []
    for kind, ids, keys in (("queries", [row.key for row in bench.queries], ("query", "late", "early", "lengths")),
                            ("images", names, image_keys)):
        for a, b in shards(len(ids), batch_size):
            file = shard_file(directory / kind, a, b, "pt")
            # Clone off each memory map promptly; full training contains thousands of shards.
            part = load_tensor(file)
            if part["ids"] != ids[a:b]:
                raise ValueError(f"Training cache row identity changed: {file}")
            if kind == "queries" and (part["lengths"].shape != (b-a,) or part["lengths"].lt(0).any()
                                      or part["lengths"].sum() != len(part["late"])
                                      or part["late"].shape != part["early"].shape or len(part["query"]) != b-a):
                raise ValueError(f"Unaligned edit tokens in {file}")
            for key in keys:
                arrays[key].append(part[key].clone())
    lengths = torch.cat(arrays.pop("lengths"))
    offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
    tensors = {key: torch.cat(arrays.pop(key)) for key in list(arrays)}
    if factors:
        centers = load_tensor(directory / "directions.pt")
        responses = tensors["responses"]
        if (centers.shape != (factors, tensors["images"].size(1)) or responses.shape != (len(names), factors)
                or centers.dtype != torch.float32 or responses.dtype != torch.float32
                or not centers.isfinite().all() or not responses.isfinite().all()):
            raise ValueError("Invalid frozen training directions or image responses")
        tensors["directions"] = centers
    return _verify(Features(**tensors, offsets=offsets), bench.queries, names)


def training_features(args, bench, inputs, signature, rank, world, device):
    if bench.split != "train":
        raise ValueError("Feature extraction for fitting requires the training split")
    names = image_names(bench.queries)
    dataset_dir = args.output_root / args.dataset
    if not args.limit:
        archived = _legacy(dataset_dir / "main/cache", bench, names, inputs, signature, rank)
        if archived is not None:
            if rank == 0:
                print("Reusing verified aligned tokens and Base vectors from training.", flush=True)
            return names, archived.on(device)
    scope = f"first-{args.limit}" if args.limit else "all"
    root = Path(__file__).resolve().parents[1]
    config = dict(dataset=args.dataset, split="train", scope=scope_signature(bench), inputs=inputs,
                  base_model=signature, layers=[14, 28], batch_size=args.cache_batch_size,
                  source={name: digest_file(root / name) for name in ("model.py", "sr_lka/encoder.py")},
                  format=1)
    factors = getattr(args, "factors", None)
    if factors:
        config.update(factors=factors, visual_source=digest_file(root / "sr_lka/visual_cache.py"),
                      feature_source=digest_file(Path(__file__)))
    cache_key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    directory = dataset_dir / "cache/sr_lka/aligned_tokens/train" / scope / cache_key
    with stage_directory(directory, config, False, rank):
        _extract(args, directory, bench, names, rank, world, device)
        features = _collect(directory, bench, names, args.cache_batch_size, factors)
    return names, features.on(device)
