"""Packed training HS, native image embeddings and query-specific SR-LKA bases."""

import bisect
import errno
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil

import torch
import torch.distributed as dist
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from gallery_cache import shard_file, shards
from runtime import atomic_file, experiment_dir, read_json, save_tensor, stage_directory
from sr_lka.encoder import FrozenReadout
from sr_lka.model import reference_basis


BLOCK = 32
# These four files produced the verified original-HS layout in commit 61daa83.
LEGACY_SOURCE = {
    "model.py": "371139e8c3860b094b99900c3a61fcd8053714ff8de8cb136c14185b9f7220d3",
    "data.py": "55db90bcb093b11a8cf39e330637c5e3bb8054603508ae3f795bcfe8ea7bdd9b",
    "semantic_encoder.py": "a79007b18a409647a579711597410822a33074722758036093471cc4c0e1fb58",
    "semantic_cache.py": "49731f296d1ede06ce1a6d8d3b91d495f74291313861e6c65e7e9b5f3862564e",
}


def _ranges(count, batch_size):
    # Keep the old 32-row shard boundaries, even for microbatches that do not divide 32.
    return [(i, min(i + batch_size, end)) for start, end in shards(count, BLOCK)
            for i in range(start, end, batch_size)]


def _legacy_width(archive, config, layer):
    manifest = read_json(archive / "config.json")
    expected = {key: config[key] for key in ("inputs", "base_model", "packages", "torch", "seed")}
    expected.update(cache_format="raw-and-projected", source=LEGACY_SOURCE, layer=layer, shard_width=BLOCK)
    different = [key for key, value in expected.items() if manifest.get(key) != value]
    if different or not (archive / "raw").is_dir():
        raise ValueError(f"Incompatible 61daa83 raw cache {archive}; mismatched fields: {different}")
    width = int(manifest["batch_size"])
    if width <= 0:
        raise ValueError(f"Invalid raw cache batch size in {archive}")
    return width


def _read(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def _validate(raw, ids, hidden, kind):
    n = len(ids)
    if raw["ids"] != ids:
        raise ValueError(f"Raw {kind} rows do not match the requested train split: {ids[:2]}")
    for key, dtype in (("terminal", torch.bfloat16), ("q0", torch.float32)):
        if raw[key].shape != (n, hidden) or raw[key].dtype != dtype:
            raise ValueError(f"Invalid {kind} {key} for {ids[:2]}")
    for key in (("visual", "text") if kind == "queries" else ("visual",)):
        tokens, offsets = raw[key], raw[key + "_offsets"]
        if (tokens.dtype != torch.bfloat16 or tokens.ndim != 2 or tokens.shape[1] != hidden
                or offsets.shape != (n + 1,) or offsets.dtype != torch.int64 or offsets[0] != 0
                or offsets[-1] != len(tokens) or (offsets.diff() < (1 if key == "visual" else 0)).any()):
            raise ValueError(f"Invalid packed {kind} {key} for {ids[:2]}")


def _import_shard(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, dest)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        # A user may supply a second mounted volume. Publish its copy atomically.
        with source.open("rb") as src, atomic_file(dest, "wb") as out:
            shutil.copyfileobj(src, out, length=8 << 20)


def _summarize_images(raw, path):
    bounds = raw["visual_offsets"].tolist()
    means = torch.stack([raw["visual"][a:b].mean(0, dtype=torch.float32)
                         for a, b in zip(bounds, bounds[1:])])
    if not torch.isfinite(means).all() or not torch.isfinite(raw["q0"]).all():
        raise ValueError(f"Non-finite training-image statistics for {raw['ids'][:2]}")
    save_tensor(path, {"ids": raw["ids"], "mean": means, "embedding": raw["q0"]})


class FeatureStore:
    def __init__(self, directory, image_names, query_names, batch_size, hidden_size, lease, ridge, source):
        self.directory = directory
        self.image_names = image_names
        self.query_names = query_names
        self.hidden_size = hidden_size
        self._lease = lease
        self._ridge = ridge
        self._model_source = source
        self._images = _ranges(len(image_names), batch_size)
        self._queries = _ranges(len(query_names), batch_size)
        self._starts = [start for start, _ in self._queries]
        self._read = lru_cache(maxsize=24)(_read)
        self._basis_dir = None

    def _query(self, index):
        start, end = self._queries[bisect.bisect_right(self._starts, index) - 1]
        return self._read(shard_file(self.directory / "raw/queries", start, end, "pt")), index - start

    @staticmethod
    def _tokens(shard, pos, field):
        start, end = shard[field + "_offsets"][pos:pos + 2].tolist()
        return shard[field][start:end]

    def image_tables(self):
        """Independent train images only, in the public image_names order."""
        shape = (len(self.image_names), self.hidden_size)
        means, embeddings = torch.empty(shape), torch.empty(shape)
        for a, b in self._images:
            part = _read(shard_file(self.directory / "image_summaries", a, b, "pt"))
            if part["ids"] != self.image_names[a:b]:
                raise ValueError("Image summaries disagree with the training image order")
            means[a:b].copy_(part["mean"])
            embeddings[a:b].copy_(part["embedding"])
        return means, embeddings

    def query_embeddings(self):
        embedding = torch.empty((len(self.query_names), self.hidden_size))
        for a, b in self._queries:
            part = _read(shard_file(self.directory / "raw/queries", a, b, "pt"))
            embedding[a:b].copy_(part["q0"])
        return embedding

    def batch(self, indices, device):
        indices = [int(i) for i in indices]
        rows = [self._query(i) for i in indices]
        result = {k: torch.stack([s[k][i] for s, i in rows]).to(device) for k in ("q0", "terminal")}
        for key in ("visual", "text"):
            seq = [self._tokens(s, i, key).to(device) for s, i in rows]
            lengths = torch.tensor([len(t) for t in seq], device=device)
            result[key] = pad_sequence(seq, batch_first=True)
            result[key + "_mask"] = torch.arange(result[key].size(1), device=device)[None, :] < lengths[:, None]
        if self._basis_dir is not None:
            bases = []
            for i in indices:
                start = i // BLOCK * BLOCK
                part = self._read(shard_file(self._basis_dir, start, min(start + BLOCK, len(self.query_names)), "pt"))
                bases.append(part["basis"][i - start])
            result["basis"] = torch.stack(bases).to(device)
        return result

    @torch.inference_mode()
    def prepare_bases(self, calibration, basis_rank, rank, world, device):
        # Each basis uses the visual prefix of this actual query, including its tokenization.
        directory = self.directory / "bases" / f"ridge-{self._ridge:g}-rank-{basis_rank}"
        identity = {}
        if rank == 0:
            digest = hashlib.sha256(calibration.detach().cpu().float().contiguous().numpy()).hexdigest()
            identity = {"calibration": digest, "rank": basis_rank, "source": self._model_source}
        with stage_directory(directory, identity, False, rank):
            W = calibration.to(device)
            local = list(shards(len(self.query_names), BLOCK, rank, world))
            for a, b in tqdm(local, desc="Reference bases (rank 0 share)", disable=rank != 0):
                path = shard_file(directory, a, b, "pt")
                if not path.is_file():
                    bases = []
                    for i in range(a, b):
                        row, pos = self._query(i)
                        visual = self._tokens(row, pos, "visual").to(device)
                        bases.append(reference_basis(visual, W, basis_rank).cpu())
                    save_tensor(path, {"ids": self.query_names[a:b], "basis": torch.stack(bases)})
                elif self._read(path)["ids"] != self.query_names[a:b]:
                    raise ValueError(f"Basis shard query order mismatch: {path}")
        self._basis_dir = directory

    def close(self):
        self._read.cache_clear()
        if self._lease is not None:
            self._lease.close()


def prepare_features(args, bench, config, rank, world, device):
    import fcntl

    if bench.split != "train" or any(q.target is None for q in bench.queries):
        raise ValueError("SR-LKA caches require labeled training triplets")
    if args.cache_batch_size < 1:
        raise ValueError("--cache-batch-size must be positive")
    scope = f"first-{args.limit}" if args.limit else "all"
    directory = experiment_dir(args) / "cache/sr_lka" / f"layer-{args.layer}" / scope
    hidden = read_json(args.model_path / "config.json")["text_config"]["hidden_size"]
    setup = [None, None]
    identity = {}
    lease = None
    legacy_lease = None
    if rank == 0:
        archive = args.raw_cache
        if archive is None:
            old = (experiment_dir(args) / "cache/semantic_features/raw-and-projected" /
                   f"layer-{args.layer}-dim-256" / scope)
            archive = old if old.exists() else None
        legacy_width = None
        if archive is not None:
            archive = Path(archive)
            # The 61daa83 writer acquires this same lock exclusively during --clean-cache.
            legacy_lease = (archive.parent / f".{archive.name}.readers.lock").open("a")
            fcntl.flock(legacy_lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
            legacy_width = _legacy_width(archive, config, args.layer)
        directory.parent.mkdir(parents=True, exist_ok=True)
        lease = (directory.parent / f".{scope}.readers.lock").open("a")
        kind = fcntl.LOCK_EX if args.clean_cache else fcntl.LOCK_SH
        fcntl.flock(lease, kind | fcntl.LOCK_NB)
        manifest = directory / "config.json"
        width = legacy_width or args.cache_batch_size
        if manifest.exists() and not args.clean_cache:
            width = read_json(manifest)["batch_size"]
            if legacy_width is not None and width != legacy_width:
                raise ValueError("Supplied raw cache shard boundaries differ from the current cache")
        setup = [str(archive) if archive is not None else None, width]
        identity = {k: config[k] for k in ("inputs", "base_model", "packages", "torch", "seed")}
        identity.update(kind="sr_lka_raw", layer=args.layer, batch_size=width, hidden_size=hidden,
                        source={k: config["source"][k] for k in (
                            "data.py", "model.py", "sr_lka/encoder.py", "sr_lka/cache.py")})
    if world > 1:
        dist.broadcast_object_list(setup, src=0)
    legacy, width = setup
    image_names = list(dict.fromkeys(name for q in bench.queries for name in (q.reference, q.target)))
    query_names = [q.key for q in bench.queries]
    with stage_directory(directory, identity, args.clean_cache, rank):
        encoder = None
        for kind, names in (("images", image_names), ("queries", query_names)):
            local = _ranges(len(names), width)[rank::world]
            counts = [0, 0, 0]
            for a, b in tqdm(local, desc=f"Train {kind} (rank 0 share)", disable=rank != 0):
                path = shard_file(directory / "raw" / kind, a, b, "pt")
                summary = shard_file(directory / "image_summaries", a, b, "pt")
                raw = None
                if path.is_file():
                    counts[0] += b - a
                else:
                    source = shard_file(Path(legacy) / "raw" / kind, a, b, "pt") if legacy else None
                    if source is not None and source.is_file():
                        raw = _read(source)
                        _validate(raw, names[a:b], hidden, kind)
                        _import_shard(source, path)
                        counts[1] += b - a
                    else:
                        if encoder is None:
                            encoder = FrozenReadout(args.model_path, args.layer).to(device).eval()
                        img = names[a:b] if kind == "images" else [q.reference for q in bench.queries[a:b]]
                        edits = None if kind == "images" else [q.caption for q in bench.queries[a:b]]
                        raw = encoder.raw_features([bench.image_paths[n] for n in img], edits)
                        raw["ids"] = names[a:b]
                        _validate(raw, names[a:b], hidden, kind)
                        save_tensor(path, raw)
                        counts[2] += b - a
                if raw is None:
                    raw = _read(path)
                    _validate(raw, names[a:b], hidden, kind)
                if kind == "images" and not summary.is_file():
                    _summarize_images(raw, summary)
            counts = torch.tensor(counts, device=device)
            if world > 1:
                dist.all_reduce(counts)
            if rank == 0:
                warm, imported, encoded = counts.tolist()
                print(f"{kind} | cached={warm} imported={imported} encoded={encoded} | {directory}", flush=True)
        if encoder is not None:
            del encoder
            torch.cuda.empty_cache()
    if lease is not None and args.clean_cache:
        fcntl.flock(lease, fcntl.LOCK_SH)
    if legacy_lease is not None:
        legacy_lease.close()
    return FeatureStore(directory, image_names, query_names, width, hidden, lease, args.ridge,
                        config["source"]["sr_lka/model.py"] if rank == 0 else None)
