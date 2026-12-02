"""Resumable raw and projected train-token shards and bounded-memory adapter batches."""

from functools import lru_cache

import torch
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from gallery_cache import shard_file, shards
from runtime import experiment_dir, read_json, save_tensor, stage_directory, synchronize
from semantic_encoder import FrozenReadout, fixed_projection, project_readout


SHARD_WIDTH = 32


def _pack_tokens(tokens):
    lengths = torch.tensor([len(row) for row in tokens], dtype=torch.long)
    return torch.cat(tokens), torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))


def _project_archive(path, ids, projection):
    raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if raw["ids"] != ids:
        raise ValueError(f"Unexpected rows in raw feature shard {path}")
    device = projection.device

    def unpack(key):
        offsets = raw[key + "_offsets"].tolist()
        lengths = torch.tensor([b - a for a, b in zip(offsets, offsets[1:])], device=device)
        # Transfer each valid span before padding, so the host never builds a padded HS batch.
        tokens = [raw[key][a:b].to(device) for a, b in zip(offsets, offsets[1:])]
        padded = pad_sequence(tokens, batch_first=True)
        mask = torch.arange(padded.size(1), device=device)[None, :] < lengths[:, None]
        return padded, mask

    visual, visual_mask = unpack("visual")
    text, text_mask = unpack("text") if "text" in raw else (None, None)
    return project_readout(visual, visual_mask, raw["terminal"].to(device), raw["q0"].to(device),
                           projection, text, text_mask)


def _projected_part(batch):
    if "target" in batch:
        return {k: v.cpu() for k, v in batch.items()}
    part = {k: batch[k].cpu() for k in ("eos", "q0", "language")}
    for key in ("visual", "text"):
        lengths = batch[key + "_mask"].sum(-1).tolist()
        padded = batch[key].cpu()
        part[key] = [tokens[:length] for tokens, length in zip(padded, lengths)]
    return part


@torch.inference_mode()
def _complete_shard(kind, start, end, directory, bench, image_names, get_encoder, projection, batch_size,
                    keep_raw):
    path = shard_file(directory / kind, start, end, "pt")
    need_projected = not path.is_file()
    if not need_projected and not keep_raw:
        return
    ids, parts = [], []
    for offset in range(start, end, batch_size):
        stop = min(offset + batch_size, end)
        raw_path = shard_file(directory / "raw" / kind, offset, stop, "pt")
        need_raw = keep_raw and not raw_path.is_file()
        if not need_projected and not need_raw:
            continue
        if kind == "images":
            batch_ids = image_names[offset:stop]
            paths = [bench.image_paths[name] for name in batch_ids]
            edits = None
        else:
            rows = bench.queries[offset:stop]
            batch_ids = [q.key for q in rows]
            paths = [bench.image_paths[q.reference] for q in rows]
            edits = [q.caption for q in rows]
        ids.extend(batch_ids)
        if keep_raw and not need_raw:
            batch = _project_archive(raw_path, batch_ids, projection)
        else:
            batch, raw = get_encoder().cache_features(paths, edits, keep_raw=need_raw, project=need_projected)
            if need_raw:
                for field in ("visual", "text", "terminal", "q0"):
                    if field in raw and not torch.isfinite(raw[field]).all():
                        raise ValueError(f"Non-finite {field} in raw {kind} shard {offset}..{stop}")
                save_tensor(raw_path, {"ids": batch_ids, **raw})
                del raw
        if need_projected:
            parts.append(_projected_part(batch))
    if not need_projected:
        return
    payload = {"ids": ids}
    for key in parts[0]:
        if key in {"visual", "text"}:
            tokens = [row for part in parts for row in part[key]]
            values, offsets = _pack_tokens(tokens)
            payload[key] = values
            payload[key + "_offsets"] = offsets
        else:
            payload[key] = torch.cat([part[key] for part in parts])
        if not torch.isfinite(payload[key]).all():
            raise ValueError(f"Non-finite {key} in {kind} shard {start}..{end}")
    save_tensor(path, payload)


class FeatureStore:
    """Memory-map packed sequences on demand. Full-table methods only load pooled features."""

    def __init__(self, directory, bench, image_names, projection, lease):
        self.directory = directory
        self.projection = projection
        self.hidden_size = projection.shape[0]
        # Keep a shared lock until training releases the store. A simultaneous
        # --clean-cache must not remove files that an optimizer still needs.
        self._lease = lease
        self.query_names = [q.key for q in bench.queries]
        self.image_names = image_names
        self._names = {"images": image_names, "queries": self.query_names}
        lookup = {name: i for i, name in enumerate(image_names)}
        self._ref_ids = [lookup[q.reference] for q in bench.queries]
        self._target_ids = [lookup[q.target] for q in bench.queries]
        self._shard = lru_cache(maxsize=64)(self._open_shard)

    def _open_shard(self, kind, start):
        names = self._names[kind]
        end = min(start + SHARD_WIDTH, len(names))
        path = shard_file(self.directory / kind, start, end, "pt")
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if data["ids"] != names[start:end]:
            raise ValueError(f"Unexpected {kind} rows in {path}. Rebuild with --clean-cache.")
        return data

    def _rows(self, kind, indices):
        return [(self._shard(kind, idx - idx % SHARD_WIDTH), idx % SHARD_WIDTH) for idx in indices]

    @staticmethod
    def _tensor(rows, field):
        return torch.stack([shard[field][idx] for shard, idx in rows])

    @staticmethod
    def _tokens(rows, key, device):
        tokens = []
        for shard, idx in rows:
            start, end = shard[key + "_offsets"][idx:idx + 2].tolist()
            tokens.append(shard[key][start:end])
        lengths = torch.tensor([len(t) for t in tokens], device=device)
        padded = pad_sequence(tokens, batch_first=True).to(device=device, dtype=torch.float32)
        mask = torch.arange(padded.shape[1], device=device)[None, :] < lengths[:, None]
        return padded, mask

    def batch(self, indices, device):
        indices = [int(i) for i in indices]
        rows = self._rows("queries", indices)
        references = self._rows("images", [self._ref_ids[i] for i in indices])
        targets = self._rows("images", [self._target_ids[i] for i in indices])
        data = {key: self._tensor(rows, key).to(device) for key in ("q0", "eos", "language")}
        for key in ("visual", "text"):
            data[key], data[key + "_mask"] = self._tokens(rows, key, device)
        data["x_ref"] = self._tensor(references, "mean").to(device)
        data["x_target"] = self._tensor(targets, "mean").to(device)
        data["target"] = self._tensor(targets, "target").to(device)
        return data

    def _column(self, kind, key):
        return torch.cat([self._shard(kind, start)[key]
                          for start, _ in shards(len(self._names[kind]), SHARD_WIDTH)])

    def summaries(self):
        means = self._column("images", "mean")
        return means[self._ref_ids], means[self._target_ids], self._column("queries", "language")

    def pair_embeddings(self):
        targets = self._column("images", "target")
        return self._column("queries", "q0"), targets[self._target_ids]

    def close(self):
        self._shard.cache_clear()
        if self._lease is not None:
            self._lease.close()


def prepare_features(args, bench, config, rank, world, device):
    import fcntl

    if bench.split != "train" or any(q.target is None for q in bench.queries):
        raise ValueError("Semantic training features require labeled train triplets")
    if args.cache_batch_size < 1:
        raise ValueError("--cache-batch-size must be positive")
    if args.cache_format not in ("raw-and-projected", "projected"):
        raise ValueError("Unknown frozen feature cache format")
    keep_raw = args.cache_format == "raw-and-projected"
    scope = f"first-{args.limit}" if args.limit else "all"
    directory = (experiment_dir(args) / "cache" / "semantic_features" / args.cache_format /
                 f"layer-{args.layer}-dim-{args.visual_dim}" / scope)
    identity = {}
    if rank == 0:
        identity = {k: config[k] for k in ("inputs", "base_model", "torch", "packages", "seed")}
        identity.update(cache_format=args.cache_format, layer=args.layer, visual_dim=args.visual_dim,
                        batch_size=args.cache_batch_size,
                        shard_width=SHARD_WIDTH, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                        source={k: config["source"][k] for k in (
                            "model.py", "data.py", "semantic_encoder.py", "semantic_cache.py")})
    image_names = list(dict.fromkeys(name for q in bench.queries for name in (q.reference, q.target)))
    lease = None
    if rank == 0:
        directory.parent.mkdir(parents=True, exist_ok=True)
        lease = (directory.parent / f".{directory.name}.readers.lock").open("a")
        kind = fcntl.LOCK_EX if args.clean_cache else fcntl.LOCK_SH
        try:
            fcntl.flock(lease, kind | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lease.close()
            raise RuntimeError(f"Cannot rebuild or read an active frozen feature cache: {directory}") from exc
    with stage_directory(directory, identity, args.clean_cache, rank):
        metadata = directory / "projection.pt"
        if rank == 0 and not metadata.is_file():
            hidden_size = read_json(args.model_path / "config.json")["text_config"]["hidden_size"]
            save_tensor(metadata, fixed_projection(hidden_size, args.visual_dim))
        synchronize()
        projection = torch.load(metadata, map_location="cpu", weights_only=True)
        if projection.ndim != 2 or projection.shape[1] != args.visual_dim or projection.dtype != torch.float32:
            raise ValueError(f"Invalid frozen projection in {metadata}. Rebuild with --clean-cache.")
        device_projection = projection.to(device)
        encoder = None

        def get_encoder():
            nonlocal encoder
            if encoder is None:
                encoder = FrozenReadout(args.model_path, args.layer, args.visual_dim).to(device).eval()
                encoder.projection.copy_(device_projection)
                if rank == 0:
                    print(f"Frozen Qwen | layer {args.layer}/{encoder.depth} | {args.cache_format} "
                          f"| projected width {args.visual_dim}", flush=True)
            return encoder

        for kind, count in (("images", len(image_names)), ("queries", len(bench.queries))):
            work = list(shards(count, SHARD_WIDTH, rank, world))
            if rank == 0:
                print(f"Frozen {kind}: {count} rows | checking {args.cache_format} shards "
                      f"in {directory}", flush=True)
            with tqdm(total=sum(b - a for a, b in work), desc=f"Frozen {kind} (rank 0 share)",
                      unit="sample", disable=rank != 0) as bar:
                for start, end in work:
                    _complete_shard(kind, start, end, directory, bench, image_names, get_encoder,
                                    device_projection, args.cache_batch_size, keep_raw)
                    bar.update(end - start)
        del device_projection
        if encoder is not None:
            del encoder
            torch.cuda.empty_cache()
    if lease is not None and args.clean_cache:
        fcntl.flock(lease, fcntl.LOCK_SH)
    return FeatureStore(directory, bench, image_names, projection, lease)
