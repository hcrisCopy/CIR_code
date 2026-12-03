"""Replay the published two-layer head on verified training and validation caches."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import Benchmark, load_split
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, rank_query, scope_signature, summarize
from runtime import digest_file, read_json
from sr_lka.features import Features, _legacy, image_names, load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.model import WeightedPlane


@dataclass
class Replay:
    bench: Benchmark
    names: list
    images: torch.Tensor
    queries: torch.Tensor
    edit: torch.Tensor
    refs: torch.Tensor
    objective: GalleryObjective | None
    features: Features | None = None


def _validation(main, bench, base_model):
    native = main / "analysis/sr_lka/math-val-features"
    late = main / "cache/math-edit-tokens/layer-28/val"
    early = main / "cache/layer-edits/layer-14/val/all"
    cfg = read_json(native / "config.json")
    native_sha = digest_file(native / "config.json")
    status = read_json(native / "replay.json")
    first = read_json(early / "verified.json")
    last = read_json(late / "verified.json")
    first_cfg, last_cfg = (read_json(p / "config.json") for p in (early, late))
    scope = scope_signature(bench)
    if (cfg["scope_sha256"] != scope or cfg["gallery"]["base_model"] != base_model
            or cfg["protocol"] != PROTOCOL or status["config_sha256"] != native_sha
            or status["parity"] == "metric_mismatch" or first_cfg["native_source_sha256"] != native_sha
            or last_cfg["source_manifest"] != native_sha or first_cfg["full_scope_sha256"] != scope
            or last_cfg["scope_sha256"] != scope or first_cfg["base_model"] != base_model
            or first["config_sha256"] != digest_file(early / "config.json")
            or last["config_sha256"] != digest_file(late / "config.json")
            or last["packed_sha256"] != digest_file(late / "packed.pt")):
        raise ValueError("Validation cache identity differs from the reference model or evaluation")
    gallery = load_tensor(native / "gallery.pt")
    packed = load_tensor(late / "packed.pt")
    ids = [q.key for q in bench.queries]
    if gallery["ids"] != list(bench.image_paths) or packed["ids"] != ids:
        raise ValueError("Validation images or edit tokens disagree with benchmark row order")
    earlier = torch.empty_like(packed["tokens"])
    offsets = packed["offsets"]
    for a, b in shards(len(ids), first_cfg["file_rows"]):
        path = shard_file(early / "queries", a, b, "pt")
        if digest_file(path) != first["shards_sha256"][path.name]:
            raise ValueError(f"Validation token cache changed: {path}")
        part = load_tensor(path)
        start, end = int(offsets[a]), int(offsets[b])
        if part["ids"] != ids[a:b] or not torch.equal(part["offsets"], offsets[a:b+1] - start):
            raise ValueError(f"Validation token positions disagree: {path}")
        earlier[start:end].copy_(part["tokens"])
    vectors = []
    for a, b in shards(len(ids), cfg["batch_size"]):
        part = load_tensor(shard_file(native / "queries", a, b, "pt"))
        if part["ids"] != ids[a:b] or not torch.equal(part["text_counts"], offsets[a:b+1].diff()):
            raise ValueError(f"Validation query order or token counts differ at {a}")
        vectors.append(part["q0"])
    return gallery["ids"], Features(torch.cat(vectors), gallery["vectors"], packed["tokens"], earlier, offsets)


@torch.no_grad()
def load_replay(dataset, split, runs: Path, data_root: Path, device, *, keep_features=False):
    if split not in ("train", "val"):
        raise ValueError("Development replay is limited to train and val")
    root = Path(runs) / dataset
    stage = root / "sr_lka_tokens/train/sr_lka"
    ckpt = load_tensor(stage / "adapter.pt")
    cfg = read_json(stage / "config.json")
    args = ckpt["model_args"]
    if (ckpt["dataset"] != dataset or args["architecture"] != "aligned_tokens"
            or cfg["base_model"] != ckpt["base_model"]):
        raise ValueError("Expected the published two-layer SR-LKA head")
    bench = load_split(data_root, dataset, split, show_progress=False)
    if split == "train":
        if cfg["train_scope"] != scope_signature(bench):
            raise ValueError("Training annotation scope differs from the original head")
        names = image_names(bench.queries)
        features = _legacy(root / "main/cache", bench, names, cfg["inputs"], ckpt["base_model"], 0)
        if features is None:
            raise FileNotFoundError("The frozen full training archive is required for this experiment")
    else:
        names, features = _validation(root / "main", bench, ckpt["base_model"])
    features = features.on(device)
    ids = {name: i for i, name in enumerate(names)}
    refs = torch.tensor([ids[q.reference] for q in bench.queries], device=device)
    images = F.normalize(features.images, dim=1)
    head = WeightedPlane(images.shape[1], args["dim"], args["score_width"]).to(device).eval()
    head.load_state_dict(ckpt["weights"]["adapter"])
    queries, edits = [], []
    for rows in torch.arange(len(refs), device=device).split(128):
        native, ref = features.query[rows], images[refs[rows]]
        edit = head.pool_edit(native, ref, *features.batch(rows))
        queries.append(F.normalize(head.plane(native, ref, edit), dim=1))
        edits.append(edit)
    objective = GalleryObjective(bench, bench.queries, names, images) if split == "train" else None
    return Replay(bench, names, images, torch.cat(queries), torch.cat(edits), refs, objective,
                  features if keep_features else None)


@torch.no_grad()
def score_replay(replay, score_batch, batch_size=64, records=None):
    """Use the official candidate order, reference masking, group ranking and metrics."""
    bench = replay.bench
    if bench.split != "val" or (records is not None and len(records)):
        raise ValueError("Expected a validation split and an empty record collector")
    records = [] if records is None else records
    ids = {name: i for i, name in enumerate(replay.names)}
    columns = {c: [ids[n] for n in names] for c, names in bench.galleries.items()}
    indices = {c: {name: i for i, name in enumerate(names)} for c, names in bench.galleries.items()}
    for a, b in tqdm(shards(len(bench.queries), batch_size), desc=f"Rank {bench.dataset}"):
        rows = torch.arange(a, b, device=replay.queries.device)
        scores = score_batch(rows).detach().float().cpu().numpy()
        if scores.shape != (len(rows), len(ids)):
            raise ValueError("Score arrays must cover the full image index")
        for q, s in zip(bench.queries[a:b], scores):
            c = q.category
            records.append(rank_query(q, bench.galleries[c], s[columns[c]], indices[c]))
    return summarize(bench.dataset, records)
