"""Cache native validation queries and layer-28 edit-token means for frozen mathematical readouts."""

import argparse
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from data import load_split
from evaluate import frozen_gallery_root
from gallery_cache import gallery_inputs, shard_file, shards
from metrics import PROTOCOL, normalized_features, rank_query, scope_signature, summarize
from runtime import (digest_file, distributed, model_signature, read_json, save_tensor,
                     stage_directory, synchronize, write_json)
from sr_lka.encoder import FrozenReadout
from sr_lka.probe_edit_pairs import load_gallery
from sr_lka.provenance import package_sources


BATCH = 8
LAYER = 28
CONTROL = "lk_control"


def _directory(root, dataset):
    return Path(root) / dataset / "main/analysis/sr_lka/math-val-features"


def _control(root, bench):
    directory = Path(root) / bench.dataset / CONTROL / "eval/sr_lka/val/all"
    config = read_json(directory / "config.json")
    metrics = read_json(directory / "metrics.json")
    gallery = config["gallery"]
    if (bench.split != "val" or len(bench.queries) != bench.total_queries or metrics["partial"]
            or metrics["queries"] != len(bench.queries) or metrics["scope_sha256"] != scope_signature(bench)
            or config["protocol"] != PROTOCOL or metrics["protocol"] != PROTOCOL
            or (gallery["dataset"], gallery["split"], gallery["batch_size"], gallery["mode"],
                gallery["adapter_sha256"]) != (bench.dataset, "val", BATCH, "base", None)):
        raise ValueError(f"Validation scope, protocol or frozen gallery mismatch in {directory}")
    return config, metrics["scope_sha256"]


def _queries(dest, bench):
    q0, text = [], []
    empty = []
    for a, b in shards(len(bench.queries), BATCH):
        path = shard_file(dest / "queries", a, b, "pt")
        part = torch.load(path, map_location="cpu", weights_only=True)
        ids = [q.key for q in bench.queries[a:b]]
        q, t, counts = part["q0"], part["text"], part["text_counts"]
        if (part["ids"] != ids or q.ndim != 2 or q.size(0) != b-a or q.shape != t.shape
                or q.dtype != torch.float32 or t.dtype != torch.float32
                or counts.shape != (b-a,) or counts.dtype != torch.long or counts.lt(0).any()
                or not q.isfinite().all() or not t.isfinite().all() or t[counts == 0].count_nonzero()):
            raise ValueError(f"Invalid validation features or query order in {path}")
        q0.append(q)
        text.append(t)
        empty.extend(ids[i] for i in (counts == 0).nonzero().flatten().tolist())
    return torch.cat(q0), torch.cat(text), empty


def rank_vectors(bench, vectors, images):
    """Replay evaluate.query_rankings using the official category galleries, FP32 arithmetic and ties."""
    if vectors.ndim != 2 or len(vectors) != len(bench.queries):
        raise ValueError("Supply one query vector for every validation query")
    tables = {c: np.stack([np.asarray(images[name]) for name in names]) for c, names in bench.galleries.items()}
    indices = {c: {name: i for i, name in enumerate(names)} for c, names in bench.galleries.items()}
    records = [None] * len(vectors)
    for a, b in shards(len(vectors), BATCH):
        rows = bench.queries[a:b]
        query = normalized_features(vectors[a:b])
        for c in dict.fromkeys(row.category for row in rows):
            which = [i for i, row in enumerate(rows) if row.category == c]
            scores = query[which] @ tables[c].T
            for i, score in zip(which, scores):
                records[a+i] = rank_query(rows[i], bench.galleries[c], score, indices[c])
    return records


def load_val_features(output_root, dataset, bench):
    """Load complete verified CPU (native queries, token means, normalized images, metadata)."""
    dest = _directory(output_root, dataset)
    config = read_json(dest / "config.json")
    metadata = read_json(dest / "replay.json")
    if (config["dataset"] != dataset or bench.dataset != dataset or bench.split != "val"
            or len(bench.queries) != bench.total_queries or config["scope_sha256"] != scope_signature(bench)
            or metadata["config_sha256"] != digest_file(dest / "config.json")
            or metadata["parity"] == "metric_mismatch"):
        raise ValueError(f"Validation features are incomplete or inconsistent in {dest}")
    q0, text, empty = _queries(dest, bench)
    item = torch.load(dest / "gallery.pt", map_location="cpu", weights_only=True)
    if (item["ids"] != list(bench.image_paths) or item["vectors"].shape != (len(item["ids"]), q0.size(1))
            or item["vectors"].dtype != torch.float32 or not item["vectors"].isfinite().all()
            or metadata["empty_edit_query_ids"] != empty):
        raise ValueError(f"Validation gallery or empty edits disagree in {dest}")
    return q0, text, dict(zip(item["ids"], item["vectors"], strict=True)), {**config, **metadata}


@torch.inference_mode()
def generate(args, rank, world, device):
    bench = load_split(args.data_root, args.dataset, "val")
    control, scope = _control(args.output_root, bench)
    identity = control["gallery"]
    run_root = args.output_root / args.dataset
    schema = {}
    if rank == 0:
        full_index = replace(bench, galleries=bench.index_galleries or bench.galleries)
        if gallery_inputs(full_index, args.data_root) != identity["images"] or model_signature(args.model_path) != identity["base_model"]:
            raise ValueError("Current images or Qwen weights differ from the control validation run")
        if (str(torch.__version__) != identity["torch"] or torch.version.cuda != identity["cuda"]
                or torch.cuda.get_device_name(device) != identity["gpu"]
                or any(version(name) != val for name, val in {**identity["packages"], **identity["image_packages"]}.items())):
            raise ValueError("Package versions or GPU differ from the frozen validation gallery")
        source = {name: digest_file(Path(__file__).resolve().parents[1] / name)
                  for name in ("model.py", "data.py", "gallery_cache.py", "evaluate.py", "metrics.py")}
        source.update(package_sources("math_val_cache.py", "probe_edit_pairs.py", "encoder.py"))
        schema = dict(dataset=args.dataset, split="val", layer=LAYER, batch_size=BATCH, queries=len(bench.queries),
                      protocol=PROTOCOL, scope_sha256=scope, gallery=identity, control=CONTROL, source=source)
    gallery_root = frozen_gallery_root(run_root / CONTROL, "val", identity, False, rank, world)
    dest = _directory(args.output_root, args.dataset)
    with stage_directory(dest, schema, args.clean, rank):
        if rank == 0 and not (dest / "gallery.pt").is_file():
            images = load_gallery(gallery_root, bench, identity)
            save_tensor(dest / "gallery.pt", dict(ids=list(images), vectors=torch.from_numpy(np.stack(list(images.values())))))
        pending = [(a, b) for a, b in shards(len(bench.queries), BATCH, rank, world)
                   if not shard_file(dest / "queries", a, b, "pt").is_file()]
        if pending:
            model = FrozenReadout(args.model_path, LAYER).to(device).eval()
            for a, b in tqdm(pending, desc="Cache full val edit features", disable=rank != 0):
                rows = bench.queries[a:b]
                feat = model.read_features([bench.image_paths[q.reference] for q in rows], [q.caption for q in rows])
                q0 = feat["q0"].cpu()
                states, masks = feat["text"].cpu(), feat["text_mask"].cpu()
                if states.dtype != torch.bfloat16 or masks.dtype != torch.bool:
                    raise ValueError("Expected BF16 edit tokens and their boolean validity mask")
                # Match probe_readout.read_query_states: gather valid BF16 rows, mean on CPU in FP32.
                pooled = torch.zeros_like(q0)
                for i, mask in enumerate(masks):
                    if mask.any():
                        pooled[i] = states[i, mask].mean(dim=0, dtype=torch.float32)
                save_tensor(shard_file(dest / "queries", a, b, "pt"),
                            dict(ids=[q.key for q in rows], q0=q0, text=pooled, text_counts=masks.sum(1)))
        synchronize()
        if rank == 0:
            q0, _, empty = _queries(dest, bench)
            item = torch.load(dest / "gallery.pt", map_location="cpu", weights_only=True)
            if item["ids"] != list(bench.image_paths):
                raise ValueError("Gallery row order differs from the official control")
            records = rank_vectors(bench, q0, dict(zip(item["ids"], item["vectors"], strict=True)))
            stats = summarize(args.dataset, records)
            replay = dict(config_sha256=digest_file(dest / "config.json"), empty_edit_query_ids=empty,
                          result=stats, parity="no_independent_base_val")
            native = run_root / "main/eval/base/val/all"
            if (native / "metrics.json").exists():
                saved, cfg = read_json(native / "metrics.json"), read_json(native / "config.json")
                if (cfg["gallery"] != identity or saved["scope_sha256"] != scope or saved["partial"]
                        or saved["protocol"] != PROTOCOL or saved["queries"] != len(records)):
                    raise ValueError("Independent native evaluation covers different inputs or scope")
                old = [row for a, b in shards(len(records), BATCH) for row in
                       read_json(shard_file(native / "rankings", a, b, "json"))]
                if [r["key"] for r in old] != [r["key"] for r in records]:
                    raise ValueError("Independent native ranking IDs differ")
                replay.update(parity="equal_metrics" if all(saved[k] == v for k, v in stats.items()) else "metric_mismatch",
                              independent_result={k: saved[k] for k in stats},
                              differing_query_records=sum(a != b for a, b in zip(old, records)))
            write_json(dest / "replay.json", replay)
            if replay["parity"] == "metric_mismatch":
                raise ValueError(f"Native Base metrics disagree; see {dest / 'replay.json'}")
            print(f"{args.dataset} | {len(records)} validation features | {replay['parity']} | {stats['metrics']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["cirr", "fashioniq"], required=True)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    with distributed() as runtime:
        generate(args, *runtime)


if __name__ == "__main__":
    main()
