"""Complete the original Qwen retrieval-instruction cache for every labeled training query."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import runpy

import torch
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import scope_signature
from runtime import (digest_file, distributed, inputs_signature, model_signature, read_json,
                     save_tensor, stage_directory, synchronize, write_json)
from sr_lka.features import load_tensor
from sr_lka.platonic import target_intent


def train_directory(runs, dataset):
    return Path(runs) / "_checks/platonic_target_intent" / dataset / "train-all"


def row_signatures(bench):
    # Record the actual query inputs, independent of target labels or paths above the data root.
    images = {}
    signatures = []
    for q in bench.queries:
        if q.reference not in images:
            stat = bench.image_paths[q.reference].stat()
            images[q.reference] = (stat.st_size, stat.st_mtime_ns)
        item = (q.key, q.category, q.reference, images[q.reference], q.caption)
        data = json.dumps(item, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        signatures.append(hashlib.sha256(data).hexdigest())
    return signatures


def check_vectors(vectors, count, path):
    if (vectors.shape != (count, 2048) or vectors.dtype != torch.float32 or
            not (vectors.norm(dim=1) - 1).abs().lt(1.e-5).all()):
        raise ValueError(f"Invalid FP32 unit query vectors in {path}")


def read_train_intent(runs, bench):
    """Return a CPU [num_queries, 2048] tensor in the exact full training benchmark order."""
    if bench.split != "train" or len(bench.queries) != bench.total_queries:
        raise ValueError("Expected a full training benchmark")
    directory = train_directory(runs, bench.dataset)
    config = read_json(directory / "config.json")
    if (config["dataset"] != bench.dataset or config["scope"] != scope_signature(bench)
            or config["prompt"] != target_intent.PROMPT):
        raise ValueError(f"Training benchmark or retrieval instruction changed: {directory}")
    indices = list(range(len(bench.queries)))
    vectors = target_intent.read_vectors(directory, bench, indices)
    meta = load_tensor(directory / "vectors.pt")
    if (meta["config_sha256"] != digest_file(directory / "config.json")
            or meta["row_sha256"] != row_signatures(bench)):
        raise ValueError(f"Training query signatures differ: {directory}")
    check_vectors(vectors, len(indices), directory)
    return vectors


@torch.inference_mode()
def run(args, rank, world, device):
    bench = load_split(args.data_root, args.dataset, "train", show_progress=rank == 0)
    dest = train_directory(args.runs, args.dataset)
    source = dest.parent / "train-2048-references"
    small = read_json(source / "config.json")
    reused = target_intent.selected_indices(bench, 2048)
    kept = set(reused)
    missing = [i for i in range(len(bench.queries)) if i not in kept]
    batch = small["batch"]
    if batch < 1 or (args.batch_size is not None and args.batch_size != batch):
        raise ValueError(f"--batch-size must match the original encoder batch size ({batch})")
    script = args.model_path / "scripts/qwen3_vl_embedding.py"
    cfg, cached = {}, None
    if rank == 0:
        identity = dict(dataset=args.dataset, split="train", scope=scope_signature(bench), seed=42,
                        inputs=inputs_signature(args, bench), model=model_signature(args.model_path),
                        official_wrapper=digest_file(script), source=digest_file(Path(target_intent.__file__)),
                        prompt=target_intent.PROMPT, selection=reused, gpu=torch.cuda.get_device_name(device),
                        packages={p: version(p) for p in ("torch", "transformers", "qwen-vl-utils", "Pillow")})
        changed = [k for k, v in identity.items() if small.get(k) != v]
        if len(reused) != 2048 or changed:
            raise ValueError(f"Retrieval-instruction subset or encoder differs: {source}, fields={changed}")
        cached = target_intent.read_vectors(source, bench, reused)
        check_vectors(cached, len(reused), source)
        cfg = dict(identity, selection="all", batch=batch, rows=len(bench.queries), reused=len(reused),
                   reuse_directory=source.name, reuse_config_sha256=digest_file(source / "config.json"),
                   reuse_vectors_sha256=read_json(source / "complete.json")["sha256"],
                   extractor=digest_file(Path(__file__)))
    with stage_directory(dest, cfg, args.clean, rank):
        parts = dest / "parts"
        if not (dest / "complete.json").is_file():
            signatures = row_signatures(bench)
            model = None
            for a, b in tqdm(list(shards(len(missing), batch, rank, world)), disable=rank != 0,
                             desc=f"Qwen training queries {args.dataset} (rank 0 share)"):
                path = shard_file(parts, a, b, "pt")
                if path.is_file():
                    continue
                if model is None:
                    cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
                    model = cls(str(args.model_path), dtype=torch.bfloat16, attn_implementation="sdpa",
                                local_files_only=True)
                indices = missing[a:b]
                queries = [bench.queries[i] for i in indices]
                vectors = target_intent.encode(model, bench, queries)
                check_vectors(vectors, len(indices), path)
                save_tensor(path, dict(rows=indices, keys=[q.key for q in queries],
                            row_sha256=[signatures[i] for i in indices], vectors=vectors))
            del model
            synchronize()
            if rank == 0:
                all_rows = list(range(len(bench.queries)))
                keys = [q.key for q in bench.queries]
                packed = torch.empty((len(all_rows), 2048), dtype=torch.float32)
                packed[reused] = cached
                for a, b in tqdm(list(shards(len(missing), batch)), desc="Verify and pack intent vectors"):
                    indices = missing[a:b]
                    path = shard_file(parts, a, b, "pt")
                    part = load_tensor(path)
                    if (part["rows"] != indices or part["keys"] != [keys[i] for i in indices]
                            or part["row_sha256"] != [signatures[i] for i in indices]):
                        raise ValueError(f"Training query identities changed in {path}")
                    check_vectors(part["vectors"], len(indices), path)
                    packed[indices] = part["vectors"]
                path = dest / "vectors.pt"
                save_tensor(path, dict(rows=all_rows, keys=keys, row_sha256=signatures, vectors=packed,
                                       reused_rows=reused, config_sha256=digest_file(dest / "config.json")))
                write_json(dest / "complete.json", dict(rows=len(all_rows), sha256=digest_file(path)))
        if rank == 0:
            read_train_intent(args.runs, bench)
            if parts.is_dir():
                for a, b in shards(len(missing), batch):
                    shard_file(parts, a, b, "pt").unlink(missing_ok=True)
                parts.rmdir()
            print(f"{args.dataset} | {len(bench.queries)} training queries | {len(reused)} reused | {dest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--batch-size", type=int, help="Use the batch size recorded in the existing 2048-query cache.")
    parser.add_argument("--clean", action="store_true", help="Rebuild only the full training cache.")
    args = parser.parse_args()
    with distributed() as runtime:
        run(args, *runtime)
