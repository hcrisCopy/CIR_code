"""Shared launch, experiment metadata and atomic output for single-node runs."""

import argparse
from contextlib import contextmanager
from datetime import timedelta
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import shutil
from tempfile import NamedTemporaryFile

import torch
import torch.distributed as dist


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--run", default="main", help="Experiment directory name under the dataset.")
    parser.add_argument("--limit", type=int, default=0, help="Maximum query count (0 = all).")
    parser.add_argument("--clean", action="store_true", help="Reset outputs for this stage only.")
    return parser


def experiment_dir(args):
    if args.run in {"", ".", ".."} or Path(args.run).name != args.run:
        raise ValueError("--run must be a single directory name")
    if args.limit < 0:
        raise ValueError("--limit must be nonnegative")
    return args.output_root / args.dataset / args.run


@contextmanager
def distributed():
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The Qwen BF16 configuration requires a BF16-capable GPU.")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=2), device_id=device)
    try:
        random.seed(42)
        torch.manual_seed(42)
        yield (dist.get_rank() if world > 1 else 0, world, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def synchronize():
    if dist.is_initialized():
        dist.barrier()


@contextmanager
def atomic_file(path, mode):
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {} if "b" in mode else {"encoding": "utf-8"}
    with NamedTemporaryFile(mode, prefix=".cir-partial-", dir=path.parent, delete=False, **kwargs) as handle:
        tmp = Path(handle.name)
        try:
            yield handle
            handle.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def write_json(path, data):
    with atomic_file(path, "w") as stream:
        json.dump(data, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def save_tensor(path, data):
    with atomic_file(path, "wb") as stream:
        torch.save(data, stream)


def digest_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs_signature(args, bench):
    """Detect changed inputs before reusing checkpoints and embedding shards."""
    h = hashlib.sha256()

    def record(value):
        h.update(json.dumps(value, separators=(",", ":")).encode())
        h.update(b"\n")

    for category, ids in bench.galleries.items():
        record([category, ids])
    for query in bench.queries:
        record(vars(query))
    for key, path in sorted(bench.image_paths.items()):
        stat = path.stat()
        record([key, str(path.relative_to(args.data_root)), stat.st_size, stat.st_mtime_ns])
    return h.hexdigest()


def model_signature(directory):
    if not list(directory.glob("*.safetensors")):
        raise FileNotFoundError(f"No downloaded Qwen safetensors in {directory}")
    files = sorted(p for p in directory.iterdir() if p.is_file()
                   and p.suffix in {".safetensors", ".json", ".jinja", ".txt", ".model"})
    return {p.name: digest_file(p) for p in files}


@contextmanager
def stage_directory(path, config, clean, rank):
    """Only the owning stage may clean this directory. Lock concurrent launches."""
    import fcntl  # Training servers use Linux.

    lock = None
    try:
        if rank == 0:
            path.parent.mkdir(parents=True, exist_ok=True)
            lock = (path.parent / f".{path.name}.lock").open("a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another launch is using {path}") from exc
            manifest = path / "config.json"
            if path.is_symlink():
                raise ValueError(f"Refusing a symlinked stage directory: {path}")
            if clean and manifest.is_file():
                shutil.rmtree(path)
            # A hard interruption can leave only unpublished temporary files.
            for partial in path.rglob(".cir-partial-*"):
                if partial.is_file():
                    partial.unlink()
            if manifest.exists():
                if read_json(manifest) != config:
                    raise ValueError(f"Settings or inputs changed in {path}. Choose another --run or use --clean.")
            else:
                if path.exists() and any(path.iterdir()):
                    raise ValueError(f"Unrecognized output directory: {path}")
                write_json(manifest, config)
        synchronize()
        yield path
        synchronize()
    finally:
        if lock is not None:
            lock.close()


def run_config(args, bench, rank, sources):
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key not in {"clean", "output_root"}}
    if rank == 0:
        print("Checking dataset files and Qwen checkpoint identity ...", flush=True)
        config["inputs"] = inputs_signature(args, bench)
        config["base_model"] = model_signature(args.model_path)
        config["source"] = {name: digest_file(Path(__file__).with_name(name)) for name in sources}
        config["torch"] = str(torch.__version__)
        config["packages"] = {name: version(name) for name in ("transformers", "peft", "qwen-vl-utils")}
        config["seed"] = 42
    return config
