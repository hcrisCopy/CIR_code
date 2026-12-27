"""Lightweight offline CLIP global feature store used for visual-neighborhood batching.

Layout (root defaults to ../CIR_data/assets):
    <root>/<dataset>/global/<split>/{global.f16, index.json, config.json}

Every row in `global.f16` is aligned with `index.json`. Any missing file, shape mismatch,
or duplicate image ID raises immediately rather than falling back silently.
"""

import json
from pathlib import Path
import shutil

import numpy as np

from spec import CLIP_DIM

DEFAULT_ASSETS = Path("../CIR_data/assets")
GLOBAL_SHAPE = (CLIP_DIM,)
GLOBAL_DTYPE = np.float16


def split_dir(root, dataset, split):
    return Path(root) / dataset / "global" / split


def flat_path(directory, name="global"):
    return Path(directory) / f"{name}.f16"


def read_index(directory):
    path = Path(directory) / "index.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing asset index: {path}. Run extract.py first.")
    with path.open(encoding="utf-8") as handle:
        ids = json.load(handle)["ids"]
    if not isinstance(ids, list) or not ids:
        raise ValueError(f"Asset index is empty: {path}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"Asset index has duplicate ids: {path}")
    return ids


def row_of(ids):
    table = {name: i for i, name in enumerate(ids)}
    if len(table) != len(ids):
        raise ValueError("Duplicate image ids in asset index.")
    return table


def open_global(directory, count, mode="r"):
    """Memory-map the frozen CLIP global vector table [count, CLIP_DIM] in float16."""
    path = flat_path(directory, "global")
    if not path.is_file():
        raise FileNotFoundError(f"Missing global CLIP asset: {path}. Run extract.py first.")
    shape = (count, *GLOBAL_SHAPE)
    expected = int(np.prod(shape)) * np.dtype(GLOBAL_DTYPE).itemsize
    actual = path.stat().st_size
    if actual != expected:
        raise ValueError(
            f"{path} is {actual} bytes, expected {expected} for shape {shape}. "
            "Rebuild with extract.py --clean."
        )
    return np.memmap(path, dtype=GLOBAL_DTYPE, mode=mode, shape=shape)


def write_config(directory, config, clean):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "config.json"
    if clean:
        for stale in directory.iterdir():
            if stale.is_dir() and stale.name == "done":
                shutil.rmtree(stale)
            elif stale.is_file():
                stale.unlink()
            else:
                raise ValueError(f"Unexpected nested directory in asset stage: {stale}")
    if path.is_file():
        with path.open(encoding="utf-8") as handle:
            saved = json.load(handle)
        if saved != config:
            differing = sorted(k for k in set(saved) | set(config) if saved.get(k) != config.get(k))
            raise ValueError(
                f"Extraction settings differ in {directory}: {differing}. Pass --clean to rebuild."
            )
        return
    if directory.exists() and any(p.name != "index.json" for p in directory.iterdir()):
        raise ValueError(f"Asset directory has files without config.json: {directory}. Use --clean.")
    with path.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2, sort_keys=True)


def write_index(directory, ids):
    path = Path(directory) / "index.json"
    Path(directory).mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump({"count": len(ids), "ids": ids}, handle, ensure_ascii=False)
    return path


def allocate_global(directory, count):
    path = flat_path(directory, "global")
    shape = (count, *GLOBAL_SHAPE)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.truncate(int(np.prod(shape)) * np.dtype(GLOBAL_DTYPE).itemsize)
    return path


def block_marker(directory, block):
    return Path(directory) / "done" / f"{block:06d}.json"


def completed_blocks(directory):
    folder = Path(directory) / "done"
    if not folder.is_dir():
        return set()
    return {int(p.stem) for p in folder.glob("*.json") if p.suffix == ".json"}


def mark_block(directory, block, start, end):
    folder = Path(directory) / "done"
    folder.mkdir(parents=True, exist_ok=True)
    with block_marker(directory, block).open("w", encoding="utf-8") as handle:
        json.dump({"start": int(start), "end": int(end)}, handle)
