"""Offline feature assets shared by training and evaluation.

Layout (root defaults to ../CIR_data/assets, see README section 3):

    <root>/<dataset>/global/<split>/{global.f16, cls.f16, index.json, config.json}
    <root>/<dataset>/raw   /<split>/{cpatch.f16, dpatch_mid.f16, dpatch_last.f16, index.json, config.json}
    <root>/<dataset>/part  /<split>/{ptok.f16, desc.f16, index.json, config.json}

Every flat file is row aligned with index.json, so a random access is one numpy slice.
`global` covers every image of the split, `raw` keeps the backbone patch tensors so the part
stage never has to re-run a backbone, and `part` is derived from `raw` (same index, pure CPU).
Nothing here silently repairs a mismatch: a wrong shape, a missing index or a changed
config raises.
"""

import json
from pathlib import Path

import numpy as np

from spec import CLIP_DIM, CLIP_TOKENS, DINO_TOKENS, PARTS

DEFAULT_ASSETS = Path("../CIR_data/assets")

# Row shapes per stage. Kept here so extraction and both consumers agree.
GLOBAL_SHAPES = {"global": (CLIP_DIM,), "cls": (1024,)}
# ptok: CLIP patch tokens pooled inside each part (CLIP space, 12 KB/image)
# desc: DINOv3 part descriptor, used only for routing (16 KB/image)
PART_SHAPES = {"ptok": (PARTS, CLIP_DIM), "desc": (PARTS, 1024),
               "cent": (PARTS, 2)}
# cvalue: CLIP patch tokens from the last attention layer's **value** projection. The global
# CLS is an attention-weighted sum of those same values, so a masked sum of them is the
# "region-aware CLS" (TextRegion, arXiv 2505.23769) and stays close to the text space.
# cpatch: CLIP last-layer patch tokens (post-MLP); kept as the previous, weaker variant.
# dpatch_mid / dpatch_last: DINOv3 patch tokens at depth 18 and at the last layer (0.9 MB each)
RAW_SHAPES = {"cpatch": (CLIP_TOKENS, CLIP_DIM), "dpatch_mid": (DINO_TOKENS, 1024),
              "dpatch_last": (DINO_TOKENS, 1024)}
VALUE_SHAPES = {"cvalue": (CLIP_TOKENS, CLIP_DIM)}

DTYPES = {"global": np.float16, "cls": np.float16, "ptok": np.float16, "desc": np.float16,
          "cent": np.float16,
          "cpatch": np.float16, "dpatch_mid": np.float16, "dpatch_last": np.float16,
          "cvalue": np.float16}


def stage_dir(root, dataset, stage):
    if stage not in {"global", "raw", "value", "part"}:
        raise ValueError(f"Unknown asset stage {stage!r}; use global, raw, value or part.")
    return Path(root) / dataset / stage


def split_dir(root, dataset, stage, split):
    return stage_dir(root, dataset, stage) / split


def shapes_for(stage):
    if stage == "global":
        return dict(GLOBAL_SHAPES)
    if stage == "raw":
        return dict(RAW_SHAPES)
    if stage == "value":
        return dict(VALUE_SHAPES)
    if stage == "part":
        return dict(PART_SHAPES)
    raise ValueError(f"Unknown asset stage {stage!r}")


def row_shape(name):
    for table in (GLOBAL_SHAPES, RAW_SHAPES, VALUE_SHAPES, PART_SHAPES):
        if name in table:
            return table[name]
    raise KeyError(f"Unknown asset array {name!r}")


def flat_path(directory, name):
    extension = "u8" if DTYPES[name] == np.uint8 else "f16"
    return Path(directory) / f"{name}.{extension}"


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
    """Explicit lookup so a missing id fails loudly instead of mapping to row -1."""
    table = {name: i for i, name in enumerate(ids)}
    if len(table) != len(ids):
        raise ValueError("Duplicate image ids in asset index.")
    return table


def open_rows(directory, name, count, mode="r"):
    """Memory map one flat file; count must equal the index length."""
    path = flat_path(directory, name)
    if not path.is_file():
        raise FileNotFoundError(f"Missing asset file: {path}. Run extract.py --stage {name}.")
    shape = (count, *row_shape(name))
    expected = int(np.prod(shape)) * np.dtype(DTYPES[name]).itemsize
    actual = path.stat().st_size
    if actual != expected:
        raise ValueError(f"{path} is {actual} bytes, expected {expected} for shape {shape}. "
                         "Rebuild this stage with extract.py --clean.")
    return np.memmap(path, dtype=DTYPES[name], mode=mode, shape=shape)


def write_config(directory, config, clean):
    """A stage may only be reused when its extraction settings are identical."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "config.json"
    if clean:
        import shutil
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
            raise ValueError(f"Extraction settings differ in {directory}: {differing}. "
                             "Pass --clean to redo this stage.")
        return
    if directory.exists() and any(p.name != "index.json" for p in directory.iterdir()):
        raise ValueError(f"Asset stage has files but no config.json: {directory}. Use --clean.")
    with path.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2, sort_keys=True)


def write_index(directory, ids):
    path = Path(directory) / "index.json"
    Path(directory).mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump({"count": len(ids), "ids": ids}, handle, ensure_ascii=False)
    return path


def allocate(directory, name, count):
    """Pre-size a flat file so ranks can write disjoint row ranges."""
    path = flat_path(directory, name)
    shape = (count, *row_shape(name))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.truncate(int(np.prod(shape)) * np.dtype(DTYPES[name]).itemsize)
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
    payload = {"start": int(start), "end": int(end)}
    with block_marker(directory, block).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle)
