"""Offline feature assets shared by extraction, training and evaluation.

Layout (root defaults to ../CIR_data/assets, see README section 2):

    <root>/<dataset>/global  /<split>/{global.f16, cls.f16, index.json, config.json}
    <root>/<dataset>/value   /<split>/{cvalue.f16, index.json, config.json}
    <root>/<dataset>/derived /<split>/{umode_c.f16, umode_d.f16, index.json, config.json}
    <root>/<dataset>/derived /{hub_svd.pt, hub_svd.json}
    <root>/<dataset>/derived /dino_hub_coords_<split>.pt

Every flat file is row aligned with index.json, so a random access is one numpy slice.
`global` covers every image of the split with the two tower globals, `value` keeps the CLIP
last-attention value tokens that the query reader and the local modes need, and `derived`
holds the two light caches the method consumes (spatial modes and CLIP<->DINOv3 hub
coordinates). Nothing here silently repairs a mismatch: a wrong shape, a missing index or a
changed config raises.
"""

import json
from pathlib import Path

import numpy as np

from spec import CLIP_DIM, CLIP_TOKENS, LOCAL_MODES, DINO_TOKENS

DEFAULT_ASSETS = Path("../CIR_data/assets")

# Row shapes per stage. Kept here so extraction and every consumer agree.
GLOBAL_SHAPES = {"global": (CLIP_DIM,), "cls": (1024,)}
# cvalue: CLIP patch tokens from the last attention layer's **value** projection. The global
# CLS is an attention-weighted sum of those same values, so a masked sum of them is the
# "region-aware CLS" (TextRegion, arXiv 2505.23769) and stays close to the text space.
VALUE_SHAPES = {"cvalue": (CLIP_TOKENS, CLIP_DIM)}
# raw: kept only for provenance / reprobes. Training and evaluation never read it.
RAW_SHAPES = {"cpatch": (CLIP_TOKENS, CLIP_DIM), "dpatch_mid": (DINO_TOKENS, 1024),
              "dpatch_last": (DINO_TOKENS, 1024)}
# derived: top LOCAL_MODES eigenvectors E of the joint spatial Gram C C^T + D D^T (derive.py),
# stored as umode_c = E^T C (CLIP value space) and umode_d = E^T D (DINOv3 last layer, 16x16).
DERIVED_SHAPES = {"umode_c": (LOCAL_MODES, CLIP_DIM), "umode_d": (LOCAL_MODES, 1024)}

# Optional alternative frozen SSL single-vector CLS caches (e.g. DINOv2-ViT-L/14 swap ablation).
SSL_EXTRA_SHAPES = {"dinov2_cls": (1024,)}

DTYPES = {"global": np.float16, "cls": np.float16, "dinov2_cls": np.float16,
          "cpatch": np.float16, "dpatch_mid": np.float16, "dpatch_last": np.float16,
          "cvalue": np.float16, "umode_c": np.float16, "umode_d": np.float16}

STAGES = ("global", "raw", "value", "derived")


def stage_dir(root, dataset, stage):
    if stage not in STAGES:
        raise ValueError(f"Unknown asset stage {stage!r}; use one of {STAGES}.")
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
    if stage == "derived":
        return dict(DERIVED_SHAPES)
    raise ValueError(f"Unknown asset stage {stage!r}")


def row_shape(name):
    for table in (GLOBAL_SHAPES, SSL_EXTRA_SHAPES, RAW_SHAPES, VALUE_SHAPES, DERIVED_SHAPES):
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
    """A stage may only be reused when its derivation settings are identical."""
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
