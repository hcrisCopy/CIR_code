"""Verify that the recovered Qwen token grid reproduces every cached visual token count.

Run before any SCVER stage that uses patch evidence. A single mismatch means the recovered
geometry is wrong, and every downstream registration would silently mix positions.
"""

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from data import load_split
from runtime import read_json, write_json
from scver.grid import check_split, overlap_weights


def cached(rows_root: Path, dataset: str, split: str):
    """Return (names, lengths) exactly as the existing caches order them."""
    if split == "val":
        source = rows_root / "_checks/platonic_val_patches" / dataset / split
        names = read_json(source / "config.json")["images"]
        lengths = torch.load(source / "lengths.pt", map_location="cpu", weights_only=True)
        return names, lengths
    native = read_json(rows_root / "_checks/platonic_native_patches" / dataset / "train"
                       / "complete.json")["ids"]
    directory = rows_root / "_checks/platonic_scope_patches" / dataset / "train"
    shards = sorted(directory.glob("*.lengths.pt"))
    if not shards:
        raise FileNotFoundError(f"No visual token cache for {dataset}/train in {directory}; "
                                f"extract it with sr_lka.platonic.scope_patches before checking")
    pieces = []
    for path in tqdm(shards, desc="Read cached lengths"):
        pieces.append(torch.load(path, map_location="cpu", weights_only=True))
    lengths = torch.cat(pieces)
    names = list(native)
    if lengths.numel() != len(names):
        raise ValueError(f"Cache holds {lengths.numel()} counted images but the native order "
                         f"lists {len(names)}")
    return names, lengths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("cirr", "fashioniq"))
    parser.add_argument("--split", required=True, choices=("train", "val"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    args = parser.parse_args()

    bench = load_split(args.data_root, args.dataset, args.split, show_progress=True)
    names, lengths = cached(args.runs, args.dataset, args.split)
    absent = [n for n in names if n not in bench.image_paths]
    if absent:
        raise KeyError(f"{len(absent)} cached images have no file path, first {absent[0]}")
    report = check_split(bench, names, lengths)
    report.update(dataset=args.dataset, split=args.split)

    for rows, columns in report["grids"]:
        weight = overlap_weights(rows, columns)
        if weight.shape != (rows * columns, 196) or not torch.isfinite(weight).all():
            raise ValueError(f"Invalid registration matrix for grid {rows}x{columns}")
        if not (weight.sum(1) - 1).abs().lt(1e-5).all():
            raise ValueError(f"Registration rows do not sum to one for grid {rows}x{columns}")

    destination = args.runs / "_checks" / "scver_grid" / args.dataset / args.split
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "check.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
