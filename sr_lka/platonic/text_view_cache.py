"""Rebuild the published text-only view archive that the frozen inputs read.

The archive is a cache, not a result: every entry is the official Qwen text-only encoding of
one query caption, written by sr_lka.experiments.text_view.frozen_text. This entry point only
re-runs that writer for a requested split, so a deleted cache can be restored instead of
guessed.
"""

import argparse
from pathlib import Path

import torch

from data import load_split
from runtime import distributed, read_json
from sr_lka.experiments.text_view import frozen_text


def run(args, rank, world, device):
    if rank != 0:
        return
    bench = load_split(args.data_root, args.dataset, args.split, show_progress=False)
    stamp = read_json(args.runs / args.dataset / "sr_lka_tokens/train/sr_lka/config.json")
    dest = args.runs / "_checks" / "upgrade_text_view" / args.dataset / "text_cache" / args.split
    vectors = frozen_text(args.model_path, bench, dest, stamp["base_model"], device)
    if vectors.shape != (len(bench.queries), vectors.size(1)):
        raise ValueError(f"Text view covers {vectors.shape[0]} of {len(bench.queries)} queries")
    print(args.dataset, args.split, "text view", tuple(vectors.shape), "under", dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--split", nargs="+", default=("val",))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    args = parser.parse_args()
    with distributed() as runtime:
        for split in args.split:
            args.split = split
            run(args, *runtime)
