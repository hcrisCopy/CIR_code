"""Zero-shot CLIP numbers for the same split, with no training and no module.

This is the row every table needs: what does the frozen backbone do on its own? Three
variants, all cheap, all using the same protocol code as the main evaluation:

  add    unit(x_r + e_t)   the CLIP4Cir additive assumption, the usual zero-shot baseline
  text   unit(e_t)         instruction only, i.e. plain text-to-image retrieval
  image  unit(x_r)         reference only, the "shortcut" upper reference

Results go to ../CIR_data/runs/<dataset>/clip_baseline/<mode>/<split>/, a separate directory
from the trained runs, so nothing overwrites anything.

  python evaluate_baseline.py --dataset fashioniq --split val --mode add
  python evaluate_baseline.py --dataset cirr --split test1 --mode add
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

import assets
from backbone import ClipTower
from data import load_split
from metrics import PROTOCOL, cirr_submission, rank_query, scope_signature, summarize
from runtime import distributed, write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--split", required=True, choices=["val", "test1"])
    parser.add_argument("--mode", choices=["add", "text", "image"], default="add")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--clip-path", type=Path, default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    with distributed() as runtime:
        rank, world, device = runtime
        bench = load_split(args.data_root, args.dataset, args.split, args.limit, rank == 0)
        directory = assets.split_dir(args.assets_root, args.dataset, "global", args.split)
        ids = assets.read_index(directory)
        row = assets.row_of(ids)
        matrix = F.normalize(torch.from_numpy(
            assets.open_rows(directory, "global", len(ids))[...].astype("float32")), dim=-1).to(device)

        gallery, position = {}, {}
        for category, names in bench.galleries.items():
            missing = [n for n in names if n not in row]
            if missing:
                raise ValueError(f"{category} gallery misses {len(missing)} ids. Re-run extract.py.")
            gallery[category] = matrix[[row[n] for n in names]]
            position[category] = {name: i for i, name in enumerate(names)}

        tower = ClipTower(args.clip_path, need_text=True, need_vision=False).to(device).eval()
        if rank == 0:
            print(f"Baseline | {bench.dataset}/{bench.split} | mode {args.mode} | "
                  f"{len(bench.queries)} queries | {world} GPU(s)", flush=True)

        records = []
        # A baseline is cheap enough that only rank 0 needs to work; sharding here would
        # mean gathering records just to write one file.
        with torch.inference_mode():
            for start in tqdm(range(0, len(bench.queries), args.batch_size),
                              desc="Queries", unit="block", disable=rank != 0):
                if rank != 0:
                    break
                block = bench.queries[start:start + args.batch_size]
                reference = matrix[[row[q.reference] for q in block]]
                if args.mode == "image":
                    query = reference
                else:
                    _, _, pooled = tower.encode_text([q.caption for q in block], device)
                    query = pooled if args.mode == "text" else F.normalize(
                        F.normalize(reference + pooled, dim=-1), dim=-1)
                for index, item in enumerate(block):
                    names = bench.galleries[item.category]
                    scores = (query[index] @ gallery[item.category].T).clone()
                    scores[position[item.category][item.reference]] = -10e10
                    order = torch.argsort(scores, descending=True).cpu().numpy().tolist()
                    synthetic = np.empty(len(names), dtype=np.float32)
                    synthetic[order] = -np.arange(len(names), dtype=np.float32)
                    records.append(rank_query(item, names, synthetic, position[item.category]))

        output = Path(args.output_root) / args.dataset / "clip_baseline" / args.mode / args.split
        scope = f"first-{args.limit}" if args.limit else "all"
        output = output / scope
        context = {"dataset": bench.dataset, "split": bench.split, "method_label": f"CLIP-{args.mode}",
                   "query_scope": scope, "queries": len(records), "protocol": PROTOCOL,
                   "scope_sha256": scope_signature(bench)}
        if bench.split == "val":
            if rank == 0:
                output.mkdir(parents=True, exist_ok=True)
                write_json(output / "metrics.json", {**context, **summarize(bench.dataset, records)})
                print(json.dumps(summarize(bench.dataset, records)["metrics"], indent=2), flush=True)
        else:
            global_payload, subset_payload = cirr_submission(records)
            if rank == 0:
                output.mkdir(parents=True, exist_ok=True)
                write_json(output / "recall.json", {**context, **global_payload})
                write_json(output / "recall_subset.json", {**context, **subset_payload})
                print(json.dumps(global_payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
