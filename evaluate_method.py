"""Evaluate the coarse query plus the routed part rerank on a benchmark split.

The protocol code is not rewritten here: ranking, reference masking, subset rank, recall
and the CIRR submission payload all come from metrics.py, exactly as in evaluate.py.

Two stages, one checkpoint:
  1. coarse  - one inner product against the whole gallery, keep the top K;
  2. rerank  - part-level score for those K only, then standardise both inside the pool
               and add (the same rule training uses).

Example:
  python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate_method.py \
    --dataset fashioniq --split val --topk 100 --rerank-weight 1.0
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
from magnitude import OursModel
from metrics import PROTOCOL, cirr_submission, rank_query, scope_signature, summarize
from parts import combine_scores, duplicate_penalty, routed_score
from runtime import distributed, experiment_dir, synchronize, write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--split", required=True, choices=["val", "test1"])
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--clip-path", type=Path, default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--run", default="ours")
    parser.add_argument("--checkpoint", type=Path, help="Defaults to <run>/train/last.pt.")
    parser.add_argument("--batch-size", type=int, default=32, help="Queries per GPU forward.")
    parser.add_argument("--topk", type=int, default=100, help="Candidates that enter the rerank.")
    parser.add_argument("--rerank-weight", type=float, default=1.0)
    parser.add_argument("--dup-threshold", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


class Sides:
    """Both asset stages for one split, plus the per-category gallery matrices."""

    def __init__(self, args, bench, device):
        global_dir = assets.split_dir(args.assets_root, args.dataset, "global", args.split)
        self.ids = assets.read_index(global_dir)
        self.row = assets.row_of(self.ids)
        self.global_matrix = torch.from_numpy(
            assets.open_rows(global_dir, "global", len(self.ids))[...].astype("float32")).to(device)
        self.cls_matrix = torch.from_numpy(
            assets.open_rows(global_dir, "cls", len(self.ids))[...].astype("float32")).to(device)

        part_dir = assets.split_dir(args.assets_root, args.dataset, "part", args.split)
        self.part_ids = assets.read_index(part_dir)
        self.part_row = assets.row_of(self.part_ids)
        self.ptok = assets.open_rows(part_dir, "ptok", len(self.part_ids))
        self.desc = assets.open_rows(part_dir, "desc", len(self.part_ids))

        self.gallery, self.position = {}, {}
        for category, names in bench.galleries.items():
            missing = [n for n in names if n not in self.row]
            if missing:
                raise ValueError(f"{category} gallery misses {len(missing)} ids in the global assets.")
            self.gallery[category] = F.normalize(self.global_matrix[[self.row[n] for n in names]])
            self.position[category] = {name: i for i, name in enumerate(names)}
        self.device = device

    def candidates(self, names, split):
        missing = [n for n in names if n not in self.part_row]
        if missing:
            raise KeyError(f"{missing[:3]} missing from the part assets. Run extract.py "
                           f"--stage part --split {split}")
        rows = [self.part_row[n] for n in names]
        ptok = torch.from_numpy(np.stack([self.ptok[r] for r in rows]).astype("float32")).to(self.device)
        desc = torch.from_numpy(np.stack([self.desc[r] for r in rows]).astype("float32")).to(self.device)
        cls = F.normalize(self.cls_matrix[[self.row[n] for n in names]])
        return ptok, desc, cls


def rank_batch(model, sides, bench, rows, args):
    """Return one metrics record per query, with the rerank applied inside the top K."""
    device = sides.device
    references = F.normalize(sides.global_matrix[[sides.row[q.reference] for q in rows]])
    query, word, mask, _ = model(references, [q.caption for q in rows], device)
    records = []
    for category in dict.fromkeys(q.category for q in rows):
        which = [i for i, q in enumerate(rows) if q.category == category]
        gallery = sides.gallery[category]
        names = bench.galleries[category]
        scores = query[which] @ gallery.T
        for offset, i in enumerate(which):
            item = rows[i]
            coarse = scores[offset].clone()
            source = sides.position[category][item.reference]
            coarse[source] = -10e10
            k = min(args.topk, len(names) - 1)
            top = torch.topk(coarse, k).indices.cpu().tolist()
            picked = [names[j] for j in top]

            ptok, desc, cls = sides.candidates(picked, args.split)
            ref_ptok, ref_desc, _ = sides.candidates([item.reference], args.split)
            rerank = routed_score(word[i:i + 1], mask[i:i + 1],
                                  model.part(F.normalize(ref_ptok))[None],
                                  F.normalize(ref_desc)[None],
                                  model.part(F.normalize(ptok))[None],
                                  F.normalize(desc)[None])[0]
            if args.dup_threshold > 0:
                ref_cls = F.normalize(sides.cls_matrix[[sides.row[item.reference]]])[None]
                rerank = rerank - duplicate_penalty(cls[None], ref_cls, args.dup_threshold)[0]
            if k < 2:
                # topk=1 means "rerank disabled"; there is nothing to standardise over.
                combined = coarse[top]
            else:
                combined = combine_scores(coarse[top][None], rerank[None], args.rerank_weight)[0]

            order = torch.argsort(combined, descending=True).cpu().tolist()
            taken = set(top)
            rest = [j for j in np.argsort(-coarse.cpu().numpy()).tolist() if j not in taken]
            final = [top[j] for j in order] + rest
            synthetic = np.empty(len(names), dtype=np.float32)
            synthetic[final] = -np.arange(len(final), dtype=np.float32)
            records.append(rank_query(item, names, synthetic, sides.position[category]))
    return records


def main():
    args = parse_args()
    run_dir = experiment_dir(args)
    stage = run_dir / "eval" / "ours" / args.split
    scope = f"first-{args.limit}" if args.limit else "all"
    output = stage / scope
    shard_dir = output / "rankings"

    with distributed() as runtime:
        rank, world, device = runtime
        bench = load_split(args.data_root, args.dataset, args.split, args.limit, rank == 0)
        checkpoint = args.checkpoint or (run_dir / "train" / "last.pt")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing checkpoint {checkpoint}. Run train_method.py first.")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        clip = ClipTower(args.clip_path, need_text=True, need_vision=False).to(device)
        model = OursModel(clip, train_text=payload["args"]["trainable"] == "text").to(device)
        model.load_trainable_state(payload["weights"])
        model.eval()
        if rank == 0:
            print(model.describe(), flush=True)
            print(f"Eval | {bench.dataset}/{bench.split} | {len(bench.queries)} queries | "
                  f"topk {args.topk} | rerank {args.rerank_weight} | {world} GPU(s) | {output}",
                  flush=True)

        sides = Sides(args, bench, device)
        width = 256
        total = (len(bench.queries) + width - 1) // width
        if rank == 0:
            output.mkdir(parents=True, exist_ok=True)
        synchronize()
        mine = [b for b in range(total) if b % world == rank]
        with torch.inference_mode():
            for block in tqdm(mine, desc="Queries (rank 0 share)", unit="block", disable=rank != 0):
                start, end = block * width, min((block + 1) * width, len(bench.queries))
                path = shard_dir / f"{start:06d}-{end:06d}.json"
                if path.is_file() and not args.clean:
                    with path.open(encoding="utf-8") as handle:
                        records = json.load(handle)
                    expected = [q.key for q in bench.queries[start:end]]
                    if [r["key"] for r in records] != expected:
                        raise ValueError(f"{path} holds different queries. Re-run with --clean.")
                    continue
                records = rank_batch(model, sides, bench, bench.queries[start:end], args)
                write_json(path, records)
        synchronize()
        if rank != 0:
            return
        records = []
        for block in range(total):
            start, end = block * width, min((block + 1) * width, len(bench.queries))
            with (shard_dir / f"{start:06d}-{end:06d}.json").open(encoding="utf-8") as handle:
                records.extend(json.load(handle))
        context = {"dataset": bench.dataset, "split": bench.split, "method_label": "Ours",
                   "query_scope": scope, "queries": len(records), "topk": args.topk,
                   "rerank_weight": args.rerank_weight, "protocol": PROTOCOL,
                   "scope_sha256": scope_signature(bench)}
        if bench.split == "val":
            write_json(output / "metrics.json", {**context, **summarize(bench.dataset, records)})
            print(json.dumps(summarize(bench.dataset, records)["metrics"], indent=2), flush=True)
        else:
            global_payload, subset_payload = cirr_submission(records)
            write_json(output / "recall.json", global_payload)
            write_json(output / "recall_subset.json", subset_payload)
            print(f"CIRR submissions: {output / 'recall.json'} and {output / 'recall_subset.json'}",
                  flush=True)


if __name__ == "__main__":
    main()
