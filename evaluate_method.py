"""Evaluate the coarse query plus the edit-scope verification on a benchmark split.

The protocol code is not rewritten here: ranking, reference masking, subset rank, recall and
the CIRR submission payload all come from metrics.py, exactly as in evaluate.py.

Three scores, one checkpoint:
  1. coarse  - one inner product against the whole gallery, keep the top K;
  2. verify  - part-level evidence for those K only: dustbin assignment, then four relative
               numbers (shape / content / over-edit / under-edit) through a zero-init readout;
  3. chord   - PACT's training-free term cos(q - q0, g - r), available as an orthogonal
               baseline so "+verify" can be shown on top of "+chord".
All terms are standardised inside the candidate pool before they are added, the same rule
training uses.

Example:
  python -m torch.distributed.run --standalone --nproc_per_node=8 -- evaluate_method.py \
    --dataset fashioniq --split val --topk 100 --rerank-weight 1.0 --chord-weight 0.5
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
from parts import assignment, change_stats, content_stats, duplicate_penalty, verify_stats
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
    parser.add_argument("--tag", default="ours",
                        help="Output subdirectory under eval/. Give each ablation its own tag "
                             "so runs never overwrite each other.")
    parser.add_argument("--baseline", choices=["none", "add", "text", "image"], default="none",
                        help="Score a zero-shot CLIP query instead of a checkpoint. Same "
                             "ranking code, same masking, same subset metric.")
    parser.add_argument("--baseline-scale", type=float, default=1.0,
                        help="Weight of the text vector in the additive query, i.e. "
                             "unit(x_r + scale * e_t). Tune it on val so the baseline is not "
                             "handicapped by an arbitrary 1.0.")
    parser.add_argument("--checkpoint", type=Path, help="Defaults to <run>/train/last.pt.")
    parser.add_argument("--batch-size", type=int, default=32, help="Queries per GPU forward.")
    parser.add_argument("--topk", type=int, default=100, help="Candidates that enter the rerank.")
    parser.add_argument("--rerank-weight", type=float, default=1.0)
    parser.add_argument("--chord-weight", type=float, default=0.0,
                        help="Weight of PACT's change-direction term (0 disables it).")
    parser.add_argument("--assignment", choices=["dustbin", "hard"], default="dustbin")
    parser.add_argument("--bin-cost", type=float, default=0.6)
    parser.add_argument("--propagation", choices=["on", "off"], default="on")
    parser.add_argument("--dup-threshold", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


class BaselineQuery:
    """Same call signature as the trained model, so the ranking code is untouched.

    add    unit(reference + text)  the CLIP4Cir additive assumption
    text   unit(text)              instruction only
    image  unit(reference)         reference only
    """

    def __init__(self, tower, mode, scale=1.0):
        self.tower = tower
        self.mode = mode
        self.scale = scale

    def __call__(self, reference, captions, device):
        if self.mode == "image":
            query = reference
            pooled = torch.zeros_like(reference)
        else:
            _, _, pooled = self.tower.encode_text(captions, device)
            query = pooled if self.mode == "text" else F.normalize(
                reference + self.scale * pooled, dim=-1)
        return F.normalize(query, dim=-1), None, None, pooled

    def describe(self):
        return f"Zero-shot CLIP | mode {self.mode} | scale {self.scale} | nothing trained"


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


def standardise(x):
    if x.shape[-1] < 2:
        raise ValueError("Need at least two candidates to standardise within the pool.")
    return (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True).clamp_min(1e-4)


def rank_batch(model, sides, bench, rows, args):
    """One metrics record per query, with the verification applied inside the top K."""
    device = sides.device
    references = F.normalize(sides.global_matrix[[sides.row[q.reference] for q in rows]])
    query, word, mask, pooled = model(references, [q.caption for q in rows], device)
    if args.chord_weight > 0:
        query0, _, _, _ = model(references, [""] * len(rows), device)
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

            combined = coarse[top]
            if k >= 2:
                ref_ptok, ref_desc, _ = sides.candidates([item.reference], args.split)
                cand_ptok, cand_desc, cand_cls = sides.candidates(picked, args.split)
                budget, propagate, semantics, _ = model.predict_scope(
                    word[i:i + 1], mask[i:i + 1], ref_ptok, ref_desc, pooled[i:i + 1])
                if args.propagation == "off":
                    propagate = torch.eye(budget.shape[-1], device=device)[None]
                wanted = torch.einsum("bkj,bj->bk", propagate, budget)

                cost = 1.0 - torch.einsum("bkd,bcmd->bckm",
                                          F.normalize(ref_desc, dim=-1),
                                          F.normalize(cand_desc, dim=-1))
                pi = assignment(cost, args.assignment, bin_cost=args.bin_cost)
                measured, _, _ = change_stats(cost, pi, args.bin_cost)
                content = content_stats(semantics, model.part(F.normalize(cand_ptok))[None], pi)
                rerank = model.edit.readout(
                    verify_stats(measured, wanted[:, None, :], content)).squeeze(-1)[0]
                combined = standardise(combined) + args.rerank_weight * standardise(rerank)

                if args.dup_threshold > 0:
                    ref_cls = F.normalize(sides.cls_matrix[[sides.row[item.reference]]])[None]
                    combined = combined - duplicate_penalty(
                        cand_cls[None], ref_cls, args.dup_threshold)[0]

                if args.chord_weight > 0:
                    moved_query = F.normalize(query[i] - query0[i], dim=-1)
                    moved_gallery = F.normalize(gallery[top] - references[i], dim=-1)
                    combined = combined + args.chord_weight * standardise(
                        moved_gallery @ moved_query)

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
    if args.baseline != "none":
        # A baseline has no module to run: one inner product, nothing to rerank.
        args.topk = 1
        args.rerank_weight = 0.0
    run_dir = experiment_dir(args)
    if args.tag in {"", ".", ".."} or Path(args.tag).name != args.tag:
        raise ValueError("--tag must be a single directory name")
    label = args.tag if args.baseline == "none" else f"clip_baseline-{args.baseline}"
    if args.baseline != "none" and args.baseline_scale != 1.0:
        # Sweeping the additive weight must not overwrite the alpha=1 result.
        label = f"{label}-s{args.baseline_scale:g}"
    stage = run_dir / "eval" / label / args.split
    scope = f"first-{args.limit}" if args.limit else "all"
    output = stage / scope
    shard_dir = output / "rankings"

    with distributed() as runtime:
        rank, world, device = runtime
        bench = load_split(args.data_root, args.dataset, args.split, args.limit, rank == 0)
        clip = ClipTower(args.clip_path, need_text=True, need_vision=False).to(device)
        if args.baseline == "none":
            checkpoint = args.checkpoint or (run_dir / "train" / "last.pt")
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing checkpoint {checkpoint}. Run train_method.py "
                                        "first, or pass --baseline to score zero-shot CLIP.")
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            model = OursModel(clip, train_text=payload["args"]["trainable"] == "text").to(device)
            model.load_trainable_state(payload["weights"])
        else:
            model = BaselineQuery(clip.eval(), args.baseline, args.baseline_scale)
        if hasattr(model, "eval"):
            model.eval()
        if rank == 0:
            print(model.describe(), flush=True)
            print(f"Eval | {bench.dataset}/{bench.split} | {len(bench.queries)} queries | "
                  f"topk {args.topk} | rerank {args.rerank_weight} | "
                  f"chord {args.chord_weight} | {world} GPU(s) | {output}", flush=True)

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
                   "rerank_weight": args.rerank_weight, "chord_weight": args.chord_weight,
                   "baseline": args.baseline, "baseline_scale": args.baseline_scale,
                   "tag": args.tag,
                   "assignment": args.assignment, "propagation": args.propagation,
                   "protocol": PROTOCOL, "scope_sha256": scope_signature(bench)}
        if bench.split == "val":
            write_json(output / "metrics.json", {**context, **summarize(bench.dataset, records)})
            print(json.dumps(summarize(bench.dataset, records)["metrics"], indent=2), flush=True)
        else:
            global_payload, subset_payload = cirr_submission(records)
            write_json(output / "recall.json", {**context, **global_payload})
            write_json(output / "recall_subset.json", {**context, **subset_payload})
            print(json.dumps(global_payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
