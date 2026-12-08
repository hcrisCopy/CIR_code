"""Does a *differenced* MaxSim close the gap that every absolute score failed to close?

Task argument. In text-to-image retrieval the instruction describes the whole target, so
comparing it to the image is meaningful. In composed retrieval the instruction describes a
*displacement* -- "make it longer", "remove the logo" -- whose size depends on what the
reference already looks like. Every score tried so far ignored that: they compared the
candidate to the reference (dustbin mass, inlier ratio, routing, VLAD) and were therefore
rewarded for "looking like the reference", not for "being the reference with the requested
edit".

Form. Generalising SCAN's region-word alignment from "word <-> region" to "word <-> how the
region changed":

    s(q, c) = sum_i [ max_j cos(w_i, c_j) - max_k cos(w_i, r_k) ]

The first term asks how well the candidate can satisfy word i; the second asks how well the
reference *already* satisfies it. Subtracting the baseline is the reading ("how much is already
there"), so a satisfied attribute contributes little and an unsatisfied one contributes a lot --
the behaviour a learned magnitude head was previously asked to discover.

It also fixes a defect FILIP states about plain MaxSim: token-wise max can be exploited by an
accidental local match or background texture. In the differenced form that accident appears in
both terms and cancels. This is why the honest comparison is against the non-differenced
MaxSim on the identical candidate set, not against zero-shot CLIP alone.

Where DINOv3 enters. `c_j` / `r_k` are CLIP patch tokens pooled inside a DINOv3 part, so both
sides live in the CLIP space and nothing is compared across models. What DINOv3 supplies is the
*index set* the max runs over: 8 parts instead of 256 patches, which is what makes the max
robust to a single lucky patch. No part-to-part correspondence is needed -- the subtraction
handles the reference side -- which is why this avoids the 8x8 routing, change-magnitude and
inlier statistics that all failed.

Channels, all on the same full gallery with the reference removed:
  coarse    zero-shot CLIP query unit(x_r + e_t)
  maxsim    sum_i max_j cos(w_i, c_j)                  no differencing, part level
  diff      sum_i [max_j cos(w_i, c_j) - max_k cos(w_i, r_k)]     the proposal
  diff_mean same but mean instead of max over parts    is the max doing anything

  python analysis/probe_diffmax.py --dataset cirr --split val --queries 500
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import assets  # noqa: E402
from backbone import ClipTower  # noqa: E402
from data import load_split  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--split", default="val")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=Path("../CIR_data/assets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis"))
    parser.add_argument("--clip-path", type=Path,
                        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--queries", type=int, default=500,
                        help="0 evaluates every query of the split.")
    return parser.parse_args()


class PartBank:
    """CLIP patch tokens pooled inside eight DINOv3 parts, plus the CLIP global vector."""

    def __init__(self, root, dataset, split):
        part_dir = assets.split_dir(root, dataset, "part", split)
        self.ids = assets.read_index(part_dir)
        self.row = assets.row_of(self.ids)
        tokens = np.array(assets.open_rows(part_dir, "ptok", len(self.ids)))
        self.parts = F.normalize(torch.from_numpy(tokens).float(), dim=-1)

        global_dir = assets.split_dir(root, dataset, "global", split)
        if assets.read_index(global_dir) != self.ids:
            raise ValueError("global and part assets disagree on the image index.")
        vectors = np.array(assets.open_rows(global_dir, "global", len(self.ids)))
        self.vectors = F.normalize(torch.from_numpy(vectors).float(), dim=-1)

    def __len__(self):
        return len(self.ids)


def recall(ranks_of_target, k):
    return float((ranks_of_target < k).float().mean())


def main():
    args = parse_args()
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bank = PartBank(args.assets_root, args.dataset, args.split)
    bench = load_split(args.data_root, args.dataset, args.split, 0, True)
    if set(bank.ids) != set(bench.image_paths):
        raise ValueError(f"{args.split} assets cover {len(bank.ids)} images but the split has "
                         f"{len(bench.image_paths)}; re-run extract.py for this split.")

    # [N*P, D] once, so each query is a single matmul.
    flat = bank.parts.reshape(-1, bank.parts.shape[-1])
    parts = bank.parts.shape[1]
    index = {name: i for i, name in enumerate(bank.ids)}

    queries = [query for query in bench.queries if query.target is not None]
    if args.queries > 0:
        step = max(1, len(queries) // args.queries)
        queries = queries[::step][:args.queries]

    tower = ClipTower(args.clip_path, need_text=True, need_vision=False).to(device).eval()
    with torch.inference_mode():
        encoded = tower.encode_text([query.caption for query in queries], device)
    words, masks, pooled = encoded[0].cpu(), encoded[1].cpu(), encoded[2].cpu()
    print(f"Queries | {len(queries)} | gallery | {len(bank)} images | parts {parts}", flush=True)

    collected = {name: [] for name in ("coarse", "maxsim", "diff", "diff_mean")}
    for position, query in enumerate(queries):
        allowed = torch.zeros(len(bank), dtype=torch.bool)
        allowed[[index[name] for name in bench.galleries[query.category]]] = True
        allowed[index[query.reference]] = False
        target_at = index[query.target]

        # Only the real tokens: padding would add a constant to every candidate, harmless for
        # ranking within a query but it muddies the baseline term.
        word = words[position][masks[position].bool()]
        word = F.normalize(word, dim=-1)
        if len(word) == 0:
            raise ValueError(f"{query.key} has an empty caption.")

        similarity = word @ flat.T                       # [T, N*P]
        similarity = similarity.reshape(len(word), len(bank), parts)
        baseline = (word @ bank.parts[index[query.reference]].T).max(-1).values   # [T]

        channels = {
            "coarse": bank.vectors @ F.normalize(
                bank.vectors[index[query.reference]] + pooled[position], dim=-1),
            "maxsim": similarity.max(-1).values.sum(0),
            "diff": (similarity.max(-1).values - baseline[:, None]).sum(0),
            "diff_mean": (similarity.mean(-1) - baseline[:, None]).sum(0),
        }
        for name, scores in channels.items():
            masked = scores.masked_fill(~allowed, float("-inf"))
            collected[name].append(int((masked > masked[target_at]).sum()))

    report = {"dataset": args.dataset, "split": args.split, "queries": len(queries),
              "gallery": len(bank), "parts": parts}
    for name, ranks_of_target in collected.items():
        tensor = torch.tensor(ranks_of_target, dtype=torch.float)
        report[name] = {"r@1": recall(tensor, 1), "r@5": recall(tensor, 5),
                        "r@10": recall(tensor, 10), "median_rank": float(tensor.median())}
    report["lift_over_coarse"] = {key: report["diff"][key] - report["coarse"][key]
                                  for key in ("r@1", "r@5", "r@10")}
    report["lift_over_maxsim"] = {key: report["diff"][key] - report["maxsim"][key]
                                  for key in ("r@1", "r@5", "r@10")}

    output = Path(args.output_root) / "probe_diffmax" / args.dataset
    output.mkdir(parents=True, exist_ok=True)
    with (output / "report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    print(f"Written: {output}", flush=True)


if __name__ == "__main__":
    main()
