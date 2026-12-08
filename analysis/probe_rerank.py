"""Does a text-conditioned rerank survive the "most similar distractor" test?

The previous probe showed that any score built from "how far the candidate moved from the
reference" is a reference-similarity detector in disguise: its AUC collapses once the
distractors are the CLIP-closest gallery images. So the last candidate mechanism is one whose
score never compares the candidate to the reference:

    words -> reference parts (attribution, CLIP)
    reference parts -> candidate parts (routing, DINO descriptors, index only)
    score = how well the words match the *routed* candidate parts (CLIP)

Two controls: `maxsim` (words against all candidate parts, no routing) and `noroute`
(words against the plain candidate parts, averaged). If `route` does not beat both under
similar mining, the rerank premise is dead and the method has to live in the query.

  python analysis/probe_rerank.py --dataset cirr --split val --mining similar
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import Reader, auc  # noqa: E402
from backbone import ClipTower  # noqa: E402
from data import load_split  # noqa: E402
from parts import assignment  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--split", default="val", choices=["train", "val", "test1"])
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=Path("../CIR_data/assets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis"))
    parser.add_argument("--clip-path", type=Path, default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--distractors", type=int, default=8)
    parser.add_argument("--mining", choices=["random", "similar"], default="similar")
    parser.add_argument("--tau", type=float, default=0.07)
    parser.add_argument("--assignment", choices=["dustbin", "hard"], default="dustbin")
    parser.add_argument("--bin-cost", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)
    bench = load_split(args.data_root, args.dataset, args.split, 0, True)
    reader = Reader(args, need=("ptok", "desc"), with_global=True)
    tower = ClipTower(args.clip_path, need_text=True, need_vision=False).to(device).eval()

    records, labels = [], []
    picked, batch = 0, 64
    pending = []
    for query in bench.queries:
        if picked >= args.queries:
            break
        if query.target is None:
            continue
        gallery = bench.galleries[query.category]
        pool = [n for n in gallery if n not in (query.reference, query.target)]
        if len(pool) < args.distractors:
            continue
        if args.mining == "similar":
            others = reader.nearest(query.reference, pool, args.distractors)
        else:
            others = [pool[i] for i in rng.choice(len(pool), args.distractors, replace=False)]
        pending.append((query, others))
        picked += 1

    for start in range(0, len(pending), batch):
        block = pending[start:start + batch]
        with torch.inference_mode():
            words, mask, pooled = tower.encode_text([q.caption for q, _ in block], device)
        # The asset reader answers on the host and the block is small: score on the CPU so
        # nothing has to be shuttled per query.
        words, mask, pooled = words.cpu(), mask.cpu(), pooled.cpu()
        for i, (query, others) in enumerate(block):
            reference_parts = reader.ptok([query.reference])[0]                  # [K,D]
            candidate_tokens = reader.ptok([query.target, *others])              # [C,K,D]
            candidate_desc = reader.desc([query.target, *others])                # [C,K,D]

            attribute = torch.einsum("kd,td->tk", reference_parts, words[i]) / args.tau
            attribute = attribute.softmax(-1) * mask[i][:, None]                 # [T,K]
            attribute = attribute / attribute.sum().clamp_min(1e-6)

            cost = 1.0 - torch.einsum("kd,cmd->ckm", reference_parts, candidate_desc)
            pi = assignment(cost, args.assignment, bin_cost=args.bin_cost)
            routed = torch.einsum("ckm,ckd->ckd", pi[..., :-1], candidate_tokens)

            similarity = torch.einsum("td,ckd->ckt", words[i], routed)
            route = (similarity * attribute.T[None]).sum((1, 2))
            plain = torch.einsum("td,ckd->ckt", words[i], candidate_tokens)
            maxsim = (plain * mask[i][None, None, :]).sum(-1).amax(-1)
            noroute = (plain * mask[i][None, None, :]).sum(-1).mean(-1)
            # Baseline scores from the CLIP side, so the rerank is judged by its margin
            # over the coarse ranking rather than in isolation.
            reference_vector = reader.vectors([query.reference])[0]
            candidate_vector = reader.vectors([query.target, *others])
            reference_only = candidate_vector @ reference_vector
            proxy = candidate_vector @ F.normalize(reference_vector + pooled[i], dim=-1)
            records.append(torch.stack([route, maxsim, noroute, reference_only, proxy],
                                       dim=-1).cpu().numpy())
            labels.append(np.array([1] + [0] * len(others)))

    labels = np.concatenate(labels).astype(bool)
    scores = np.concatenate(records)
    names = ("route", "maxsim", "noroute", "reference_only", "proxy")
    report = {"dataset": args.dataset, "split": args.split, "mining": args.mining,
              "queries": picked, "distractors": args.distractors,
              "auc": {name: round(auc(scores[:, j], labels), 4)
                      for j, name in enumerate(names)}}
    output = Path(args.output_root) / "probe_rerank" / args.dataset / args.split
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"report_{args.mining}.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, indent=2), flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(4.6, 3.2))
    colours = ["tab:blue", "tab:grey", "tab:grey", "tab:red", "tab:orange"]
    axis.bar(list(names), [report["auc"][name] for name in names], color=colours)
    axis.axhline(0.5, color="black", lw=1, ls="--")
    axis.set_ylim(0.3, 1.0)
    axis.set_ylabel("AUC (target vs distractors)")
    axis.set_title(f"text-conditioned rerank, {args.mining} mining")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(output / f"probe_{args.mining}.png", dpi=140)
    print(f"Written: {output}", flush=True)


if __name__ == "__main__":
    main()
