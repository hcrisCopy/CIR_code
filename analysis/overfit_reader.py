"""Can the learned reader generalise, or does it only memorise the training set?

Two numbers per check point: AUC on the training queries, and AUC on a disjoint holdout of
validation queries scored with fresh negatives. The gap is the answer. A module that reaches
1.0 on 30 training queries and 0.55 on holdout has learned nothing transferable, and more
training will not fix that.

Top-1 is reported next to AUC because it is the quantity the retriever actually needs, and
its indifference point is 1/(1+negatives) rather than 0.5. The loss is a single listwise
cross-entropy, so a healthy run starts at log(1+negatives) and only goes down.

Negatives come from the shortlist when it exists for the split, otherwise they are mined with
the same proxy query the shortlist builder uses (unit(reference) + unit(text)).

  python analysis/overfit_reader.py --dataset cirr --queries 200 --steps 400
  python analysis/overfit_reader.py --dataset cirr --queries 1000 --steps 300 --holdout 200
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import assets  # noqa: E402
from backbone import ClipTower  # noqa: E402
from common import auc  # noqa: E402
from data import load_split  # noqa: E402
from reader import CoReader, listwise_loss  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=Path("../CIR_data/assets"))
    parser.add_argument("--shortlist-root", type=Path, default=Path("../CIR_data/shortlists"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis"))
    parser.add_argument("--clip-path", type=Path, default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--holdout", type=int, default=0,
                        help="Validation queries scored at every check point. 0 disables.")
    parser.add_argument("--negatives", type=int, default=8)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=100,
                        help="Linear warm-up steps; 3e-4 without it destabilises the head.")
    parser.add_argument("--dropout", type=float, default=0.0,
                        help="0 for the memorisation test; raise it for real training.")
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def top1(table):
    """Share of queries whose best-scoring candidate is the target (column 0)."""
    return float((table.argmax(-1) == 0).float().mean())


class PatchBank:
    """Frozen DINOv3 last-layer patches, one row per image of the split."""

    def __init__(self, root, dataset, split):
        directory = assets.split_dir(root, dataset, "raw", split)
        self.ids = assets.read_index(directory)
        self.row = assets.row_of(self.ids)
        path = directory / "dpatch_last.f16"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; run extract.py --stage raw first.")
        self.tokens = assets.open_rows(directory, "dpatch_last", len(self.ids))

    def __call__(self, names):
        rows = [self.row[name] for name in names]
        return torch.from_numpy(np.stack([self.tokens[r] for r in rows]).astype("float32"))


def mine(queries, pooled, galleries, position, vectors, row, count):
    """Top-k gallery images by the proxy query unit(reference) + unit(text)."""
    out = []
    for index, query in enumerate(queries):
        names = galleries[query.category]
        located = position[query.category]
        score = vectors[[row[n] for n in names]] @ F.normalize(
            vectors[row[query.reference]] + pooled[index], dim=-1)
        score[located[query.reference]] = -1e9
        score[located[query.target]] = -1e9
        top = torch.topk(score, min(count, len(names) - 2)).indices.cpu().tolist()
        out.append({"key": query.key, "reference": query.reference,
                    "positive": query.target, "negatives": [names[j] for j in top]})
    return out


def prepare(args, split, count, tower, device):
    """Queries, captions and negatives for one split."""
    # Let load_split do the truncation: it round-robins across FashionIQ categories, while
    # slicing the returned list here would silently keep only the first category.
    bench = load_split(args.data_root, args.dataset, split, count, True)
    queries = [query for query in bench.queries if query.target is not None]
    with torch.inference_mode():
        encoded = tower.encode_text([query.caption for query in queries], device)
    words = [tensor.cpu() for tensor in encoded[0]]
    masks = [tensor.cpu() for tensor in encoded[1]]
    pooled = [tensor.cpu() for tensor in encoded[2]]

    shortlist = Path(args.shortlist_root, args.dataset, f"{split}.json")
    if shortlist.is_file():
        with shortlist.open(encoding="utf-8") as handle:
            known = {row["key"]: row for row in json.load(handle)["queries"]}
        keep = [i for i, query in enumerate(queries) if query.key in known]
        queries = [queries[i] for i in keep]
        words, masks = [words[i] for i in keep], [masks[i] for i in keep]
        rows, source = [known[query.key] for query in queries], "shortlist"
    else:
        directory = assets.split_dir(args.assets_root, args.dataset, "global", split)
        ids = assets.read_index(directory)
        row = assets.row_of(ids)
        vectors = F.normalize(torch.from_numpy(
            assets.open_rows(directory, "global", len(ids))[...].astype("float32")), dim=-1)
        position = {category: {name: i for i, name in enumerate(names)}
                    for category, names in bench.galleries.items()}
        rows = mine(queries, pooled, bench.galleries, position, vectors, row, args.negatives)
        source = "mined"

    items = [{**row, "caption": query.caption,
              "negatives": row["negatives"][:args.negatives]}
             for row, query in zip(rows, queries)]
    keep = [i for i, item in enumerate(items) if len(item["negatives"]) >= 2]
    items = [items[i] for i in keep]
    words, masks = [words[i] for i in keep], [masks[i] for i in keep]
    return items, words, masks, source


def collate(words, masks, indices):
    """Pad the selected captions to the longest one in the batch."""
    chosen = [words[i] for i in indices]
    longest = max(item.shape[0] for item in chosen)
    width = chosen[0].shape[-1]
    padded = torch.zeros(len(chosen), longest, width)
    mask = torch.zeros(len(chosen), longest, dtype=torch.bool)
    for row, item in enumerate(chosen):
        padded[row, :item.shape[0]] = item
        mask[row, :item.shape[0]] = masks[indices[row]]
    return padded, mask


def scores_for(reader, bank, words, masks, items, batch_size, device):
    reader.eval()
    output = []
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            block = items[start:start + batch_size]
            reference = bank([item["reference"] for item in block]).to(device)
            candidate = torch.stack([bank([item["positive"], *item["negatives"]])
                                     for item in block]).to(device)
            word, mask = collate(words, masks, list(range(start, start + len(block))))
            output.append(reader(reference, candidate, word.to(device), mask.to(device)).cpu())
    reader.train()
    return torch.cat(output, 0)


def register(table, negatives):
    values = table.numpy().reshape(-1)
    labels = np.array([1] + [0] * negatives, dtype=bool)
    return auc(values, np.repeat(labels[None], len(table), axis=0).reshape(-1))


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tower = ClipTower(args.clip_path, need_text=True, need_vision=False).to(device).eval()
    items, words, masks, source = prepare(args, "train", args.queries, tower, device)
    holdout = prepare(args, "val", args.holdout, tower, device) if args.holdout > 0 else None
    print(f"Reader | {args.dataset} | train {len(items)} queries | negatives from {source} | "
          f"holdout {len(holdout[0]) if holdout else 0}", flush=True)

    train_bank = PatchBank(args.assets_root, args.dataset, "train")
    holdout_bank = PatchBank(args.assets_root, args.dataset, "val") if holdout else None
    reader = CoReader(dropout=args.dropout).to(device)
    # Decay only matrices. The learnable queries and every bias / norm scale are excluded:
    # decaying the queries pulls them to zero, which quietly disables the mechanism.
    decay = [p for n, p in reader.named_parameters() if n != "query" and p.ndim > 1]
    no_decay = [p for n, p in reader.named_parameters() if n == "query" or p.ndim <= 1]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    warmup = max(1, min(args.warmup, max(1, args.steps // 10)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / warmup))

    history, best = [], 0.0
    pointer = 0
    for step in range(args.steps):
        indices = [(pointer + i) % len(items) for i in range(args.batch_size)]
        pointer = (pointer + args.batch_size) % len(items)
        block = [items[i] for i in indices]
        reference = train_bank([item["reference"] for item in block]).to(device)
        candidate = torch.stack([train_bank([item["positive"], *item["negatives"]])
                                 for item in block]).to(device)
        word, mask = collate(words, masks, indices)
        score = reader(reference, candidate, word.to(device), mask.to(device))
        loss = listwise_loss(score)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if (step + 1) % 20 == 0:
            print(f"step {step + 1} | loss {loss.item():.4f}", flush=True)
        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            train_table = scores_for(reader, train_bank, words, masks, items,
                                     args.batch_size, device)
            train_auc = register(train_table, args.negatives)
            train_top1 = top1(train_table)
            held = held_top1 = None
            if holdout:
                holdout_table = scores_for(reader, holdout_bank, holdout[1], holdout[2],
                                           holdout[0], args.batch_size, device)
                held = register(holdout_table, args.negatives)
                held_top1 = top1(holdout_table)
            best = max(best, train_auc if held is None else held)
            history.append({"step": step + 1, "loss": round(loss.item(), 4),
                            "train_auc": round(train_auc, 4), "train_top1": round(train_top1, 4),
                            "holdout_auc": None if held is None else round(held, 4),
                            "holdout_top1": None if held_top1 is None else round(held_top1, 4)})
            print(f"step {step + 1} | loss {loss.item():.4f} | train AUC {train_auc:.4f} "
                  f"top1 {train_top1:.3f}"
                  + (f" | holdout AUC {held:.4f} top1 {held_top1:.3f}"
                     if held is not None else ""), flush=True)

    output = Path(args.output_root) / "overfit_reader" / args.dataset
    output.mkdir(parents=True, exist_ok=True)
    summary = {"dataset": args.dataset, "queries": len(items), "negatives": args.negatives,
               "negatives_from": source, "steps": args.steps,
               "holdout": len(holdout[0]) if holdout else 0,
               "best": round(best, 4), "history": history}
    with (output / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2), flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(1, 2, figsize=(8.6, 3.2))
    axis[0].plot([row["step"] for row in history], [row["loss"] for row in history], marker="o")
    axis[0].set_xlabel("step")
    axis[0].set_ylabel("loss")
    axis[0].grid(alpha=0.3)
    axis[1].plot([row["step"] for row in history], [row["train_auc"] for row in history],
                 marker="s", label="train")
    if holdout:
        axis[1].plot([row["step"] for row in history], [row["holdout_auc"] for row in history],
                     marker="^", label="holdout")
    axis[1].axhline(0.5, color="grey", ls="--", lw=1)
    axis[1].set_xlabel("step")
    axis[1].set_ylabel("AUC")
    axis[1].legend()
    axis[1].grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(output / "overfit.png", dpi=140)
    print(f"Written: {output}", flush=True)


if __name__ == "__main__":
    main()
