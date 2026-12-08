"""Can the learned reader overfit a small set? Answer that before training anything big.

200 training queries, each with its target plus a handful of negatives, DINOv3 and the text
tower both frozen. Only the reader is trained. If the module cannot drive the training AUC to
~0.9 here, the architecture or the loss is wrong and no amount of data will fix it; if it can,
the question becomes generalisation, which is a normal experiment.

Negatives come from the shortlist when it exists, otherwise they are mined on the fly with the
same proxy query the shortlist builder uses (unit(reference) + unit(text)), so this script has
no dependency on an earlier step.

  python analysis/overfit_reader.py --dataset cirr --queries 200 --steps 400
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
from reader import CoReader, itm_loss  # noqa: E402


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
    parser.add_argument("--negatives", type=int, default=8)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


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


def load_global(root, dataset, split):
    directory = assets.split_dir(root, dataset, "global", split)
    ids = assets.read_index(directory)
    matrix = torch.from_numpy(assets.open_rows(directory, "global", len(ids))[...].astype("float32"))
    return F.normalize(matrix, dim=-1), assets.row_of(ids)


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


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bench = load_split(args.data_root, args.dataset, "train", 0, True)
    queries = [query for query in bench.queries if query.target is not None][:args.queries]

    tower = ClipTower(args.clip_path, need_text=True, need_vision=False).to(device).eval()
    with torch.inference_mode():
        encoded = tower.encode_text([query.caption for query in queries], device)
    words = [tensor.cpu() for tensor in encoded[0]]
    masks = [tensor.cpu() for tensor in encoded[1]]
    pooled = [tensor.cpu() for tensor in encoded[2]]

    shortlist_path = Path(args.shortlist_root, args.dataset, "train.json")
    if shortlist_path.is_file():
        with shortlist_path.open(encoding="utf-8") as handle:
            known = {row["key"]: row for row in json.load(handle)["queries"]}
        rows = [known[query.key] for query in queries if query.key in known]
        queries = [query for query in queries if query.key in known]
        source = "shortlist"
    else:
        vectors, row = load_global(args.assets_root, args.dataset, "train")
        position = {category: {name: i for i, name in enumerate(names)}
                    for category, names in bench.galleries.items()}
        rows = mine(queries, pooled, bench.galleries, position, vectors, row, args.negatives)
        source = "mined"
    items = [{**row, "caption": query.caption,
              "negatives": row["negatives"][:args.negatives]}
             for row, query in zip(rows, queries)]
    print(f"Overfit | {args.dataset} | {len(items)} queries | negatives from {source} | "
          f"{args.negatives} each", flush=True)

    bank = PatchBank(args.assets_root, args.dataset, "train")
    reader = CoReader().to(device)
    optimizer = torch.optim.AdamW(reader.parameters(), lr=args.lr, weight_decay=0.01)
    labels = np.array([1] + [0] * args.negatives, dtype=bool)

    history, best = [], 0.0
    pointer = 0
    for step in range(args.steps):
        indices = [(pointer + i) % len(items) for i in range(args.batch_size)]
        pointer = (pointer + args.batch_size) % len(items)
        block = [items[i] for i in indices]
        reference = bank([item["reference"] for item in block]).to(device)
        candidate = torch.stack([bank([item["positive"], *item["negatives"]])
                                 for item in block]).to(device)
        word, mask = collate(words, masks, indices)
        score = reader(reference, candidate, word.to(device), mask.to(device))
        loss = itm_loss(score)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % 20 == 0:
            print(f"step {step + 1} | loss {loss.item():.4f}", flush=True)
        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            with torch.no_grad():
                table = scores_for(reader, bank, words, masks, items, args.batch_size, device)
            values = table.numpy().reshape(-1)
            folded = np.repeat(labels[None], len(items), axis=0).reshape(-1)
            current = auc(values, folded)
            best = max(best, current)
            history.append({"step": step + 1, "loss": round(loss.item(), 4),
                            "train_auc": round(current, 4)})
            print(f"step {step + 1} | train AUC {current:.4f}", flush=True)

    output = Path(args.output_root) / "overfit_reader" / args.dataset
    output.mkdir(parents=True, exist_ok=True)
    summary = {"dataset": args.dataset, "queries": len(items), "negatives": args.negatives,
               "negatives_from": source, "steps": args.steps,
               "best_train_auc": round(best, 4), "history": history}
    with (output / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2), flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(1, 2, figsize=(8.4, 3.2))
    axis[0].plot([row["step"] for row in history], [row["loss"] for row in history], marker="o")
    axis[0].set_xlabel("step")
    axis[0].set_ylabel("loss")
    axis[0].grid(alpha=0.3)
    axis[1].plot([row["step"] for row in history], [row["train_auc"] for row in history],
                 marker="s", color="tab:green")
    axis[1].axhline(0.9, color="grey", ls="--", lw=1)
    axis[1].set_xlabel("step")
    axis[1].set_ylabel("train AUC")
    axis[1].grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(output / "overfit.png", dpi=140)
    print(f"Written: {output}", flush=True)


if __name__ == "__main__":
    main()
