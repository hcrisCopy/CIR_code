"""Does the learned reader carry information beyond the coarse score, and does it transfer?

Every check point reports five numbers, because a reader AUC on its own cannot be read:

  reader_auc    the module's own ranking quality on 1 target + N negatives
  coarse_auc    unit(reference) + unit(text) on the *same* candidates -- the control
  ref_auc       cos(reference, candidate) on the same candidates -- the shortcut baseline
  top1          share of queries whose best-scoring candidate is the target
  corr_ref      Pearson correlation between the reader score and ref_auc's score

If corr_ref is high the module has simply re-learned "is it close to the reference", which is
the shortcut that sank every hand-designed statistic. If coarse_auc is above reader_auc the
module is actively harmful. Only reader_auc > coarse_auc with moderate corr_ref counts as a
gain, and only a holdout that follows the training curve tells transfer from memorisation.

The loss is a single listwise cross-entropy, so a healthy run starts at log(1+negatives) and
only goes down; a loss that sits above that value means something else is dominating.

Negatives come from the shortlist when it exists for the split, otherwise they are mined with
the same proxy query the shortlist builder uses (unit(reference) + unit(text)).

  python analysis/overfit_reader.py --dataset fashioniq --queries 2000 --steps 2000 --holdout 400
  python analysis/overfit_reader.py --dataset cirr --queries 2000 --steps 2000 --holdout 400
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
    parser.add_argument("--clip-path", type=Path,
                        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--queries", type=int, default=2000)
    parser.add_argument("--holdout", type=int, default=400,
                        help="Validation queries scored at every check point. 0 disables.")
    parser.add_argument("--negatives", type=int, default=8)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup", type=int, default=100,
                        help="Linear warm-up steps; a cold 2e-4 on a zero-init head is unstable.")
    parser.add_argument("--dropout", type=float, default=0.0,
                        help="0 for the memorisation test; raise it for real training.")
    parser.add_argument("--space", choices=["dino", "clip"], default="dino",
                        help="Which frozen patch tensor feeds the reader. 'clip' is the control: "
                             "same code, same shapes (both project to 1024), different encoder. "
                             "If the two score the same, DINOv3 adds nothing here and only its "
                             "partition and instance fingerprint are worth keeping.")
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def top1(table):
    """Share of queries whose best-scoring candidate is the target (column 0)."""
    return float((table.argmax(-1) == 0).float().mean())


def correlation(left, right):
    """Pearson correlation between two score tables, flattened."""
    a = left.reshape(-1) - left.mean()
    b = right.reshape(-1) - right.mean()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-8))


class PatchBank:
    """Frozen patch tokens, one row per image of the split.

    dino -> DINOv3 last layer, 441 tokens (finer grid, geometry-oriented)
    clip -> CLIP last layer, 256 tokens (coarser grid, language-aligned)
    Both are 1024-d after projection, so switching only changes the memory the reader reads.
    """

    def __init__(self, root, dataset, split, space="dino"):
        directory = assets.split_dir(root, dataset, "raw", split)
        name = "dpatch_last" if space == "dino" else "cpatch"
        self.ids = assets.read_index(directory)
        self.row = assets.row_of(self.ids)
        path = directory / f"{name}.f16"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; run extract.py --stage raw first.")
        self.tokens = assets.open_rows(directory, name, len(self.ids))

    def __call__(self, names):
        rows = [self.row[name] for name in names]
        return torch.from_numpy(np.stack([self.tokens[r] for r in rows]).astype("float32"))


class CoarseBank:
    """Frozen CLIP global vectors, used for the two control scores."""

    def __init__(self, root, dataset, split):
        directory = assets.split_dir(root, dataset, "global", split)
        ids = assets.read_index(directory)
        self.row = assets.row_of(ids)
        vectors = assets.open_rows(directory, "global", len(ids))[...].astype("float32")
        self.vectors = F.normalize(torch.from_numpy(np.array(vectors)), dim=-1)

    def __call__(self, names):
        return self.vectors[[self.row[name] for name in names]]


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
        picked = [names[j] for j in top]
        group = set(query.group)
        out.append({"key": query.key, "reference": query.reference,
                    "positive": query.target, "negatives": picked,
                    # A negative that shares the reference is the same kind of object as the
                    # positive -- "the reference, edited" -- and can only be rejected by
                    # understanding the instruction. Splitting the two groups is what tells a
                    # module that reads the instruction apart from one that only measures
                    # "how close is this to the reference".
                    "same_group": [name in group for name in picked]})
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
        words = [words[i] for i in keep]
        masks = [masks[i] for i in keep]
        pooled = [pooled[i] for i in keep]
        rows = [{**known[query.key],
                 "same_group": [name in set(query.group)
                                for name in known[query.key]["negatives"]]}
                for query in queries]
        source = "shortlist"
    else:
        directory = assets.split_dir(args.assets_root, args.dataset, "global", split)
        ids = assets.read_index(directory)
        row = assets.row_of(ids)
        vectors = F.normalize(torch.from_numpy(np.array(
            assets.open_rows(directory, "global", len(ids))[...].astype("float32"))), dim=-1)
        position = {category: {name: i for i, name in enumerate(names)}
                    for category, names in bench.galleries.items()}
        rows = mine(queries, pooled, bench.galleries, position, vectors, row, args.negatives)
        source = "mined"

    items = [{**row, "caption": query.caption, "pooled": pooled[i],
              "negatives": row["negatives"][:args.negatives],
              "same_group": row.get("same_group",
                                    [False] * len(row["negatives"]))[:args.negatives]}
             for i, (row, query) in enumerate(zip(rows, queries))]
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


def scores_for(reader, patches, coarse, words, masks, items, batch_size, device):
    """Reader score plus two control scores on exactly the same candidate set."""
    reader.eval()
    reader_out, coarse_out, ref_out = [], [], []
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            block = items[start:start + batch_size]
            picks = list(range(start, start + len(block)))
            reference = patches([item["reference"] for item in block]).to(device)
            names = [[item["positive"], *item["negatives"]] for item in block]
            candidate = torch.stack([patches(row) for row in names]).to(device)
            word, mask = collate(words, masks, picks)
            reader_out.append(reader(reference, candidate, word.to(device),
                                     mask.to(device)).cpu())

            # Controls: the same candidates, scored without the module.
            ref_vector = coarse([item["reference"] for item in block]).to(device)
            cand_vector = torch.stack([coarse(row) for row in names]).to(device)
            pooled = torch.stack([item["pooled"] for item in block]).to(device)
            proxy = F.normalize(ref_vector + pooled, dim=-1)
            coarse_out.append((cand_vector @ proxy[..., None]).squeeze(-1).cpu())
            ref_out.append((cand_vector @ ref_vector[..., None]).squeeze(-1).cpu())
    reader.train()
    return torch.cat(reader_out), torch.cat(coarse_out), torch.cat(ref_out)


def fmt(value):
    """Format a metric that may be absent (FashionIQ has no reference groups)."""
    return "n/a" if value is None else f"{value:.2f}"


def grouped_wins(table, items):
    """Positive-vs-negative win rate, split by whether the negative shares the reference.

    0.5 is chance. A module that only compares candidate to reference scores near 0.5 on the
    same-group negatives and near 1.0 on the cross-group ones; a module that reads the
    instruction has to lift both.
    """
    out = {}
    for name, wanted in (("same_group", True), ("cross_group", False)):
        wins = []
        for row, item in zip(table, items):
            flags = item["same_group"][:len(row) - 1]
            pick = [i for i, flag in enumerate(flags) if flag == wanted]
            if not pick:
                continue
            positive = row[0].item()
            wins.append(float((row[1:][pick].numpy() < positive).mean()))
        out[name] = float(np.mean(wins)) if wins else None
    return out


def register(table, negatives):
    values = table.numpy().reshape(-1)
    labels = np.array([1] + [0] * negatives, dtype=bool)
    return auc(values, np.repeat(labels[None], len(table), axis=0).reshape(-1))


def evaluate(reader, patches, coarse, part, negatives, batch_size, device):
    """Reader, coarse and reference-only metrics on one (items, words, masks) triple."""
    items, words, masks = part
    table, coarse_table, ref_table = scores_for(reader, patches, coarse, words, masks,
                                                items, batch_size, device)
    stats = {"auc": register(table, negatives),
             "coarse": register(coarse_table, negatives),
             "refonly": register(ref_table, negatives),
             "top1": top1(table),
             "coarse_top1": top1(coarse_table),
             "corr_ref": correlation(table, ref_table)}
    stats.update(grouped_wins(table, items))
    return stats


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tower = ClipTower(args.clip_path, need_text=True, need_vision=False).to(device).eval()
    items, words, masks, source = prepare(args, "train", args.queries, tower, device)
    holdout = prepare(args, "val", args.holdout, tower, device) if args.holdout > 0 else None
    print(f"Reader | {args.dataset} | space {args.space} | train {len(items)} queries | "
          f"negatives from {source} | "
          f"holdout {len(holdout[0]) if holdout else 0} | "
          f"log(1+neg) = {np.log1p(args.negatives):.3f}", flush=True)

    train_bank = PatchBank(args.assets_root, args.dataset, "train", args.space)
    train_coarse = CoarseBank(args.assets_root, args.dataset, "train")
    holdout_bank = holdout_coarse = None
    if holdout:
        holdout_bank = PatchBank(args.assets_root, args.dataset, "val", args.space)
        holdout_coarse = CoarseBank(args.assets_root, args.dataset, "val")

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

    history, best_train, best_holdout = [], 0.0, 0.0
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
            train_stats = evaluate(reader, train_bank, train_coarse,
                                   (items, words, masks), args.negatives,
                                   args.batch_size, device)
            held = None
            if holdout:
                held = evaluate(reader, holdout_bank, holdout_coarse, holdout,
                                args.negatives, args.batch_size, device)
            best_train = max(best_train, train_stats["auc"])
            best_holdout = max(best_holdout, held["auc"] if held else 0.0)
            history.append({"step": step + 1, "loss": round(loss.item(), 4),
                            "train": train_stats, "holdout": held})
            print(f"step {step + 1} | loss {loss.item():.4f} "
                  f"| train reader {train_stats['auc']:.4f} coarse {train_stats['coarse']:.4f} "
                  f"ref {train_stats['refonly']:.4f} top1 {train_stats['top1']:.3f} "
                  f"corr {train_stats['corr_ref']:.2f} "
                  f"same {fmt(train_stats['same_group'])} "
                  f"cross {fmt(train_stats['cross_group'])}"
                  + (f" | holdout reader {held['auc']:.4f} coarse {held['coarse']:.4f} "
                     f"ref {held['refonly']:.4f} top1 {held['top1']:.3f} "
                     f"corr {held['corr_ref']:.2f} same {fmt(held['same_group'])} "
                     f"cross {fmt(held['cross_group'])}" if held else ""), flush=True)

    output = Path(args.output_root) / "overfit_reader" / args.dataset / args.space
    output.mkdir(parents=True, exist_ok=True)
    summary = {"dataset": args.dataset, "space": args.space,
               "queries": len(items), "negatives": args.negatives,
               "negatives_from": source, "steps": args.steps,
               "holdout": len(holdout[0]) if holdout else 0,
               "best_train": round(best_train, 4), "best_holdout": round(best_holdout, 4),
               "history": history}
    with (output / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2), flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(1, 2, figsize=(9.4, 3.2))
    steps = [row["step"] for row in history]
    axis[0].plot(steps, [row["loss"] for row in history], marker="o")
    axis[0].axhline(np.log1p(args.negatives), color="grey", ls="--", lw=1)
    axis[0].set_xlabel("step")
    axis[0].set_ylabel("loss")
    axis[0].set_title("listwise CE (dashed = log 1+n)")
    axis[0].grid(alpha=0.3)

    axis[1].plot(steps, [row["train"]["auc"] for row in history], marker="s",
                 label="train reader")
    axis[1].plot(steps, [row["train"]["coarse"] for row in history], ls=":", color="tab:grey",
                 label="train coarse")
    if holdout:
        axis[1].plot(steps, [row["holdout"]["auc"] for row in history], marker="^",
                     label="holdout reader")
        axis[1].plot(steps, [row["holdout"]["coarse"] for row in history], ls=":",
                     color="black", label="holdout coarse")
    axis[1].axhline(0.5, color="grey", ls="--", lw=1)
    axis[1].set_xlabel("step")
    axis[1].set_ylabel("AUC")
    axis[1].legend(fontsize=7)
    axis[1].grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(output / "overfit.png", dpi=140)
    print(f"Written: {output}", flush=True)


if __name__ == "__main__":
    main()
