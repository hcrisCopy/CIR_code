"""SCVER v2: inject DINOv3 dense evidence into a 2048-d global metric and score one inner product.

The previous version compressed each image to `slots x 128` and then matched with a maximum. Two
controls showed that was not a plumbing fault: training works (random init scores nothing), the
instruction is used (swapping it costs nine points of R@1), and the max-versus-mean matcher makes
no difference. The limitation was capacity, not the matcher.

This stage therefore keeps the whole candidate in 2048 dimensions:

    p_c = mean_i D_bar_{c,i}                     fixed, no parameters, cached once
    v_c = LN( q_c + alpha * W_D p_c )            q_c = mean_i V14_{c,i}, W_D: 192 -> 2048
    q   = LN( q_r + Delta([q0; h_edit; p_r; q_r]) )     Delta: 4416 -> 128 -> 2048, zero init
    s_G(c) = <q, v_c>                            one inner product, full gallery

`alpha = 0` is exactly "Qwen at 2048 dimensions with no DINO", so the ablation that decides whether
DINO adds anything is the same run with `--inject off`. Training is one loss, one backward pass and
one optimizer; the gallery vector is recomputed from the current `W_D` at every step, so there is no
stale candidate table and no frozen candidate branch.

Stages: `--stage prep` caches the two pooled matrices per split, `train` fits the metric, `eval`
ranks the complete validation gallery with `metrics.rank_query`.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from metrics import PROTOCOL, rank_query, scope_signature, summarize
from runtime import read_json, save_tensor, write_json
from sr_lka.features import load_tensor
from sr_lka.platonic.task_edit_tokens import load_task_edit_tokens
from scver.cache import DinoPatches, GridIndex, VisualTokens, evidence_inputs
from scver.data import legal_masks, query_batches
from scver.model import EditReader


POOL = "pool.pt"


def names_for(runs: Path, dataset: str, split: str) -> list[str]:
    if split == "val":
        # FashionIQ lists an image once per role it plays, so the recorded order repeats ids.
        listed = read_json(runs / "_checks/platonic_val_patches" / dataset / split
                          / "config.json")["images"]
        unique = list(dict.fromkeys(listed))
        if len(unique) != len(listed):
            print(f"gallery order repeats {len(listed) - len(unique)} ids; deduplicated", flush=True)
        return unique
    return read_json(runs / "_checks/platonic_native_patches" / dataset / "train"
                     / "complete.json")["ids"]


def token_path(runs: Path, dataset: str, split: str, layer: int) -> Path:
    """Pooled matrices are per depth: layer 14 and 28 must never overwrite each other."""
    return runs / "scver" / "pool" / dataset / f"layer-{layer}" / split


@torch.inference_mode()
def prep(args, device):
    """Cache the two fixed pooled matrices. One pass over the raw caches, reused by every epoch."""
    bench = load_split(args.data_root, args.dataset, args.split, show_progress=True)
    names = names_for(args.runs, args.dataset, args.split)
    visual = VisualTokens(args.runs, args.dataset, args.split, names, layer=args.layer)
    dino = DinoPatches(args.runs, args.dataset, args.split, names)
    grid = GridIndex(args.runs, args.dataset, args.split, bench, names)
    qwen_pool = torch.zeros((len(names), 2048), dtype=torch.float16)
    dino_pool = torch.zeros((len(names), dino.table.shape[-1]), dtype=torch.float16)
    done = torch.zeros(len(names), dtype=torch.bool)
    for group in visual.blocks_rows():
        ranked = sorted(group, key=lambda row: int(visual.lengths[row]))
        # Accumulate in FP32: a 1800-token sum of BF16/FP16 activations overflows a half.
        for start in range(0, len(ranked), 8):
            rows = torch.tensor(ranked[start:start + 8], dtype=torch.long)
            qwen, native, mask = evidence_inputs(visual, dino, grid, rows)
            weight = mask.to(torch.float32)[..., None]
            total = weight.sum(1).clamp_min(1.0)
            qwen_pool[rows] = ((qwen.float() * weight).sum(1) / total).half()
            dino_pool[rows] = ((native.float() * weight).sum(1) / total).half()
            done[rows] = True
    if not done.all():
        raise ValueError(f"{int((~done).sum())} images received no pooled vector")
    if not (torch.isfinite(qwen_pool.float()).all() and torch.isfinite(dino_pool.float()).all()):
        raise ValueError("Non-finite pooled vectors")
    destination = token_path(args.runs, args.dataset, args.split, args.layer)
    destination.mkdir(parents=True, exist_ok=True)
    save_tensor(destination / POOL, dict(names=names, qwen=qwen_pool, dino=dino_pool,
                                         qwen_dim=2048, dino_dim=int(dino_pool.shape[-1]),
                                         layer=args.layer))
    print(f"wrote {destination/POOL} {tuple(qwen_pool.shape)} {tuple(dino_pool.shape)}", flush=True)


class Metric(torch.nn.Module):
    """One global metric: DINO residual on the candidate side, edit residual on the query side."""

    def __init__(self, inject: bool, token_width=192, text_dim=128, factors=4, hidden=2048):
        super().__init__()
        self.inject = inject
        self.reader = EditReader(token_width, hidden, text_dim, factors)
        if inject:
            self.native = torch.nn.Linear(192, hidden, bias=False)
            self.alpha = torch.nn.Parameter(torch.tensor(0.1))
        self.update = torch.nn.Linear(2 * hidden + text_dim + 192, 128, bias=False)
        self.project = torch.nn.Linear(128, hidden, bias=False)
        torch.nn.init.zeros_(self.project.weight)

    def candidates(self, qwen_pool, dino_pool):
        if not self.inject:
            return F.normalize(qwen_pool.float(), dim=-1)
        return F.normalize(qwen_pool.float() + self.alpha * self.native(dino_pool.float()), dim=-1)

    def queries(self, reference_pool, terminal, edit, reference_native):
        joined = torch.cat((reference_pool.float(), terminal.float(), edit["edit"],
                            reference_native.float()), dim=-1)
        delta = self.project(F.gelu(self.update(joined)))
        return F.normalize(reference_pool.float() + delta, dim=-1)


def build(args, bench_split, device):
    bench = load_split(args.data_root, args.dataset, bench_split, show_progress=True)
    names = names_for(args.runs, args.dataset, bench_split)
    index = {n: i for i, n in enumerate(names)}
    pool = load_tensor(token_path(args.runs, args.dataset, bench_split, args.layer) / POOL)
    if pool["names"] != names:
        raise ValueError("Pooled vectors were written for a different image order")
    if int(pool["layer"]) != args.layer:
        raise ValueError(f"Pooled vectors are from depth {int(pool['layer'])}, not {args.layer}")
    directory = args.runs / "_checks" / "platonic_task_edit_tokens" / args.dataset / bench_split
    tokens = load_task_edit_tokens(directory, [q.key for q in bench.queries], device=device)
    lookup = torch.tensor([index[q.reference] for q in bench.queries], dtype=torch.long)
    return bench, names, index, pool["qwen"], pool["dino"], tokens, lookup


def train(args, device):
    bench, names, index, qwen_pool, dino_pool, tokens, references = build(args, "train", device)
    masks = legal_masks(bench, names, bench.queries, args.siblings)
    for key in ("allowed", "target", "reference"):
        masks[key] = masks[key].to(device)
    torch.manual_seed(args.seed)
    model = Metric(args.inject).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=args.weight_decay)
    qwen_pool, dino_pool = qwen_pool.to(device), dino_pool.to(device)
    references = references.to(device)
    count = min(len(bench.queries), args.limit or len(bench.queries))
    steps = math.ceil(count / args.batch)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / max(1, int(args.warmup * args.epochs * steps)))
        * 0.5 * (1 + math.cos(math.pi * step / max(1, args.epochs * steps))))
    tag = f"inject-{'on' if args.inject else 'off'}"
    destination = args.runs / "scver" / args.dataset / tag / args.run
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "config.json", dict(
        dataset=args.dataset, inject=bool(args.inject), seed=args.seed, lr=args.lr,
        weight_decay=args.weight_decay, epochs=args.epochs, batch=args.batch, warmup=args.warmup,
        tau=args.tau, limit=args.limit or 0, protocol=PROTOCOL, pool=POOL,
        layer=args.layer))
    history = []
    for epoch in range(args.epochs):
        model.train()
        total, seen = 0.0, 0
        bar = tqdm(query_batches(count, args.batch, args.seed + epoch), total=steps,
                   desc=f"{tag} epoch {epoch}")
        for rows in bar:
            rows = rows.to(device)
            # Rebuilt every step: the candidate vector depends on W_D, which is being trained.
            candidates = model.candidates(qwen_pool, dino_pool)
            late, early, text_mask = tokens.batch(rows)
            edit = model.reader(tokens.terminal[rows], qwen_pool[references[rows]], late, early,
                                text_mask)
            queries = model.queries(qwen_pool[references[rows]], tokens.terminal[rows], edit,
                                    dino_pool[references[rows]])
            scores = queries @ candidates.T
            allowed = masks["allowed"][rows]
            logits = (scores / args.tau).masked_fill(~allowed, -math.inf)
            loss = F.cross_entropy(logits, masks["target"][rows])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()), 1.0)
            optimizer.step()
            scheduler.step()
            total += float(loss.detach()) * len(rows)
            seen += len(rows)
            bar.set_postfix(loss=f"{float(loss.detach()):.4f}")
        record = dict(epoch=epoch, loss=total / max(seen, 1))
        if args.inject:
            record["alpha"] = float(model.alpha.detach())
            record["native_norm"] = float(model.native.weight.detach().norm())
        history.append(record)
        print(json.dumps(record), flush=True)
        save_tensor(destination / "model.pt", dict(
            model=model.state_dict(), config=read_json(destination / "config.json"),
            history=history, epoch=epoch))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    figure, axes = plt.subplots(figsize=(4, 3), layout="constrained")
    axes.plot([r["epoch"] for r in history], [r["loss"] for r in history], ".-")
    axes.set(xlabel="epoch", ylabel="full-gallery CE")
    figure.savefig(destination / "curves.png", dpi=140)
    plt.close(figure)
    print(f"wrote {destination/'model.pt'}", flush=True)


@torch.inference_mode()
def evaluate(args, device):
    bench, names, index, qwen_pool, dino_pool, tokens, references = build(args, "val", device)
    tag = f"inject-{'on' if args.inject else 'off'}"
    destination = args.runs / "scver" / args.dataset / tag / args.run
    state = load_tensor(destination / "model.pt")
    model = Metric(state["config"]["inject"]).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    qwen_pool, dino_pool = qwen_pool.to(device), dino_pool.to(device)
    references = references.to(device)
    candidates = model.candidates(qwen_pool, dino_pool)
    columns = {c: [index[n] for n in members] for c, members in bench.galleries.items()}
    lookup = {c: {n: i for i, n in enumerate(members)} for c, members in bench.galleries.items()}
    rows = torch.arange(min(len(bench.queries), args.limit or len(bench.queries)))
    records = []
    for start in range(0, len(rows), args.batch):
        chunk = rows[start:start + args.batch].to(device)
        late, early, text_mask = tokens.batch(chunk)
        edit = model.reader(tokens.terminal[chunk.to(device)], qwen_pool[references[chunk]],
                            late, early, text_mask)
        queries = model.queries(qwen_pool[references[chunk]], tokens.terminal[chunk.to(device)],
                               edit, dino_pool[references[chunk]])
        scores = (queries @ candidates.T).float().cpu()
        for position, i in enumerate(chunk.tolist()):
            query = bench.queries[i]
            gallery = columns[query.category]
            records.append(rank_query(query, bench.galleries[query.category],
                                      scores[position, gallery], lookup[query.category]))
    result = summarize(args.dataset, records)
    result.update(dataset=args.dataset, split="val", inject=bool(args.inject), run=args.run,
                  protocol=PROTOCOL, queries=len(records), scope=scope_signature(bench),
                  gallery=len(names),
                  alpha=float(state["model"]["alpha"]) if "alpha" in state["model"] else 0.0)
    incoming = destination / "eval_val"
    incoming.mkdir(parents=True, exist_ok=True)
    write_json(incoming / "metrics.json", result)
    print(f"{tag} {json.dumps(result['metrics'], ensure_ascii=False)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("prep", "train", "eval"))
    parser.add_argument("--dataset", required=True, choices=("cirr", "fashioniq"))
    parser.add_argument("--split", default="train", choices=("train", "val"))
    parser.add_argument("--inject", default="on", choices=("on", "off"))
    parser.add_argument("--run", default="v2")
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--siblings", default="negative", choices=("blocked", "negative"))
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--tau", type=float, default=.04)
    parser.add_argument("--warmup", type=float, default=.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--layer", type=int, default=14, choices=(14, 28),
                        help="Which visual depth the pooled base comes from")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    args.inject = args.inject == "on"
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    {"prep": prep, "train": train, "eval": evaluate}[args.stage](args, device)


if __name__ == "__main__":
    main()
