"""Train modules A-D over frozen features with one optimizer.

One objective, four nested arms. Nothing is trained in stages: every enabled module shares the
same step, the same optimizer and the same loss, and a checkpoint records which arm produced it.

  L = L_G + lambda_S * L_S + lambda_R * L_R

`L_G` scores each query against the whole legal training gallery through the slot table.
`L_S` scores it against the same-reference sibling set, which is the candidate set the CIRR
within-group metric ranks over. `L_R` trains module D on 1 positive plus natural hard negatives.
Alignment (`L_A`) is an arm switch, not a default, because the cross-model correspondence it
optimises has an unproven relationship to retrieval.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from runtime import read_json, save_tensor, write_json
from sr_lka.features import load_tensor
from sr_lka.platonic.task_edit_tokens import load_task_edit_tokens
from scver.cache import DinoPatches, GridIndex, VisualTokens, evidence_inputs, VISUAL_LAYER
from scver.data import chunks, legal_masks, query_batches
from scver.model import SCVER


def gallery_order(runs: Path, dataset: str) -> list[str]:
    """The training gallery order shared by the token cache and the native patch cache."""
    return read_json(runs / "_checks/platonic_native_patches" / dataset / "train"
                     / "complete.json")["ids"]


class Inputs:
    def __init__(self, args, device):
        self.args, self.device = args, device
        self.bench = load_split(args.data_root, args.dataset, "train", show_progress=True)
        self.names = gallery_order(args.runs, args.dataset)
        index = {name: i for i, name in enumerate(self.names)}
        # `image_paths` also covers images of other splits; only the training candidates matter.
        needed = {q.reference for q in self.bench.queries}
        needed |= {q.target for q in self.bench.queries if q.target is not None}
        absent = sorted(n for n in needed if n not in index)
        if absent:
            raise KeyError(f"{len(absent)} queries reference an image absent from the token cache, "
                           f"first {absent[0]}")
        self.visual = VisualTokens(args.runs, args.dataset, "train", self.names)
        self.native = DinoPatches(args.runs, args.dataset, "train", self.names)
        self.grid = GridIndex(args.runs, args.dataset, "train", self.bench, self.names)
        directory = args.runs / "_checks/platonic_task_edit_tokens" / args.dataset / "train"
        self.tokens = load_task_edit_tokens(directory, [q.key for q in self.bench.queries],
                                            device=device)
        self.masks = legal_masks(self.bench, self.names, self.bench.queries, args.siblings)
        for key in ("allowed", "target", "reference", "sibling", "sibling_usable", "category"):
            self.masks[key] = self.masks[key].to(device)
        self.reference_row = self.masks["reference"]
        self.limit = args.limit or len(self.bench.queries)
        if self.limit > len(self.bench.queries):
            raise ValueError("--limit exceeds the training query count")
        self.text_width = int(self.tokens.late.shape[-1])

    @torch.inference_mode()
    def slot_table(self, model, batch=48):
        """Slots of the whole training gallery, read block by block and bucketed by length.

        Recomputed every epoch and never written to disk: the projections change with training,
        so a stored table would be stale. Ordering by length inside one storage block keeps the
        padded width near the real width while every block is still read as one stream.
        """
        pieces = [None] * len(self.names)
        groups = self.visual.blocks_rows()
        for group in groups:
            lengths = self.visual.lengths[group]
            ranked = [group[i] for i in torch.argsort(lengths).tolist()]
            for start in range(0, len(ranked), batch):
                rows = torch.tensor(ranked[start:start + batch], dtype=torch.long)
                qwen, native, mask = evidence_inputs(self.visual, self.native, self.grid, rows)
                out = model.slot_table(qwen.to(self.device), native.to(self.device),
                                       mask.to(self.device)).float()
                for offset, row in enumerate(rows.tolist()):
                    pieces[row] = out[offset]
        if any(piece is None for piece in pieces):
            raise ValueError("Some gallery rows received no slot")
        table = torch.stack(pieces)
        if table.shape[:2] != (len(self.names), model.evidence.slots):
            raise ValueError(f"Slot table {tuple(table.shape)} does not match the gallery")
        return table

    def batch(self, rows):
        rows = torch.as_tensor(rows, device=self.device, dtype=torch.long)
        references = self.reference_row[rows]
        qwen, native, mask = evidence_inputs(self.visual, self.native, self.grid, references.cpu())
        late, early, text_mask = self.tokens.batch(rows)
        return dict(reference_tokens=qwen.to(self.device), reference_native=native.to(self.device),
                    reference_mask=mask.to(self.device), terminal=self.tokens.terminal[rows],
                    late=late, early=early, text_mask=text_mask)


def masked_ce(scores, mask, target, temperature=.05):
    if scores.shape != mask.shape:
        raise ValueError(f"Score matrix {tuple(scores.shape)} does not match mask {tuple(mask.shape)}")
    logits = (scores / temperature).masked_fill(~mask, -math.inf)
    return F.cross_entropy(logits, target)


def train(args, device):
    inputs = Inputs(args, device)
    torch.manual_seed(args.seed)
    model = SCVER(hidden=2048, native=inputs.native.table.shape[-1], token_width=inputs.text_width,
                  dim=args.dim, slots=args.slots, factors=args.factors, eta=args.eta,
                  slot_temperature=args.slot_temperature,
                  local_temperature=args.local_temperature).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    destination = args.runs / "scver" / args.dataset / args.arm / args.run
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "config.json", dict(
        dataset=args.dataset, arm=args.arm, seed=args.seed, dim=args.dim, slots=args.slots,
        factors=args.factors, eta=args.eta, lr=args.lr, weight_decay=args.weight_decay,
        epochs=args.epochs, batch=args.batch, lambda_s=args.lambda_s, lambda_r=args.lambda_r,
        siblings=args.siblings, layer=VISUAL_LAYER, limit=args.limit or 0,
        visual_width=2048, native_width=int(inputs.native.table.shape[-1]),
        text_width=inputs.text_width, slot_temperature=args.slot_temperature,
        local_temperature=args.local_temperature))

    count = inputs.limit
    history = []
    resume = destination / "checkpoint.pt"
    start_epoch, best = 0, None
    if resume.is_file() and not args.clean:
        state = load_tensor(resume)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, start_epoch, best = state["history"], state["epoch"] + 1, state["metric"]
        print(f"resumed at epoch {start_epoch}", flush=True)

    steps = max(1, math.ceil(count / args.batch))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs * steps), eta_min=args.lr * .05)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        started = time.time()
        # The gallery side is recomputed once per epoch without gradients: the 2-6k candidate
        # images cannot be re-encoded per step on one GPU. Module A is therefore trained through
        # the reference branch, and the candidate table lags the parameters by one epoch.
        slots = inputs.slot_table(model)
        totals = dict(loss=0., global_=0., sibling=0., local=0.)
        seen = 0
        bar = tqdm(query_batches(count, args.batch, args.seed + epoch), total=steps,
                   desc=f"{args.arm} epoch {epoch}", disable=not args.verbose)
        for rows in bar:
            rows = rows.to(device)
            feeds = inputs.batch(rows)
            out = model.encode(feeds["reference_tokens"], feeds["reference_native"],
                               feeds["reference_mask"], feeds["terminal"], feeds["late"],
                               feeds["early"], feeds["text_mask"])
            scores = model.slot_scores(out["selector"], slots[None])
            target = inputs.masks["target"][rows]
            global_loss = masked_ce(scores, inputs.masks["allowed"][rows], target)
            usable = inputs.masks["sibling_usable"][rows]
            sibling_loss = (masked_ce(scores[usable], inputs.masks["sibling"][rows][usable],
                                      target[usable])
                            if usable.any() else torch.zeros((), device=device))
            loss = global_loss + args.lambda_s * sibling_loss
            local_loss = torch.zeros((), device=device)
            if args.arm == "full":
                # Module D reads the shortlist its own scores produce, with the target present.
                width = args.negative + 1
                shortlist = scores.masked_fill(~inputs.masks["allowed"][rows], -math.inf) \
                    .topk(width, dim=1).indices
                present = (shortlist == target[:, None]).any(1)
                if not present.any():
                    raise ValueError("No training query kept its target in the shortlist")
                picked = slots[shortlist]
                detail = model.rerank(out["edit"], out["selector"], picked,
                                      scores.gather(1, shortlist))
                positive = (shortlist == target[:, None]).float().argmax(1)
                local_loss = F.cross_entropy(
                    (detail["local"] / args.local_temperature + detail["correction"])[present],
                    positive[present])
                loss = loss + args.lambda_r * local_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, args.clip)
            optimizer.step()
            scheduler.step()
            seen += len(rows)
            totals["loss"] += float(loss.detach()) * len(rows)
            totals["global_"] += float(global_loss.detach()) * len(rows)
            totals["sibling"] += float(sibling_loss.detach()) * len(rows)
            totals["local"] += float(local_loss.detach()) * len(rows)
            bar.set_postfix(loss=f"{float(loss):.4f}", g=f"{float(global_loss):.4f}")
        record = {key: value / max(seen, 1) for key, value in totals.items()}
        record.update(epoch=epoch, lr=scheduler.get_last_lr()[0], seconds=time.time() - started,
                      gallery_slots=int(slots.shape[0]))
        history.append(record)
        print(json.dumps(record), flush=True)
        save_tensor(destination / "checkpoint.pt", dict(
            model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
            history=history, metric=best, config=read_json(destination / "config.json")))
        plot(history, destination / "curves.png")

    save_tensor(destination / "model.pt", dict(
        model=model.state_dict(), config=read_json(destination / "config.json")))
    print(f"wrote {destination/'model.pt'}", flush=True)


def plot(history, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(9, 3), layout="constrained")
    epochs = [row["epoch"] for row in history]
    axes[0].plot(epochs, [row["loss"] for row in history], ".-", label="total")
    axes[0].plot(epochs, [row["global_"] for row in history], ".-", label="global")
    axes[0].plot(epochs, [row["sibling"] for row in history], ".-", label="sibling")
    axes[0].set(xlabel="epoch", ylabel="loss")
    axes[0].legend()
    axes[1].plot(epochs, [row["local"] for row in history], ".-")
    axes[1].set(xlabel="epoch", ylabel="local loss")
    figure.savefig(path, dpi=140)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("cirr", "fashioniq"))
    parser.add_argument("--arm", required=True, choices=("slots", "full"))
    parser.add_argument("--run", default="v1")
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--factors", type=int, default=4)
    parser.add_argument("--eta", type=float, default=.1)
    parser.add_argument("--slot-temperature", type=float, default=.1)
    parser.add_argument("--local-temperature", type=float, default=.05)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--negative", type=int, default=15)
    parser.add_argument("--lambda-s", type=float, default=1.)
    parser.add_argument("--lambda-r", type=float, default=1.)
    parser.add_argument("--siblings", default="negative", choices=("blocked", "negative"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0, help="0 keeps every training query")
    parser.add_argument("--clip", type=float, default=1.)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.limit < 0 or args.epochs < 1 or args.batch < 1:
        parser.error("--limit, --epochs and --batch must be positive")
    torch.manual_seed(args.seed)
    train(args, torch.device("cuda" if torch.cuda.is_available() else "cpu"))


if __name__ == "__main__":
    main()
