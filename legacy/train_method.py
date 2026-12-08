"""Train the query builder and the edit-scope predictor on cached assets.

No backbone ever reruns: every batch reads the CLIP/DINOv3 asset pool written by extract.py.
Only the CLIP text tower and the light heads receive gradients, so one step costs one text
forward plus small matrix products over 8x8 part grids.

Losses, all of them tied to one measurable object:
  * listwise CE over a shortlist, on the fused score - the rerank loss;
  * in-gallery InfoNCE on the coarse score alone, so recall cannot regress;
  * budget / propagation regression against the target's *measured* per-part change, which
    is the only dense supervision a CIR triplet can give;
  * hard-negative weighting inside the listwise loss: candidates that look close (high
    coarse score) but moved very differently from the target.

Example (8 GPUs):
  python -m torch.distributed.run --standalone --nproc_per_node=8 -- train_method.py \
    --dataset fashioniq --run ours --trainable text --epochs 10 --batch-size 16
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

import assets
from backbone import ClipTower
from data import load_split
from magnitude import OursModel
from parts import assignment, change_stats, combine_scores, content_stats
from parts import duplicate_penalty, verify_stats
from runtime import distributed, experiment_dir


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--shortlist-root", type=Path, default=Path("../CIR_data/shortlists"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--clip-path", type=Path, default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--run", default="ours")
    parser.add_argument("--trainable", choices=["heads", "text"], default="text")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16, help="Queries per GPU per step.")
    parser.add_argument("--lr-text", type=float, default=2e-6)
    parser.add_argument("--lr-head", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--rerank-weight", type=float, default=1.0)
    parser.add_argument("--rerank-warmup", type=float, default=1.0,
                        help="Epochs over which the rerank weight ramps from 0 to its value.")
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--assignment", choices=["dustbin", "hard"], default="dustbin")
    parser.add_argument("--bin-cost", type=float, default=0.6)
    parser.add_argument("--propagation", choices=["on", "off"], default="on")
    parser.add_argument("--budget-weight", type=float, default=0.5)
    parser.add_argument("--propagation-weight", type=float, default=0.5)
    parser.add_argument("--hard-neg-weight", type=float, default=0.5,
                        help="Extra weight for candidates that look close but moved differently.")
    parser.add_argument("--dup-threshold", type=float, default=0.0,
                        help="DINOv3 CLS cosine above which a candidate loses score (0 disables).")
    parser.add_argument("--rerank", choices=["on", "off"], default="on",
                        help="'off' trains the query only: no part assets are read, no negative "
                             "list is needed (the coarse loss is a full-gallery softmax), and no "
                             "verification loss is added. That is the cleanest test of whether "
                             "query construction alone narrows the zero-shot gap.")
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


class Pool:
    """Read-only asset handles; random access is one numpy slice of a memory map."""

    def __init__(self, args, bench, device, split="train"):
        global_dir = assets.split_dir(args.assets_root, args.dataset, "global", split)
        self.ids = assets.read_index(global_dir)
        self.row = assets.row_of(self.ids)
        self.global_matrix = torch.from_numpy(
            assets.open_rows(global_dir, "global", len(self.ids))[...].astype("float32"))
        self.cls_matrix = torch.from_numpy(
            assets.open_rows(global_dir, "cls", len(self.ids))[...].astype("float32"))

        part_dir = assets.split_dir(args.assets_root, args.dataset, "part", split)
        self.part_ids = assets.read_index(part_dir)
        self.part_row = assets.row_of(self.part_ids)
        self.ptok = assets.open_rows(part_dir, "ptok", len(self.part_ids))
        self.desc = assets.open_rows(part_dir, "desc", len(self.part_ids))

        self.gallery, self.position = {}, {}
        for category, names in bench.galleries.items():
            self.gallery[category] = F.normalize(
                self.global_matrix[[self.row[n] for n in names]]).to(device)
            self.position[category] = {name: i for i, name in enumerate(names)}
        self.device = device

    def reference(self, names):
        return F.normalize(self.global_matrix[[self.row[n] for n in names]]).to(self.device)

    def reference_cls(self, names):
        """DINOv3 CLS of the reference; only the near-duplicate check may use it."""
        return F.normalize(self.cls_matrix[[self.row[n] for n in names]]).to(self.device)

    def candidates(self, names):
        """Part tokens, descriptors, CLIP vectors and DINOv3 CLS for a list of ids."""
        missing = [n for n in names if n not in self.part_row]
        if missing:
            raise KeyError(f"{missing[:3]} missing from the part assets. Run extract.py "
                           f"--stage part for this split.")
        rows = [self.part_row[n] for n in names]
        ptok = torch.from_numpy(np.stack([self.ptok[r] for r in rows]).astype("float32")).to(self.device)
        desc = torch.from_numpy(np.stack([self.desc[r] for r in rows]).astype("float32")).to(self.device)
        vector = F.normalize(self.global_matrix[[self.row[n] for n in names]]).to(self.device)
        cls = F.normalize(self.cls_matrix[[self.row[n] for n in names]]).to(self.device)
        return ptok, desc, vector, cls


def measure(ref_desc, cand_desc, args):
    """Observed per-part change of `ref` against a block of candidates: [B,C,K]."""
    cost = 1.0 - torch.einsum("bkd,bcmd->bckm", ref_desc, cand_desc)
    pi = assignment(cost, args.assignment, bin_cost=args.bin_cost)
    delta, dust = change_stats(cost, pi, args.bin_cost)
    return delta, dust, pi, cost


def step_losses(model, pool, items, args, weight):
    device = pool.device
    inner = model.module if hasattr(model, "module") else model
    reference = pool.reference([i["reference"] for i in items])
    query, word, mask, pooled = model(reference, [i["caption"] for i in items], device)

    coarse_loss, seen = torch.zeros((), device=device), 0
    for category in dict.fromkeys(i["category"] for i in items):
        which = [k for k, i in enumerate(items) if i["category"] == category]
        scores = query[which] @ pool.gallery[category].T / args.temperature
        target = torch.tensor([pool.position[category][items[k]["positive"]] for k in which],
                              device=device)
        coarse_loss = coarse_loss + F.cross_entropy(scores, target, reduction="sum")
        seen += len(which)
    coarse_loss = coarse_loss / seen

    if args.rerank == "off":
        # Every other image of the category is already a negative in the coarse softmax, so the
        # objective is complete without a shortlist or a verification term.
        zero = torch.zeros((), device=device)
        return coarse_loss, torch.stack([coarse_loss, zero, zero, zero]).detach()

    rerank_loss = torch.zeros((), device=device)
    budget_loss = torch.zeros((), device=device)
    prop_loss = torch.zeros((), device=device)
    chunks = 0
    for start in range(0, len(items), max(1, args.batch_size // 4)):
        block = items[start:start + max(1, args.batch_size // 4)]
        stop = start + len(block)

        ref_ptok, ref_desc, _, _ = pool.candidates([i["reference"] for i in block])
        target_ids = [i["positive"] for i in block]
        t_ptok, t_desc, _, _ = pool.candidates(target_ids)
        cand_rows = [[i["positive"], *i["negatives"]] for i in block]
        fetched = [pool.candidates(ids) for ids in cand_rows]
        cand_ptok = torch.stack([item[0] for item in fetched])
        cand_desc = torch.stack([item[1] for item in fetched])
        cand_vector = torch.stack([item[2] for item in fetched])
        cand_cls = torch.stack([item[3] for item in fetched])
        del fetched

        budget, propagate, semantics, _ = inner.predict_scope(
            word[start:stop], mask[start:stop], ref_ptok, ref_desc, pooled[start:stop])
        if args.propagation == "off":
            eye = torch.eye(budget.shape[-1], device=device)
            propagate = eye[None].expand(budget.shape[0], -1, -1)
        wanted = torch.einsum("bkj,bj->bk", propagate, budget)

        measured, _, pi, _ = measure(F.normalize(ref_desc, dim=-1),
                                     F.normalize(cand_desc, dim=-1), args)
        content = content_stats(semantics, inner.part(F.normalize(cand_ptok, dim=-1)), pi)
        stats = verify_stats(measured, wanted[:, None, :], content)
        rerank = inner.edit.readout(stats).squeeze(-1)

        coar = (query[start:stop][:, None, :] * cand_vector).sum(-1)
        if args.dup_threshold > 0:
            ref_cls = pool.reference_cls([i["reference"] for i in block])
            rerank = rerank - duplicate_penalty(cand_cls, ref_cls, args.dup_threshold)

        # Target-side dense labels from the same operator: no new annotations, no new model.
        t_delta, _, _, _ = measure(F.normalize(ref_desc, dim=-1),
                                   F.normalize(t_desc, dim=-1)[:, None], args)
        t_delta = t_delta[:, 0]
        budget_loss = budget_loss + (budget - t_delta).abs().mean()
        prop_loss = prop_loss + (wanted - t_delta).abs().mean()

        combined = combine_scores(coar, rerank, weight)
        mismatch = (measured - t_delta[:, None, :]).abs().mean(-1)
        look_alike = (coar - coar.min(-1, keepdim=True).values)
        look_alike = look_alike / look_alike.max(-1, keepdim=True).values.clamp_min(1e-6)
        sample_weight = 1.0 + args.hard_neg_weight * look_alike * mismatch
        sample_weight[:, 0] = 1.0
        # Weighted listwise CE: hard negatives get more mass in the normaliser, so the
        # positive has to beat them by a larger margin.
        logits = F.log_softmax(combined, dim=-1)
        normaliser = (sample_weight * logits.exp()).sum(-1)
        rerank_loss = rerank_loss + (-logits[:, 0] + normaliser.log()).mean()
        chunks += 1

    budget_loss = budget_loss / max(1, chunks)
    prop_loss = prop_loss / max(1, chunks)
    total = coarse_loss + rerank_loss + args.budget_weight * budget_loss \
        + args.propagation_weight * prop_loss
    return total, torch.stack([coarse_loss, rerank_loss, budget_loss, prop_loss]).detach()


def main():
    args = parse_args()
    run_dir = experiment_dir(args)
    with distributed() as runtime:
        rank, world, device = runtime
        bench = load_split(args.data_root, args.dataset, "train", args.limit, rank == 0,
                           combiner_training=True)
        if args.rerank == "off":
            items = [{"key": q.key, "reference": q.reference, "positive": q.target,
                      "caption": q.caption, "category": q.category, "negatives": []}
                     for q in bench.queries if q.target is not None]
            negatives = 0
        else:
            with Path(args.shortlist_root, args.dataset,
                      "train.json").open(encoding="utf-8") as handle:
                shortlist = json.load(handle)
            lookup = {q.key: q for q in bench.queries}
            items = [{**row, "caption": lookup[row["key"]].caption,
                      "category": lookup[row["key"]].category}
                     for row in shortlist["queries"] if row["key"] in lookup]
            if args.limit == 0 and len(items) != len(bench.queries):
                raise ValueError("Shortlist covers a different query set than the split. Rebuild "
                                 "it with shortlist.py and no --limit.")
            negatives = shortlist["negatives"]
        if rank == 0:
            print(f"Train | {args.dataset} | rerank {args.rerank} | {len(items)} queries | "
                  f"{negatives} negatives | {world} GPU(s) | {run_dir}", flush=True)

        pool = Pool(args, bench, device)
        clip = ClipTower(args.clip_path, need_text=True, need_vision=False).to(device)
        model = OursModel(clip, train_text=args.trainable == "text").to(device)
        if rank == 0:
            print(model.describe(), flush=True)
        if world > 1:
            # Ablations switch heads off, so unused parameters are expected.
            model = DDP(model, device_ids=[device.index], find_unused_parameters=True)
        inner = model.module if hasattr(model, "module") else model

        groups = []
        text = [p for n, p in model.named_parameters()
                if p.requires_grad and n.startswith("module.clip.")]
        other = [p for n, p in model.named_parameters()
                 if p.requires_grad and not n.startswith("module.clip.")]
        if text:
            groups.append({"params": text, "lr": args.lr_text})
        groups.append({"params": other, "lr": args.lr_head})
        optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)

        save_dir = run_dir / "train"
        if rank == 0:
            save_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = save_dir / "last.pt"
        start_epoch, history = 0, []
        if checkpoint.is_file() and not args.clean:
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if payload["args"]["trainable"] != args.trainable:
                raise ValueError(f"{checkpoint} was trained with --trainable {payload['args']['trainable']}")
            inner.load_trainable_state(payload["weights"])
            optimizer.load_state_dict(payload["optimizer"])
            start_epoch, history = payload["epoch"] + 1, payload["history"]
            if rank == 0:
                print(f"Resume from epoch {start_epoch}", flush=True)

        if not items:
            raise ValueError("No training queries; check the shortlist and --limit.")
        per_step = args.batch_size * world
        total = math.ceil(len(items) / per_step)
        generator = torch.Generator().manual_seed(42)
        for epoch in range(start_epoch, args.epochs):
            progress = min(1.0, (epoch + 1) / args.rerank_warmup) if args.rerank_warmup > 0 else 1.0
            weight = args.rerank_weight * progress
            order = torch.randperm(len(items), generator=generator).tolist()
            model.train()
            sums = torch.zeros(4, device=device)
            bar = tqdm(total=total, desc=f"epoch {epoch}", unit="step", disable=rank != 0)
            for index in range(total):
                start = index * per_step + rank * args.batch_size
                # Wrap the tail so every rank runs the same number of steps; a rank that
                # skipped one would desynchronise the DDP backward.
                chosen = [order[(start + i) % len(items)] for i in range(args.batch_size)]
                optimizer.zero_grad(set_to_none=True)
                loss, parts = step_losses(model, pool, [items[i] for i in chosen], args, weight)
                loss.backward()
                optimizer.step()
                sums += parts
                bar.set_postfix(coarse=f"{parts[0].item():.3f}", rerank=f"{parts[1].item():.3f}",
                                budget=f"{parts[2].item():.3f}", prop=f"{parts[3].item():.3f}")
                bar.update(1)
                if args.save_every and rank == 0 and (index + 1) % args.save_every == 0:
                    torch.save({"weights": inner.trainable_state(),
                                "optimizer": optimizer.state_dict(),
                                "args": {"trainable": args.trainable},
                                "epoch": epoch, "step": index + 1, "history": history},
                               save_dir / f"epoch{epoch}-step{index + 1}.pt")
            bar.close()
            means = (sums / max(1, total)).cpu()
            history.append({"epoch": epoch, "coarse": float(means[0]), "rerank": float(means[1]),
                            "budget": float(means[2]), "propagation": float(means[3]),
                            "rerank_weight": weight})
            if rank == 0:
                print(f"epoch {epoch} | coarse {history[-1]['coarse']:.4f} | "
                      f"rerank {history[-1]['rerank']:.4f} | "
                      f"budget {history[-1]['budget']:.4f} | "
                      f"prop {history[-1]['propagation']:.4f} | weight {weight:.3f}", flush=True)
                torch.save({"weights": inner.trainable_state(),
                            "optimizer": optimizer.state_dict(),
                            "args": {"trainable": args.trainable},
                            "epoch": epoch, "step": total, "history": history},
                           save_dir / "last.pt")
        if rank == 0:
            plot(history, save_dir / "loss.png")
            print(f"Checkpoint: {save_dir / 'last.pt'}", flush=True)


def plot(history, path):
    if not history:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    figure, axis = plt.subplots(1, 3, figsize=(12, 3.2))
    for key, label in (("coarse", "coarse (InfoNCE)"), ("rerank", "rerank (listwise)"),
                       ("budget", "budget"), ("propagation", "propagation")):
        axis[0].plot(epochs, [row[key] for row in history], marker="o", label=label)
    axis[0].set_xlabel("epoch")
    axis[0].set_ylabel("loss")
    axis[0].legend()
    axis[0].grid(alpha=0.3)
    axis[1].plot(epochs, [row["budget"] for row in history], color="tab:orange", marker="s")
    axis[1].set_xlabel("epoch")
    axis[1].set_ylabel("budget loss")
    axis[1].grid(alpha=0.3)
    axis[2].plot(epochs, [row["rerank_weight"] for row in history], color="tab:green")
    axis[2].set_xlabel("epoch")
    axis[2].set_ylabel("rerank weight")
    axis[2].grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=140)


if __name__ == "__main__":
    main()
