"""Single-stage end-to-end training for single-tower CIR (single-GPU & 8-GPU DDP parity).

Features:
  * Four clean 2x2 ablation variants: `plain`, `local_only`, `gibbs_only`, `ours`.
  * Spherical Voronoi visual-neighborhood batching (`--neighborhood-size 8`) for Gibbs variants.
  * Step-Metric Local-Neighborhood Minimax (`--minimax-rho`) aligning the worst-case
    Gibbs energy trust region with the optimizer's heterogeneous LLRD/head step geometry.
  * Resumable `last.pt`, per-epoch validation saving `best.pt`, `--clean` reset, and `curves.png`.

Run from CIR_code/:
  python train.py --dataset cirr --variant ours --run cirr-ours
  python -m torch.distributed.run --standalone --nproc_per_node=8 -- train.py \
    --dataset cirr --variant ours --run cirr-ours
"""

import argparse
from collections import OrderedDict
from contextlib import contextmanager
import math
from pathlib import Path
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

import assets
from backbone import ClipTower
from data import load_split
from dataset import (
    OnlineTripletDataset,
    VisualNeighborhoodBatchSampler,
    collate_triplet_batch,
    load_train_clip_globals,
    move_batch,
)
from eval import build_model, evaluate_in_memory
from model import VARIANTS
from runtime import (
    distributed,
    experiment_dir,
    run_config,
    save_tensor,
    stage_directory,
    synchronize,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr", "shoes"])
    parser.add_argument("--variant", default="ours", choices=sorted(VARIANTS))
    parser.add_argument("--run", required=True, help="Run name under <output-root>/<dataset>/.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--neighborhood-size",
        type=int,
        default=8,
        help="Visual-neighborhood chunk size for bi-Gibbs variants (0 = random batching).",
    )
    parser.add_argument(
        "--neighborhood-by",
        choices=["target", "reference"],
        default="target",
        help="Image side used to build spherical Voronoi visual-neighborhood chunks.",
    )
    parser.add_argument(
        "--no-ref-neg",
        action="store_true",
        help="Ablation: disable explicit unmodified reference negatives in q->t contrastive loss.",
    )
    parser.add_argument(
        "--no-reverse-contrast",
        action="store_true",
        help="Ablation: disable reverse t->q contrastive loss (one-way q->t only).",
    )
    parser.add_argument("--unfreeze-vision-layers", type=int, default=16)
    parser.add_argument("--text-lr", type=float, default=4e-6)
    parser.add_argument("--vision-lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=5e-5)
    parser.add_argument("--llrd", type=float, default=0.90)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.45)
    parser.add_argument("--patch-drop", type=float, default=0.20)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--rel-weight", type=float, default=1.0)
    parser.add_argument("--rel-temp", type=float, default=0.1)
    parser.add_argument("--decorr-weight", type=float, default=0.05)
    parser.add_argument("--decorr-margin", type=float, default=0.30)
    parser.add_argument(
        "--minimax-rho",
        type=float,
        default=0.035,
        help="Local-neighborhood minimax radius (active on bi-Gibbs variants after warmup; 0 disables).",
    )
    parser.add_argument(
        "--minimax-metric",
        choices=["step", "euclidean"],
        default="step",
        help="Trust-region metric for minimax perturbation (`step` = LLRD/head aligned, `euclidean` = isotropic).",
    )
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--no-dict", action="store_true", help="Disable FashionIQ spelling dictionary.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--val-batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0, help="Limit train queries for debug (0 = all).")
    parser.add_argument("--val-limit", type=int, default=0, help="Limit val queries for debug (0 = all).")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument(
        "--clip-path",
        type=Path,
        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"),
    )
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


class ModelEMA:
    """FP32 exponential moving average over trainable parameters."""

    def __init__(self, model, decay=0.995):
        if not (0.0 < decay < 1.0):
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}.")
        self.decay = float(decay)
        self.steps = 0
        self.shadow = OrderedDict(
            (name, param.detach().float().clone())
            for name, param in model.named_parameters()
            if param.requires_grad
        )

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        eff_decay = min(self.decay, (1.0 + self.steps) / (10.0 + self.steps))
        alpha = 1.0 - eff_decay
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].lerp_(param.detach().float(), alpha)

    @contextmanager
    def apply_to(self, model):
        backup = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    backup[name] = param.detach().clone()
                    param.copy_(self.shadow[name].to(dtype=param.dtype, device=param.device))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backup:
                        param.copy_(backup[name])

    def export_state(self):
        return OrderedDict((k, v.detach().cpu()) for k, v in self.shadow.items())

    def state_dict(self):
        return {"decay": self.decay, "steps": self.steps, "shadow": self.export_state()}

    def load_state_dict(self, state):
        self.steps = int(state.get("steps", 0))
        saved = state["shadow"]
        for k in self.shadow:
            if k not in saved:
                raise ValueError(f"Missing EMA key {k!r} in checkpoint.")
            self.shadow[k].copy_(saved[k].to(device=self.shadow[k].device, dtype=torch.float32))


def build_scheduler(optimizer, total_steps, warmup_steps):
    def lr_lambda(step):
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _step_metric_pairs(optimizer, metric="step"):
    """Return [(param, m_p)] with step-aligned M_p = sqrt(lr_p / lr_vis) or isotropic M_p = 1."""
    if metric == "euclidean":
        return [
            (p, 1.0)
            for grp in optimizer.param_groups
            for p in grp["params"]
            if p.requires_grad and p.grad is not None
        ]
    if metric != "step":
        raise ValueError(f"Unsupported minimax metric {metric!r}; choose 'step' or 'euclidean'.")
    ref_lr = None
    for grp in optimizer.param_groups:
        if grp.get("name") == "clip_vision":
            ref_lr = float(grp["lr"])
            break
    if ref_lr is None or ref_lr <= 0.0:
        lrs = [float(g["lr"]) for g in optimizer.param_groups if float(g["lr"]) > 0.0]
        if not lrs:
            return []
        ref_lr = max(lrs) / 5.0 if len(lrs) > 1 else lrs[0]
    pairs = []
    for grp in optimizer.param_groups:
        lr = float(grp["lr"])
        m_val = math.sqrt(max(lr, 0.0) / ref_lr) if ref_lr > 0.0 else 1.0
        for p in grp["params"]:
            if p.requires_grad and p.grad is not None:
                pairs.append((p, m_val))
    return pairs


def step_train(ddp_model, batch, optimizer, grad_clip, minimax_rho, active_minimax,
               minimax_metric="step"):
    """Run one optimization step with optional Local-Neighborhood Minimax."""
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        total_loss, energy_loss, metrics = ddp_model(batch)

    if active_minimax and minimax_rho > 0.0:
        # Free the unused decorrelation branch before the second forward pass to save VRAM.
        del total_loss
        # Ascent strictly on local-neighborhood supervision energy under ||M^{-1/2} eps||_2 <= rho.
        energy_loss.backward()
        del energy_loss
        pairs = _step_metric_pairs(optimizer, metric=minimax_metric)
        weighted_norm = torch.norm(
            torch.stack([math.sqrt(m) * p.grad.detach().float().norm(2) for p, m in pairs]),
            2,
        )
        coeff = float(minimax_rho) / (weighted_norm + 1e-12)
        eps_list = []
        eps_sq_sum = 0.0
        with torch.no_grad():
            for p, m in pairs:
                e_w = (coeff * m * p.grad.detach().float()).to(p.dtype)
                eps_sq_sum += float(e_w.float().square().sum().item())
                p.add_(e_w)
                eps_list.append(e_w)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            total_adv, _, _ = ddp_model(batch)
        total_adv.backward()
        del total_adv
        with torch.no_grad():
            for (p, _), e_w in zip(pairs, eps_list):
                p.sub_(e_w)
        metrics["eps_l2"] = math.sqrt(eps_sq_sum)
    else:
        del energy_loss
        total_loss.backward()
        del total_loss
        metrics["eps_l2"] = 0.0

    if grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), grad_clip)
    optimizer.step()
    return metrics


def primary_val_score(dataset, val_summary):
    if dataset == "fashioniq":
        s_m = val_summary["standard"]["metrics"]
        c_m = val_summary["combiner"]["metrics"]
        score = float(s_m["mean(R@10,R@50)"])
        brief = {
            "fiq15_r10": round(s_m["R@10"], 2),
            "fiq15_r50": round(s_m["R@50"], 2),
            "fiq15_mean": round(s_m["mean(R@10,R@50)"], 2),
            "fiq8_mean": round(c_m["mean(R@10,R@50)"], 2),
        }
        return score, brief

    if dataset == "shoes":
        m = val_summary["shoes"]["metrics"]
        score = float(m["mean(R@1,R@10,R@50)"])
        brief = {
            "shoes_r1": round(m["R@1"], 2),
            "shoes_r10": round(m["R@10"], 2),
            "shoes_r50": round(m["R@50"], 2),
            "shoes_mean": round(m["mean(R@1,R@10,R@50)"], 2),
        }
        return score, brief

    m = val_summary["cirr"]["metrics"]
    score = float(m["mean(R@5,Rs@1)"])
    brief = {
        "cirr_r1": round(m["R@1"], 2),
        "cirr_r5": round(m["R@5"], 2),
        "cirr_rs1": round(m["Rs@1"], 2),
        "cirr_avg": round(m["mean(R@5,Rs@1)"], 2),
    }
    return score, brief


def save_curves(history, out_path, dataset):
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    axes[0].plot(epochs, [h["train"]["total"] for h in history], marker="o", label="total")
    axes[0].plot(epochs, [h["train"]["gibbs"] for h in history], marker="s", label="gibbs")
    axes[0].plot(epochs, [h["train"]["rel"] for h in history], marker="^", label="rel")
    axes[0].set_title("Training Losses")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    if dataset == "fashioniq":
        axes[1].plot(epochs, [h["val"]["fiq15_mean"] for h in history], marker="o", label="FIQ 15.4k Mean")
        axes[1].plot(epochs, [h["val"]["fiq8_mean"] for h in history], marker="s", label="FIQ 8.6k Mean")
    elif dataset == "shoes":
        axes[1].plot(epochs, [h["val"]["shoes_mean"] for h in history], marker="o", label="Shoes Mean")
        axes[1].plot(epochs, [h["val"]["shoes_r1"] for h in history], marker="s", label="R@1")
        axes[1].plot(epochs, [h["val"]["shoes_r10"] for h in history], marker="^", label="R@10")
    else:
        axes[1].plot(epochs, [h["val"]["cirr_avg"] for h in history], marker="o", label="CIRR Avg")
        axes[1].plot(epochs, [h["val"]["cirr_r1"] for h in history], marker="s", label="R@1")
        axes[1].plot(epochs, [h["val"]["cirr_rs1"] for h in history], marker="^", label="Rs@1")
    axes[1].set_title("Validation Recall (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def reduce_epoch_metrics(sums, count, device):
    keys = sorted(sums.keys())
    vec = torch.tensor([sums[k] for k in keys] + [float(count)], dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    total_n = max(1.0, float(vec[-1].item()))
    return {k: round(float(vec[i].item() / total_n), 4) for i, k in enumerate(keys)}


def build_meta(args, epoch, best_score, eff_neighborhood, eff_minimax_rho):
    cfg = VARIANTS[args.variant]
    use_ref_neg = bool(cfg["bi_gibbs"]) and (not bool(args.no_ref_neg))
    use_rev = bool(cfg["bi_gibbs"]) and (not bool(args.no_reverse_contrast))
    return {
        "dataset": args.dataset,
        "variant": args.variant,
        "local_basis": cfg["local_basis"],
        "bi_gibbs": cfg["bi_gibbs"],
        "use_ref_neg": use_ref_neg,
        "use_reverse_contrast": use_rev,
        "epoch": epoch,
        "best_score": best_score,
        "unfreeze_vision_layers": int(args.unfreeze_vision_layers),
        "grad_checkpoint": bool(args.grad_checkpoint),
        "dropout": float(args.dropout),
        "patch_drop": float(args.patch_drop),
        "label_smoothing": float(args.label_smoothing),
        "rel_weight": float(args.rel_weight) if cfg["bi_gibbs"] else 0.0,
        "rel_temp": float(args.rel_temp),
        "decorr_weight": float(args.decorr_weight) if cfg["local_basis"] else 0.0,
        "decorr_margin": float(args.decorr_margin),
        "neighborhood_size": int(eff_neighborhood),
        "neighborhood_by": str(args.neighborhood_by) if eff_neighborhood > 0 else "none",
        "minimax_rho": float(eff_minimax_rho),
        "minimax_metric": str(args.minimax_metric) if eff_minimax_rho > 0.0 else "none",
        "llrd": float(args.llrd),
        "ema_decay": float(args.ema_decay),
        "use_dict": not bool(args.no_dict),
        "seed": int(args.seed),
    }


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 2:
        raise ValueError("--epochs must be >= 1 and --batch-size >= 2.")

    v_cfg = VARIANTS[args.variant]
    eff_neighborhood = int(args.neighborhood_size) if v_cfg["bi_gibbs"] else 0
    eff_minimax_rho = float(args.minimax_rho) if v_cfg["bi_gibbs"] else 0.0
    run_dir = experiment_dir(args)
    train_dir = run_dir / "train"

    with distributed() as runtime:
        rank, world, device = runtime
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        use_dict = not bool(args.no_dict)
        train_bench = load_split(
            args.data_root, args.dataset, "train", args.limit,
            show_progress=(rank == 0), combiner_text=use_dict,
        )
        val_bench = load_split(
            args.data_root, args.dataset, "val", args.val_limit,
            show_progress=(rank == 0), combiner_text=use_dict,
        )

        cfg = run_config(
            args, train_bench, rank,
            sources=("model.py", "dataset.py", "train.py", "eval.py", "backbone.py", "data.py", "metrics.py"),
            model_dir=args.clip_path,
        )

        with stage_directory(train_dir, cfg, args.clean, rank):
            train_ds = OnlineTripletDataset(train_bench)
            if eff_neighborhood > 0:
                nb_ids = train_ds.tgt_ids if args.neighborhood_by == "target" else train_ds.ref_ids
                nb_feats = load_train_clip_globals(args.assets_root, args.dataset, nb_ids)
                sampler = VisualNeighborhoodBatchSampler(
                    nb_feats,
                    batch_size=args.batch_size,
                    neighborhood_size=eff_neighborhood,
                    world=world,
                    rank=rank,
                    seed=args.seed,
                )
                train_loader = DataLoader(
                    train_ds,
                    batch_sampler=sampler,
                    num_workers=args.num_workers,
                    pin_memory=True,
                    persistent_workers=(args.num_workers > 0),
                    collate_fn=collate_triplet_batch,
                )
            else:
                sampler = (
                    DistributedSampler(
                        train_ds, num_replicas=world, rank=rank,
                        shuffle=True, seed=args.seed, drop_last=True,
                    )
                    if world > 1
                    else None
                )
                train_loader = DataLoader(
                    train_ds,
                    batch_size=args.batch_size,
                    shuffle=(sampler is None),
                    sampler=sampler,
                    drop_last=True,
                    num_workers=args.num_workers,
                    pin_memory=True,
                    persistent_workers=(args.num_workers > 0),
                    collate_fn=collate_triplet_batch,
                )
            if len(train_loader) == 0:
                raise ValueError(
                    f"Training set ({len(train_ds)}) is smaller than batch size ({args.batch_size * world})."
                )

            clip = ClipTower(args.clip_path, need_text=True, need_vision=True).to(device)
            model_meta = dict(vars(args))
            model_meta["use_ref_neg"] = bool(v_cfg["bi_gibbs"]) and (not bool(args.no_ref_neg))
            model_meta["use_reverse_contrast"] = (
                bool(v_cfg["bi_gibbs"]) and (not bool(args.no_reverse_contrast))
            )
            raw_model = build_model(clip, args.variant, model_meta).to(device)
            ddp_model = (
                DDP(raw_model, device_ids=[device.index], find_unused_parameters=False)
                if world > 1
                else raw_model
            )

            param_groups = raw_model.parameter_groups(
                text_lr=args.text_lr,
                vision_lr=args.vision_lr,
                head_lr=args.head_lr,
                weight_decay=args.weight_decay,
                llrd=args.llrd,
            )
            optimizer = torch.optim.AdamW(param_groups)
            total_steps = args.epochs * len(train_loader)
            warmup_steps = args.warmup_epochs * len(train_loader)
            scheduler = build_scheduler(optimizer, total_steps, warmup_steps)
            ema = ModelEMA(raw_model, decay=args.ema_decay) if args.ema_decay > 0.0 else None

            start_epoch = 1
            best_score = float("-inf")
            history = []
            last_ckpt = train_dir / "last.pt"
            if last_ckpt.is_file() and not args.clean:
                saved = torch.load(last_ckpt, map_location="cpu", weights_only=False)
                raw_model.load_exported_state(saved["weights"])
                optimizer.load_state_dict(saved["optimizer"])
                scheduler.load_state_dict(saved["scheduler"])
                if ema is not None and saved.get("ema") is not None:
                    ema.load_state_dict(saved["ema"])
                start_epoch = int(saved["meta"]["epoch"]) + 1
                best_score = float(saved["meta"]["best_score"])
                history = list(saved.get("history", []))
                if rank == 0:
                    print(
                        f"断点续训: {last_ckpt} -> 从 Epoch {start_epoch} 继续 (best={best_score:.2f})",
                        flush=True,
                    )

            if rank == 0:
                n_text = sum(p.numel() for p in raw_model.clip.text_parameters if p.requires_grad)
                n_vis = sum(p.numel() for p in raw_model.clip.vision_trainable_parameters)
                n_head = sum(p.numel() for p in raw_model.parameters() if p.requires_grad) - n_text - n_vis
                print(
                    f"训练启动 | {args.dataset} | variant={args.variant} | seed={args.seed} | "
                    f"queries={len(train_ds)} | bs={args.batch_size}x{world} | epochs={args.epochs} | "
                    f"nb={eff_neighborhood}({args.neighborhood_by if eff_neighborhood > 0 else 'rand'}) | "
                    f"ref_neg={int(raw_model.use_ref_neg)} rev={int(raw_model.use_reverse_contrast)} "
                    f"rel={raw_model.rel_weight:g} | "
                    f"minimax={eff_minimax_rho:g}({args.minimax_metric if eff_minimax_rho > 0 else 'off'}) | "
                    f"dict={int(use_dict)}",
                    flush=True,
                )
                print(
                    f"参数规模 | vision(top-{args.unfreeze_vision_layers})={n_vis/1e6:.1f}M | "
                    f"text={n_text/1e6:.1f}M | head={n_head/1e6:.2f}M | 输出目录: {train_dir}",
                    flush=True,
                )

            for epoch in range(start_epoch, args.epochs + 1):
                t_ep = time.perf_counter()
                if sampler is not None:
                    sampler.set_epoch(epoch)
                ddp_model.train()
                active_minimax = (eff_minimax_rho > 0.0) and (epoch > args.warmup_epochs)

                metric_sums = {}
                steps = 0
                bar = tqdm(
                    train_loader,
                    desc=f"Epoch {epoch:02d}/{args.epochs:02d}{' [Minimax]' if active_minimax else ''}",
                    disable=(rank != 0),
                )
                for raw_batch in bar:
                    batch = move_batch(raw_batch, device, dtype=torch.bfloat16)
                    m = step_train(
                        ddp_model,
                        batch,
                        optimizer,
                        args.grad_clip,
                        eff_minimax_rho,
                        active_minimax,
                        minimax_metric=args.minimax_metric,
                    )
                    if ema is not None:
                        ema.update(raw_model)
                    scheduler.step()
                    for k, v in m.items():
                        metric_sums[k] = metric_sums.get(k, 0.0) + v
                    steps += 1
                    if rank == 0:
                        bar.set_postfix(
                            loss=f"{m['total']:.3f}",
                            tau=f"{m['tau']:.1f}",
                            srank=f"{m['srank']:.2f}",
                        )

                train_metrics = reduce_epoch_metrics(metric_sums, steps, device)
                train_sec = time.perf_counter() - t_ep

                synchronize()
                if rank == 0:
                    if ema is not None:
                        with ema.apply_to(raw_model):
                            val_summary, val_sec = evaluate_in_memory(
                                raw_model, val_bench, device,
                                protocol="both", batch_size=args.val_batch_size,
                                num_workers=args.num_workers, show_progress=False,
                            )
                    else:
                        val_summary, val_sec = evaluate_in_memory(
                            raw_model, val_bench, device,
                            protocol="both", batch_size=args.val_batch_size,
                            num_workers=args.num_workers, show_progress=False,
                        )
                    score, val_brief = primary_val_score(args.dataset, val_summary)
                    improved = score > best_score
                    if improved:
                        best_score = score

                    entry = {
                        "epoch": epoch,
                        "minimax": active_minimax,
                        "train_sec": round(train_sec, 1),
                        "val_sec": round(val_sec, 1),
                        "train": train_metrics,
                        "val": val_brief,
                        "is_best": improved,
                    }
                    history.append(entry)

                    payload = {
                        "meta": build_meta(args, epoch, best_score, eff_neighborhood, eff_minimax_rho),
                        "weights": raw_model.export_state(),
                        "ema": ema.state_dict() if ema is not None else None,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "history": history,
                    }
                    save_tensor(last_ckpt, payload)
                    if improved:
                        best_payload = {
                            "meta": build_meta(args, epoch, best_score, eff_neighborhood, eff_minimax_rho),
                            "weights": ema.export_state() if ema is not None else raw_model.export_state(),
                            "val_summary": val_summary,
                        }
                        save_tensor(train_dir / "best.pt", best_payload)

                    write_json(train_dir / "history.json", history)
                    save_curves(history, train_dir / "curves.png", args.dataset)

                    val_str = " | ".join(f"{k}={v:.2f}" for k, v in val_brief.items())
                    eps_str = f" eps={train_metrics['eps_l2']:.4f}" if active_minimax else ""
                    mark = " * BEST" if improved else ""
                    print(
                        f"[Ep {epoch:02d}/{args.epochs:02d}] "
                        f"loss={train_metrics['total']:.3f} "
                        f"(gibbs={train_metrics['gibbs']:.3f} rel={train_metrics['rel']:.3f} dec={train_metrics['dec']:.3f}) | "
                        f"tau={train_metrics['tau']:.2f} srank={train_metrics['srank']:.2f}{eps_str} | "
                        f"{val_str} | {train_sec:.0f}s+{val_sec:.0f}s{mark}",
                        flush=True,
                    )
                synchronize()

            if rank == 0:
                print(
                    f"\n训练完成 | best_score={best_score:.2f} | ckpt={train_dir / 'best.pt'}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
