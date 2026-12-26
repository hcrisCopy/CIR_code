"""Train CIR V2 on offline frozen CLIP-ViT-H + DINOv3-ViT-L features.

Single-stage end-to-end training with:
  * 100% frozen vision towers (reads offline global + cpatch + cvalue + DINOv3 memmaps).
  * Full CLIP text tower fine-tuning (including text_projection) at low LR (`--text-lr`).
  * Symmetric multi-grain prototype composition + explicit reference hard negative.
  * Target-to-query soft relational KL distillation (CLIP or Dual-Space CLIP+DINOv3).
  * Optional WRF/SAM flat-minima perturbation (`--wrf-rho`, zero inference overhead).
  * Per-epoch full validation (FashionIQ dual protocol / CIRR val) saving `best.pt`,
    resumable `last.pt`, `--clean` reset, and `curves.png` training plots.
  * Seamless single-GPU and single-node multi-GPU DDP parity.

Examples (run from CIR_code/):
  python train_v2.py --dataset fashioniq --variant v2_base --run fiq-v2-base
  python -m torch.distributed.run --standalone --nproc_per_node=8 -- train_v2.py \
    --dataset fashioniq --variant v2_ours --run fiq-v2-ours
"""

import argparse
from collections import OrderedDict
from contextlib import contextmanager
import json
import math
import random
import time
from pathlib import Path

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
from data_v2 import (
    OnlineTrainTripletDataset,
    TrainTripletDataset,
    V2SplitStore,
    VisualNeighborhoodBatchSampler,
    collate_train_batch,
    move_batch,
)
from eval_v2 import ALL_VARIANTS, build_v2_model, evaluate_in_memory
from model_opfc import OPFCModel
from model_v21 import CIRModelV21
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
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr", "shoes"])
    parser.add_argument("--variant", default="v21_base", choices=sorted(ALL_VARIANTS))
    parser.add_argument("--run", required=True, help="Experiment run name under runs_v2/<dataset>/.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128,
                        help="Per-GPU batch size (matches single-GPU and DDP per-rank batch).")
    parser.add_argument("--text-lr", type=float, default=3e-6,
                        help="Learning rate for full CLIP text tower.")
    parser.add_argument("--vision-lr", type=float, default=1e-5,
                        help="Learning rate for unfrozen top-K CLIP vision layers (--online-vision).")
    parser.add_argument("--llrd", type=float, default=1.0,
                        help="Layer-wise LR decay per ViT-H block from top to bottom (1.0 disables; e.g. 0.90).")
    parser.add_argument("--head-lr", type=float, default=1e-4,
                        help="Learning rate for prototype encoder, composer, and adapters.")
    parser.add_argument("--ema-decay", type=float, default=0.0,
                        help="Exponential moving average decay over trainable weights (0 disables; e.g. 0.995).")
    parser.add_argument("--online-vision", action="store_true",
                        help="Run CLIP-ViT-H vision online on augmented RGB images (DINOv3 stays 100% frozen offline).")
    parser.add_argument("--unfreeze-vision-layers", type=int, default=16,
                        help="Number of top ViT-H blocks to unfreeze under --online-vision (8=25%, 16=50%, 32=full).")
    parser.add_argument("--unfreeze-text-layers", type=int, default=0,
                        help="Number of top CLIP text blocks to unfreeze (0=all 24, 12=top 50% freezing embeddings).")
    parser.add_argument("--clip-dropout", type=float, default=0.0,
                        help="Attention dropout inside unfrozen CLIP vision/text blocks during training (e.g. 0.1).")
    parser.add_argument("--tangent-edit", action="store_true",
                        help="Use orthogonal tangent-space geodesic rotation on S^{d-1} for query composition.")
    parser.add_argument("--free-skips", action="store_true",
                        help="Allow q_skip in [0.0, 0.80] and gal_skip in [0.2, 1.6] (init 1.20) for cross-scene edits.")
    parser.add_argument("--mrc-weight", type=float, default=0.0,
                        help="Weight on pretrained Matching Relation Constraint loss L_MRC (zero extra ViT forward).")
    parser.add_argument("--grad-checkpoint", action="store_true",
                        help="Enable gradient checkpointing on CLIP vision/text encoders.")
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--warmup-epochs", type=int, default=1,
                        help="Linear LR warmup epochs (WRF perturbation starts right after warmup).")
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--patch-drop", type=float, default=0.4,
                        help="Random spatial patch token dropout on cached CLIP patches during training.")
    parser.add_argument("--feat-noise", type=float, default=0.25,
                        help="L2-scaled spherical Gaussian jitter norm on cached visual features during training.")
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--kl-temp", type=float, default=0.1)
    parser.add_argument("--kl-weight", type=float, default=1.0)
    parser.add_argument("--dino-kl-weight", type=float, default=0.35,
                        help="DINOv3 share in dual-space soft KL teacher (used when dual_kl=True).")
    parser.add_argument("--dino-alpha-max", type=float, default=0.12,
                        help="Hard upper bound on Decoupled DINOv3 space fusion weight beta (or V2.0 alpha).")
    parser.add_argument("--dino-aux-weight", type=float, default=0.3,
                        help="Weight on auxiliary direct DINOv3-space InfoNCE loss L_dino (V2.1).")
    parser.add_argument("--hub-gamma-max", type=float, default=0.20,
                        help="Hard upper bound on StaticHubScorer P_perp gate.")
    parser.add_argument("--gate-topk", type=int, default=0,
                        help="Train P_perp gate strictly on top-K hardest CLIP confusers (0=all batch; e.g. 8).")
    parser.add_argument("--twin-anneal-k", type=float, default=-1.0,
                        help="Far-range envelope exponent k (<0 auto: 1.0 for v4_ours [1-pi], 4.0 for v3_*, 0 disables).")
    parser.add_argument("--slot-ortho-weight", type=float, default=-1.0,
                        help="12-slot prototype decorrelation weight (<0 uses variant default: 0.05 for v3_base/v3_ours, 0 disables).")
    parser.add_argument("--slot-ortho-margin", type=float, default=0.30,
                        help="Cosine margin for 12-slot decorrelation regularizer.")
    parser.add_argument("--no-add-erase", action="store_true",
                        help="Disable Add-and-Erase signed gates even on v3_* variants (ablation switch).")
    parser.add_argument("--one-way-nce", action="store_true",
                        help="Use standard one-way q->targets InfoNCE without bidirectional [targets|refs] hard negatives (ablation switch).")
    parser.add_argument("--norm-proto-pool", action="store_true",
                        help="L2-normalize pooled 12-slot prototype before residual skip so slot decorrelation never shrinks edit norm.")
    parser.add_argument("--phi-weight", type=float, default=0.2,
                        help="Weight on displacement alignment loss L_phi (used in V2.0 v2_ours).")
    parser.add_argument("--ref-margin", type=float, default=0.0,
                        help="Optional repulsion margin on reference hard negative (default 0.0).")
    parser.add_argument("--hard-cluster-size", type=int, default=0,
                        help="Visual-neighborhood chunk size for hard-batch sampling (0 = random shuffle).")
    parser.add_argument("--wrf-rho", type=float, default=0.03,
                        help="WRF/SAM adversarial weight perturbation radius (0 disables WRF).")
    parser.add_argument("--num-frames", type=int, default=12,
                        help="Number of incoherent visual frame basis slots U for OPFC.")
    parser.add_argument("--off-plane-cap", type=float, default=0.0,
                        help="Smooth spectral norm cap on off-plane residual q_perp in OPFC (0 disables).")
    parser.add_argument("--perp-reg", type=float, default=0.0,
                        help="James-Stein L2 shrinkage weight on ||q_perp||^2 in OPFC (0 disables).")
    parser.add_argument("--ocwp-rho", type=float, default=0.0,
                        help="Optional output-space P_perp perturbation radius for ablation (0 disables).")
    parser.add_argument("--perp-sam-eta", type=float, default=1.0,
                        help="Subspace-SAM P_perp ascent amplification factor eta_perp (1.0=isotropic SAM, e.g. 2.0=Subspace-SAM).")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--basis", choices=["static", "displacement"], default="static")
    parser.add_argument("--zca-eps", type=float, default=0.05,
                        help="Train-only ZCA shrinkage epsilon for V4.0 single-vector SSL preservation.")
    parser.add_argument("--edit-alpha", type=float, default=-1.0,
                        help="Proximity-anchored B(T) edit-verification weight (<0 auto: 0.25 for v4_ours, 0 else).")
    parser.add_argument("--edit-rank", type=int, default=8,
                        help="Max orthonormal rank for instruction subspace B(T).")
    parser.add_argument("--ssl-field", default="cls",
                        help="Frozen SSL global array name ('cls' for DINOv3, 'dinov2_cls' for DINOv2 swap).")
    parser.add_argument("--no-dict", action="store_true",
                        help="Disable FashionIQ spelling correction dict (strict raw captions).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Global random seed (default 42; use 42/43/44 for multi-seed variance).")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--val-batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0,
                        help="Limit training queries for quick debug (0 = all).")
    parser.add_argument("--val-limit", type=int, default=0,
                        help="Limit validation queries for quick debug (0 = all).")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs_v2"))
    parser.add_argument("--clip-path", type=Path,
                        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


class ModelEMA:
    """Zero-overhead FP32 Exponential Moving Average over trainable parameters only."""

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
    """Linear warmup followed by cosine decay down to 5% of peak LR."""
    def lr_lambda(step):
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def step_with_optional_wrf(ddp_model, batch, optimizer, grad_clip, wrf_rho, active_wrf):
    """Run one optimization step with optional DDP-safe two-pass SAM / Subspace-SAM perturbation."""
    raw = ddp_model.module if hasattr(ddp_model, "module") else ddp_model
    use_two_pass = bool(active_wrf and wrf_rho > 0.0)
    if hasattr(raw, "set_sam_pass1"):
        raw.set_sam_pass1(use_two_pass)

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss, metrics = ddp_model(batch)
    loss.backward()

    trainable = [p for p in ddp_model.parameters() if p.requires_grad and p.grad is not None]
    if use_two_pass and trainable:
        # Step 1: ascend to worst-case neighborhood theta + e_w (grads already synced by DDP).
        grad_norm = torch.norm(torch.stack([p.grad.detach().float().norm(2) for p in trainable]), 2)
        scale = wrf_rho / (grad_norm + 1e-12)
        eps_list = []
        with torch.no_grad():
            for p in trainable:
                e_w = (p.grad.detach() * scale).to(p.dtype)
                p.add_(e_w)
                eps_list.append(e_w)

        # Step 2: compute exact unmodified gradient at perturbed weights, restore weights, and step.
        if hasattr(raw, "set_sam_pass1"):
            raw.set_sam_pass1(False)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss_adv, _ = ddp_model(batch)
        loss_adv.backward()
        with torch.no_grad():
            for p, e_w in zip(trainable, eps_list):
                p.sub_(e_w)
    elif hasattr(raw, "set_sam_pass1"):
        raw.set_sam_pass1(False)

    if grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), grad_clip)
    optimizer.step()
    return metrics


def primary_val_score(dataset, val_summary):
    """Single scalar for best.pt selection + compact logging dict."""
    if dataset == "fashioniq":
        s_m = val_summary["standard"]["metrics"]
        c_m = val_summary["combiner"]["metrics"]
        score = float(s_m["mean(R@10,R@50)"])
        brief = {
            "fiq_std_r10": round(s_m["R@10"], 2),
            "fiq_std_r50": round(s_m["R@50"], 2),
            "fiq_std_mean": round(s_m["mean(R@10,R@50)"], 2),
            "fiq_comb_r10": round(c_m["R@10"], 2),
            "fiq_comb_r50": round(c_m["R@50"], 2),
            "fiq_comb_mean": round(c_m["mean(R@10,R@50)"], 2),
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
    """Save clean training loss, validation recall, and gallery geometry preservation curves."""
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(epochs, [h["train"]["total"] for h in history], marker="o", label="total")
    axes[0].plot(epochs, [h["train"]["nce"] for h in history], marker="s", label="nce")
    axes[0].plot(epochs, [h["train"]["kl"] for h in history], marker="^", label="kl")
    axes[0].set_title("Training Losses")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    if dataset == "fashioniq":
        axes[1].plot(epochs, [h["val"]["fiq_std_mean"] for h in history], marker="o", label="15.4k std mean")
        axes[1].plot(epochs, [h["val"]["fiq_comb_mean"] for h in history], marker="s", label="8.6k comb mean")
    elif dataset == "shoes":
        axes[1].plot(epochs, [h["val"]["shoes_mean"] for h in history], marker="o", label="Mean(R@1,10,50)")
        axes[1].plot(epochs, [h["val"]["shoes_r1"] for h in history], marker="s", label="R@1")
        axes[1].plot(epochs, [h["val"]["shoes_r10"] for h in history], marker="^", label="R@10")
        axes[1].plot(epochs, [h["val"]["shoes_r50"] for h in history], marker="d", label="R@50")
    else:
        axes[1].plot(epochs, [h["val"]["cirr_avg"] for h in history], marker="o", label="Avg(R@5,Rs@1)")
        axes[1].plot(epochs, [h["val"]["cirr_r1"] for h in history], marker="s", label="R@1")
        axes[1].plot(epochs, [h["val"]["cirr_rs1"] for h in history], marker="^", label="Rs@1")
    axes[1].set_title("Validation Recall (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, [h["train"]["gal_cos"] for h in history], marker="o", label="cos(v_tgt, clip)")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].set_title("Gallery Geometry Fidelity")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def reduce_epoch_metrics(sums, count, device):
    """Average epoch loss/diagnostic sums identically across all DDP ranks."""
    keys = sorted(sums.keys())
    vec = torch.tensor([sums[k] for k in keys] + [float(count)], dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    total_n = max(1.0, float(vec[-1].item()))
    return {k: round(float(vec[i].item() / total_n), 4) for i, k in enumerate(keys)}


def resolve_v3_hparams(args):
    """Resolve auto (-1) V3/V4 hyperparameters deterministically from variant & explicit CLI flags."""
    raw = ALL_VARIANTS[args.variant]
    plain_composer = bool(raw.get("plain_composer", False))
    add_erase = False if (args.no_add_erase or plain_composer) else bool(raw.get("add_erase", False))
    if args.twin_anneal_k < 0.0:
        if raw.get("zca_ssl", False):
            twin_anneal_k = 1.0
        elif raw.get("twin_anneal", False):
            twin_anneal_k = 4.0
        else:
            twin_anneal_k = 0.0
    else:
        twin_anneal_k = float(args.twin_anneal_k)
    if plain_composer:
        slot_ortho_weight = 0.0
    elif args.slot_ortho_weight < 0.0:
        slot_ortho_weight = 0.05 if (args.variant == "opfc" or (args.variant.startswith(("v3_", "v4_")) and add_erase)) else 0.0
    else:
        slot_ortho_weight = float(args.slot_ortho_weight)
    if args.edit_alpha < 0.0:
        edit_alpha = 0.25 if raw.get("edit_subspace", False) else 0.0
    else:
        edit_alpha = float(args.edit_alpha)
    return {
        "add_erase": add_erase,
        "twin_anneal_k": twin_anneal_k,
        "slot_ortho_weight": slot_ortho_weight,
        "slot_ortho_margin": float(args.slot_ortho_margin),
        "norm_proto_pool": bool(args.norm_proto_pool),
        "edit_alpha": edit_alpha,
        "edit_rank": int(args.edit_rank),
    }


def build_meta(args, epoch, best_score):
    v3_hp = resolve_v3_hparams(args)
    return {
        "dataset": args.dataset,
        "variant": args.variant,
        "epoch": epoch,
        "best_score": best_score,
        "dropout": args.dropout,
        "patch_drop": args.patch_drop,
        "feat_noise": args.feat_noise,
        "label_smoothing": args.label_smoothing,
        "kl_temp": args.kl_temp,
        "kl_weight": args.kl_weight,
        "dino_kl_weight": args.dino_kl_weight,
        "dino_alpha_max": args.dino_alpha_max,
        "dino_aux_weight": args.dino_aux_weight,
        "hub_gamma_max": args.hub_gamma_max,
        "gate_topk": args.gate_topk,
        "add_erase": v3_hp["add_erase"],
        "twin_anneal_k": v3_hp["twin_anneal_k"],
        "slot_ortho_weight": v3_hp["slot_ortho_weight"],
        "slot_ortho_margin": v3_hp["slot_ortho_margin"],
        "norm_proto_pool": v3_hp["norm_proto_pool"],
        "edit_alpha": v3_hp["edit_alpha"],
        "edit_rank": v3_hp["edit_rank"],
        "one_way_nce": bool(args.one_way_nce),
        "zca_eps": float(args.zca_eps),
        "ssl_field": str(args.ssl_field),
        "use_dict": not bool(args.no_dict),
        "phi_weight": args.phi_weight,
        "ref_margin": args.ref_margin,
        "hard_cluster_size": args.hard_cluster_size,
        "wrf_rho": args.wrf_rho,
        "num_frames": int(args.num_frames),
        "off_plane_cap": float(args.off_plane_cap),
        "perp_reg": float(args.perp_reg),
        "ocwp_rho": float(args.ocwp_rho),
        "perp_sam_eta": float(args.perp_sam_eta),
        "online_vision": args.online_vision,
        "unfreeze_vision_layers": args.unfreeze_vision_layers if args.online_vision else 0,
        "unfreeze_text_layers": args.unfreeze_text_layers,
        "clip_dropout": args.clip_dropout,
        "tangent_edit": args.tangent_edit,
        "free_skips": args.free_skips,
        "mrc_weight": args.mrc_weight,
        "grad_checkpoint": args.grad_checkpoint if args.online_vision else False,
        "llrd": args.llrd,
        "ema_decay": args.ema_decay,
        "basis": args.basis,
        "seed": int(args.seed),
    }


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 2:
        raise ValueError("--epochs must be >= 1 and --batch-size >= 2.")
    run_dir = experiment_dir(args)
    train_dir = run_dir / "train"

    with distributed() as runtime:
        rank, world, device = runtime
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        use_dict = not bool(args.no_dict)
        train_bench = load_split(args.data_root, args.dataset, "train", args.limit,
                                 show_progress=(rank == 0), combiner_text=use_dict)
        val_bench = load_split(args.data_root, args.dataset, "val", args.val_limit,
                               show_progress=(rank == 0), combiner_text=use_dict)

        cfg = run_config(
            args, train_bench, rank,
            sources=("model_v2.py", "model_v21.py", "model_opfc.py", "data_v2.py", "train_v2.py", "eval_v2.py", "data.py", "metrics.py"),
            model_dir=args.clip_path,
        )

        with stage_directory(train_dir, cfg, args.clean, rank):
            raw_flags = ALL_VARIANTS[args.variant]
            need_dino_modes = raw_flags.get("dino_proto", False) or raw_flags.get("dino_comp", False)
            need_clip_modes = raw_flags.get("dino_comp", False)
            need_hub = raw_flags.get("hub_phi", False) or raw_flags.get("pperp", False)
            need_zca = raw_flags.get("zca_ssl", False)
            need_dino_cls = raw_flags.get("dual_kl", False) or need_dino_modes or need_hub or need_zca
            if rank == 0 and need_zca:
                from data_v2 import fit_or_load_cls_zca
                fit_or_load_cls_zca(args.assets_root, args.dataset, eps=args.zca_eps, ssl_field=args.ssl_field)
            synchronize()

            train_store = V2SplitStore(
                args.assets_root, args.dataset, "train",
                need_clip_cache=not args.online_vision,
                need_dino_cls=need_dino_cls,
                need_dino_modes=need_dino_modes,
                need_clip_modes=need_clip_modes,
                need_hub=need_hub,
                basis=args.basis,
                need_zca=need_zca,
                zca_dataset=args.dataset,
                zca_eps=args.zca_eps,
                ssl_field=args.ssl_field,
            )
            val_store = (
                V2SplitStore(
                    args.assets_root, args.dataset, "val",
                    need_clip_cache=not args.online_vision,
                    need_dino_cls=need_dino_cls,
                    need_dino_modes=need_dino_modes,
                    need_clip_modes=need_clip_modes,
                    need_hub=need_hub,
                    basis=args.basis,
                    need_zca=need_zca,
                    zca_dataset=args.dataset,
                    zca_eps=args.zca_eps,
                    ssl_field=args.ssl_field,
                )
                if rank == 0 else None
            )

            train_ds = (
                OnlineTrainTripletDataset(train_bench, train_store)
                if args.online_vision else TrainTripletDataset(train_bench, train_store)
            )
            if args.hard_cluster_size > 0:
                tgt_feats = train_store.clip_global[torch.tensor(train_ds.tgt_rows, dtype=torch.long)]
                sampler = VisualNeighborhoodBatchSampler(
                    tgt_feats,
                    batch_size=args.batch_size,
                    cluster_size=args.hard_cluster_size,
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
                    collate_fn=collate_train_batch,
                )
            else:
                sampler = (
                    DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed, drop_last=True)
                    if world > 1 else None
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
                    collate_fn=collate_train_batch,
                )
            if len(train_loader) == 0:
                raise ValueError(f"Training set ({len(train_ds)}) is smaller than batch size ({args.batch_size * world}).")

            if args.online_vision and not args.variant.startswith(("v21_", "v22_", "v3_", "v4_", "opfc")):
                raise ValueError("--online-vision is only supported for V2.1/V2.2/V3/V4/OPFC variants.")
            clip = ClipTower(args.clip_path, need_text=True, need_vision=args.online_vision).to(device)
            model_cfg = {**vars(args), **resolve_v3_hparams(args)}
            raw_model = build_v2_model(clip, args.variant, model_cfg).to(device)

            ddp_model = (
                DDP(raw_model, device_ids=[device.index], find_unused_parameters=False)
                if world > 1 else raw_model
            )

            if isinstance(raw_model, (CIRModelV21, OPFCModel)):
                param_groups = raw_model.parameter_groups(
                    args.text_lr, args.head_lr, args.weight_decay,
                    vision_lr=args.vision_lr, llrd=args.llrd,
                )
            else:
                param_groups = raw_model.parameter_groups(args.text_lr, args.head_lr, args.weight_decay)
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
                if ema is not None and "ema" in saved and saved["ema"] is not None:
                    ema.load_state_dict(saved["ema"])
                start_epoch = int(saved["meta"]["epoch"]) + 1
                best_score = float(saved["meta"]["best_score"])
                history = list(saved.get("history", []))
                if rank == 0:
                    print(f"Resumed from {last_ckpt} -> starting at epoch {start_epoch} (best={best_score:.2f})",
                          flush=True)

            if rank == 0:
                n_text = sum(p.numel() for p in raw_model.clip.text_parameters if p.requires_grad)
                n_vis = sum(p.numel() for p in raw_model.clip.vision_trainable_parameters) if args.online_vision else 0
                n_head = sum(p.numel() for p in raw_model.parameters() if p.requires_grad) - n_text - n_vis
                txt_tag = f"top-{args.unfreeze_text_layers}" if args.unfreeze_text_layers > 0 else "all"
                vis_info = (
                    f"vision={n_vis/1e6:.1f}M (top-{args.unfreeze_vision_layers} online, dino=0M frozen)"
                    if args.online_vision else "vision=0M frozen"
                )
                v3_hp = resolve_v3_hparams(args)
                print(
                    f"Train CIR V2/V3/V4 | {args.dataset} | variant={args.variant} | seed={args.seed} | "
                    f"dict={int(use_dict)} | ssl={args.ssl_field}(zca={int(need_zca)}) | "
                    f"queries={len(train_ds)} | bs={args.batch_size}x{world} | epochs={args.epochs} | "
                    f"text_lr={args.text_lr:g} vis_lr={args.vision_lr:g} head_lr={args.head_lr:g} "
                    f"llrd={args.llrd:g} cdrop={args.clip_dropout:g} drop={args.dropout:g} "
                    f"pdrop={args.patch_drop:g} fnoise={args.feat_noise:g} mrc={args.mrc_weight:g} "
                    f"gtopk={args.gate_topk} add_erase={int(v3_hp['add_erase'])} "
                    f"anneal_k={v3_hp['twin_anneal_k']:g} edit_a={v3_hp['edit_alpha']:g}(r={v3_hp['edit_rank']}) "
                    f"ortho={v3_hp['slot_ortho_weight']:g} npool={int(v3_hp['norm_proto_pool'])} "
                    f"one_way={int(args.one_way_nce)} kl={args.kl_weight:g} "
                    f"wrf={args.wrf_rho:g}(eta={args.perp_sam_eta:g}) ocwp={args.ocwp_rho:g} "
                    f"cap={args.off_plane_cap:g} preg={args.perp_reg:g} ema={args.ema_decay:g} | "
                    f"params: text={n_text/1e6:.1f}M ({txt_tag}) {vis_info} head={n_head/1e6:.2f}M | {train_dir}",
                    flush=True,
                )

            for epoch in range(start_epoch, args.epochs + 1):
                t_ep = time.perf_counter()
                if sampler is not None:
                    sampler.set_epoch(epoch)
                ddp_model.train()
                active_wrf = (args.wrf_rho > 0.0) and (epoch > args.warmup_epochs)
                active_ocwp = (args.ocwp_rho > 0.0) and (epoch > args.warmup_epochs)
                if isinstance(raw_model, OPFCModel):
                    raw_model.set_ocwp_active(active_ocwp)

                metric_sums = {}
                steps = 0
                mode_tag = (
                    (f" [SubSAM x{args.perp_sam_eta:g}]" if abs(args.perp_sam_eta - 1.0) > 1e-6 else " [WRF]")
                    if active_wrf else (" [OCWP]" if active_ocwp else "")
                )
                bar = tqdm(
                    train_loader,
                    desc=f"Epoch {epoch:02d}/{args.epochs:02d}{mode_tag}",
                    disable=(rank != 0),
                )
                for raw_batch in bar:
                    batch = move_batch(raw_batch, device, dtype=torch.bfloat16)
                    m = step_with_optional_wrf(
                        ddp_model, batch, optimizer, args.grad_clip, args.wrf_rho, active_wrf
                    )
                    if ema is not None:
                        ema.update(raw_model)
                    scheduler.step()
                    for k, v in m.items():
                        metric_sums[k] = metric_sums.get(k, 0.0) + v
                    steps += 1
                    if rank == 0:
                        bar.set_postfix(loss=f"{m['total']:.3f}", cos=f"{m['gal_cos']:.3f}",
                                        tau=f"{m['scale']:.1f}")

                train_metrics = reduce_epoch_metrics(metric_sums, steps, device)
                train_sec = time.perf_counter() - t_ep

                # Evaluate on rank 0 at the end of every epoch (using EMA weights when enabled).
                synchronize()
                if rank == 0:
                    if ema is not None:
                        with ema.apply_to(raw_model):
                            val_summary, val_sec = evaluate_in_memory(
                                raw_model, val_bench, val_store, device,
                                protocol="both", batch_size=args.val_batch_size,
                                num_workers=args.num_workers, show_progress=False,
                            )
                    else:
                        val_summary, val_sec = evaluate_in_memory(
                            raw_model, val_bench, val_store, device,
                            protocol="both", batch_size=args.val_batch_size,
                            num_workers=args.num_workers, show_progress=False,
                        )
                    score, val_brief = primary_val_score(args.dataset, val_summary)
                    improved = score > best_score
                    if improved:
                        best_score = score

                    lrs = {g["name"]: g["lr"] for g in optimizer.param_groups}
                    entry = {
                        "epoch": epoch,
                        "wrf": active_wrf,
                        "ema": bool(ema is not None),
                        "lr_text": round(lrs["clip_text"], 8),
                        "lr_vision": round(lrs.get("clip_vision", 0.0), 8),
                        "lr_head": round(lrs["head"], 8),
                        "train_sec": round(train_sec, 1),
                        "val_sec": round(val_sec, 1),
                        "train": train_metrics,
                        "val": val_brief,
                        "is_best": improved,
                    }
                    history.append(entry)

                    payload = {
                        "meta": build_meta(args, epoch, best_score),
                        "weights": raw_model.export_state(),
                        "ema": ema.state_dict() if ema is not None else None,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "history": history,
                    }
                    save_tensor(last_ckpt, payload)
                    if improved:
                        best_payload = {
                            "meta": build_meta(args, epoch, best_score),
                            "weights": ema.export_state() if ema is not None else raw_model.export_state(),
                            "val_summary": val_summary,
                        }
                        save_tensor(train_dir / "best.pt", best_payload)

                    write_json(train_dir / "history.json", history)
                    save_curves(history, train_dir / "curves.png", args.dataset)

                    val_str = " | ".join(f"{k}={v:.2f}" for k, v in val_brief.items())
                    gate_str = (
                        f" q_sk={train_metrics['q_skip']:.2f} g_sk={train_metrics['gal_skip']:.2f}"
                        if "q_skip" in train_metrics else ""
                    )
                    mrc_str = f" mrc={train_metrics['mrc']:.3f}" if train_metrics.get("mrc", 0.0) > 0.0 else ""
                    ortho_str = f" ortho={train_metrics['ortho']:.3f}" if train_metrics.get("ortho", 0.0) > 0.0 else ""
                    rank_str = f" srank={train_metrics['slot_rank']:.2f}" if "slot_rank" in train_metrics else ""
                    lam_str = f" lam_p={train_metrics['lam_perp']:.3f}" if "lam_perp" in train_metrics else ""
                    mark = " ★ NEW BEST" if improved else ""
                    print(
                        f"[Ep {epoch:02d}/{args.epochs:02d}] "
                        f"loss={train_metrics['total']:.3f} (nce={train_metrics['nce']:.3f} kl={train_metrics['kl']:.3f}{mrc_str}{ortho_str} phi={train_metrics['phi']:.3f}{lam_str}) | "
                        f"gal_cos={train_metrics['gal_cos']:.3f} tau={train_metrics['scale']:.1f} "
                        f"alpha={train_metrics['dino_alpha']:.3f} gamma={train_metrics['hub_gamma']:.3f}{gate_str}{rank_str} | "
                        f"{val_str} | {train_sec:.0f}s+{val_sec:.0f}s{mark}",
                        flush=True,
                    )
                synchronize()

            if rank == 0:
                print(f"\n训练完成 (Training finished) | best_score={best_score:.2f} | ckpt={train_dir / 'best.pt'}",
                      flush=True)


if __name__ == "__main__":
    main()
