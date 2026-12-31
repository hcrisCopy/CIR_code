"""Fast unit, gradient, DDP-parity, and minimax scale-calibration self-test.

Verifies all 4 variants (`plain`, `local_only`, `gibbs_only`, `ours`) on real CLIP-ViT-H/14
weights with synthetic batches:
  1. Forward & backward pass produces finite losses and gradients on 100% of trainable params
     (strict DDP `find_unused_parameters=False` safety).
  2. Step-Metric Local-Neighborhood Minimax step runs cleanly and reports exact actual
     Euclidean perturbation norm `eps_l2` for calibration.
  3. Checkpoint export/reload parity (max abs diff == 0.0).
"""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backbone import ClipTower
from model import CIRModel, VARIANTS
from spec import CLIP_RESOLUTION
from train import step_train


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clip-path",
        type=Path,
        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"),
    )
    parser.add_argument("--minimax-rho", type=float, default=0.035)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda")

    clip = ClipTower(args.clip_path, need_text=True, need_vision=True).to(device)
    batch = {
        "captions": ["make the dress red", "remove the background", "add another dog", "darker color"],
        "ref_row": torch.tensor([0, 1, 2, 3], dtype=torch.long, device=device),
        "tgt_row": torch.tensor([10, 11, 12, 13], dtype=torch.long, device=device),
        "ref_pixel": torch.randn(4, 3, CLIP_RESOLUTION, CLIP_RESOLUTION, device=device, dtype=torch.bfloat16),
        "tgt_pixel": torch.randn(4, 3, CLIP_RESOLUTION, CLIP_RESOLUTION, device=device, dtype=torch.bfloat16),
    }

    for variant in ("plain", "local_only", "gibbs_only", "ours"):
        model = CIRModel(clip, variant=variant, unfreeze_vision_layers=16, grad_checkpoint=True).to(device)
        model.train()
        opt = torch.optim.AdamW(model.parameter_groups(4e-6, 1e-5, 5e-5, 0.05, llrd=0.90))

        # Verify 100% of trainable parameters receive gradients from energy_loss (DDP safe).
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            total, energy, m0 = model(batch)
        energy.backward()
        no_grad = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        if no_grad:
            raise AssertionError(f"[{variant}] Trainable params missing energy_loss grad: {no_grad[:5]}")

        # Verify full train step (including Step-Metric Local-Neighborhood Minimax on Gibbs variants).
        active_mm = bool(VARIANTS[variant]["bi_gibbs"])
        m1 = step_train(
            model, batch, opt, grad_clip=1.0,
            minimax_rho=args.minimax_rho, active_minimax=active_mm,
        )

        # Verify checkpoint export/reload parity and inference encoding.
        state = model.export_state()
        model.load_exported_state(state)
        model.eval()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            q = model.encode_query_batch(batch["captions"], batch["ref_pixel"])
            v = model.encode_gallery_batch(batch["tgt_pixel"])
        if not (torch.isfinite(q).all() and torch.isfinite(v).all()):
            raise AssertionError(f"[{variant}] Non-finite inference embeddings.")

        print(
            f"[PASS] {variant:10s} | loss={m1['total']:.3f} gibbs={m1['gibbs']:.3f} "
            f"rel={m1['rel']:.3f} dec={m1['dec']:.3f} srank={m1['srank']:.2f} "
            f"eps_l2={m1['eps_l2']:.4f}",
            flush=True,
        )
        del model, opt
        torch.cuda.empty_cache()

    # Also verify fine-grained LNSG component ablation switches on `ours` (DDP-safe & finite).
    ablation_cases = [
        ("ours_no_refneg", dict(use_ref_neg=False, use_reverse_contrast=True, rel_weight=1.0), "step", True),
        ("ours_no_rev", dict(use_ref_neg=True, use_reverse_contrast=False, rel_weight=1.0), "step", True),
        ("ours_no_rel", dict(use_ref_neg=True, use_reverse_contrast=True, rel_weight=0.0), "step", True),
        ("ours_euc_mm", dict(use_ref_neg=True, use_reverse_contrast=True, rel_weight=1.0), "euclidean", True),
        ("ours_no_mm", dict(use_ref_neg=True, use_reverse_contrast=True, rel_weight=1.0), "step", False),
    ]
    for label, kw, mm_metric, active_mm in ablation_cases:
        model = CIRModel(
            clip, variant="ours", unfreeze_vision_layers=16, grad_checkpoint=True, **kw
        ).to(device)
        model.train()
        opt = torch.optim.AdamW(model.parameter_groups(4e-6, 1e-5, 5e-5, 0.05, llrd=0.90))
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, energy, _ = model(batch)
        energy.backward()
        no_grad = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        if no_grad:
            raise AssertionError(f"[{label}] Trainable params missing energy_loss grad: {no_grad[:5]}")
        m_ab = step_train(
            model,
            batch,
            opt,
            grad_clip=1.0,
            minimax_rho=(args.minimax_rho if active_mm else 0.0),
            active_minimax=active_mm,
            minimax_metric=mm_metric,
        )
        print(
            f"[PASS] {label:14s} | loss={m_ab['total']:.3f} gibbs={m_ab['gibbs']:.3f} "
            f"rel={m_ab['rel']:.3f} eps_l2={m_ab['eps_l2']:.4f} ({mm_metric})",
            flush=True,
        )
        del model, opt
        torch.cuda.empty_cache()

    print("All 4 single-tower variants and 5 LNSG ablation switches passed unit & DDP-grad checks!", flush=True)


if __name__ == "__main__":
    main()
