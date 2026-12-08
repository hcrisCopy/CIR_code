"""Single-stage end-to-end training on frozen visual feature caches.

Both CLIP-ViT-H/14 vision and DINOv3-ViT-L/16 vision remain 100% frozen; each step runs
only the LoRA-adapted CLIP text tower plus lightweight downstream modules. Supports both
single-GPU debugging and single-node multi-GPU DDP (torchrun).

Candidate pool per query i (columns of shape [B, B + 2 + E]):
  col 0         target_i                             (positive)
  cols 1..B     targets of all queries in the batch  (in-batch negatives; self/duplicates masked)
  col B + 1     reference_i                          (explicit near-duplicate negative)
  cols B + 2..  CIRR group revisions / FashionIQ static visual neighbours

Losses:
  L1            InfoNCE(S1 / tau1) over the full candidate pool
  L1_rerank     InfoNCE(S_final / tau2) over dynamic Top-K hard negatives (B4)
  L2            1 - phi(dq, v~_t - v~_r) displacement calibration (B2..B4)
  L3            adaptive reference-vanishing loss on Q- (B4)

Examples (run from CIR_code/):
  python train.py --dataset fashioniq --run ours-b4 --variant B4 --epochs 10 --batch-size 128
  python -m torch.distributed.run --standalone --nproc_per_node=8 -- train.py \
    --dataset fashioniq --run ours-b4 --variant B4 --epochs 10 --batch-size 64
"""

import argparse
import math
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

import assets
from backbone import ClipTower
from data import load_split
from datapool import FeaturePool, ShardedBatchSampler, TrainQueries, load_static_neighbors
from method import CIRModel, VARIANT_FLAGS
from runtime import distributed, experiment_dir, synchronize, write_json
from spec import POOL_PER_QUERY, TEXT_LORA_ALPHA, TEXT_LORA_RANK


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--variant", default="B4", choices=sorted(VARIANT_FLAGS))
    parser.add_argument("--run", default="ours-b4", help="Run folder under ../CIR_data/runs/<dataset>/.")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--clip-path", type=Path,
                        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--basis", choices=["displacement", "static"], default="static")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128, help="Queries per GPU per step.")
    parser.add_argument("--lr-text", type=float, default=1e-4, help="Learning rate for text LoRA.")
    parser.add_argument("--lr-head", type=float, default=3e-4, help="Learning rate for heads.")
    parser.add_argument("--lora-rank", type=int, default=TEXT_LORA_RANK)
    parser.add_argument("--lora-alpha", type=int, default=TEXT_LORA_ALPHA)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--tau1", type=float, default=0.07)
    parser.add_argument("--tau2", type=float, default=0.07)
    parser.add_argument("--alpha1", type=float, default=0.5, help="Weight of displacement loss L2.")
    parser.add_argument("--alpha2", type=float, default=0.3, help="Weight of vanish loss L3.")
    parser.add_argument("--hard-pool", type=int, default=POOL_PER_QUERY,
                        help="Top-K candidates entering the online local rerank.")
    parser.add_argument("--no-lora", action="store_true", help="Freeze text tower (diagnostic).")
    parser.add_argument("--limit", type=int, default=0, help="First N train queries (smoke debug).")
    parser.add_argument("--save-every", type=int, default=0, help="Save checkpoint every N steps.")
    parser.add_argument("--clean", action="store_true", help="Discard previous run and start fresh.")
    return parser.parse_args()


def build_pool(batch, device):
    """Assemble candidate row table [B, C] and false-negative duplicate-target mask."""
    own_target = batch["target_row"].to(device)                      # [B]
    own_ref = batch["reference_row"].to(device)                      # [B]
    bsz = own_target.shape[0]

    # All targets in the current batch serve as shared in-batch negatives.
    in_batch = own_target.unsqueeze(0).expand(bsz, bsz)              # [B, B]
    extras = [row.to(device) for row in batch["extra_rows"]]
    width = max((len(r) for r in extras), default=0)
    if width > 0:
        padded = own_ref.unsqueeze(1).expand(bsz, width).clone()
        for i, row in enumerate(extras):
            if len(row):
                padded[i, :len(row)] = row
    else:
        padded = torch.empty((bsz, 0), dtype=torch.long, device=device)

    columns = torch.cat([
        own_target.unsqueeze(1),    # col 0: positive target
        in_batch,                   # cols 1..B: in-batch targets
        own_ref.unsqueeze(1),       # col B+1: own reference (near-duplicate negative)
        padded,                     # cols B+2..: group / static hard negatives
    ], dim=1)

    # Mask any negative column that equals this query's true target (including diagonal col 1+i).
    dup_target_mask = columns.eq(own_target.unsqueeze(1))
    dup_target_mask[:, 0] = False
    ref_col = bsz + 1
    return columns, dup_target_mask, ref_col


def prepare_batch(pool, batch, flags, device):
    """Slice all cached tensors required by one training step onto GPU."""
    ref_row = batch["reference_row"]
    columns, dup_mask, ref_col = build_pool(batch, device)
    unique_rows, inverse = torch.unique(columns.reshape(-1), return_inverse=True)
    inverse = inverse.reshape(columns.shape)
    unique_cpu = unique_rows.cpu()

    tensors = {
        "ref_clip": pool.clip_global[ref_row].to(device),
        "ref_dino": pool.dino_cls[ref_row].to(device),
        "cand_clip": pool.clip_global[unique_cpu].to(device),
        "cand_dino": pool.dino_cls[unique_cpu].to(device),
        "inverse": inverse,
        "dup_target_mask": dup_mask,
        "ref_col": ref_col,
    }
    if flags["gate"]:
        tensors["ref_values"] = pool.values_of(ref_row)
    if flags["complement"]:
        tensors["gal_dino"] = pool.dino_hub_of(unique_cpu)
        tensors["ref_dino_hub"] = pool.dino_hub_of(ref_row)
    if flags["local"]:
        u_c, u_d = pool.modes_of(unique_cpu)
        tensors["cand_umode_c"] = u_c
        tensors["cand_umode_d"] = u_d
    return tensors


def plot_curves(history, save_dir):
    """Save clean training loss & learned-scalar curves."""
    if not history:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.3))
    for key, label in (("first", "S1 InfoNCE"), ("rerank", "Rerank InfoNCE"),
                       ("calibrate", "L2 Displace"), ("vanish", "L3 Vanish")):
        axes[0].plot(epochs, [row[key] for row in history], marker="o", label=label)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [row["step_norm"] for row in history], marker="s", color="tab:orange")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean ||delta q||")
    axes[1].grid(alpha=0.3)

    for key, label in (("lambda1", "lambda1 (phi)"), ("lambda2", "lambda2 (keep)"),
                       ("lambda3", "lambda3 (local)")):
        axes[2].plot(epochs, [row[key] for row in history], marker="^", label=label)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Weight")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_dir / "loss.png", dpi=140)
    plt.close(fig)


def main():
    args = parse_args()
    flags = VARIANT_FLAGS[args.variant]
    run_dir = experiment_dir(args)

    with distributed() as runtime:
        rank, world, device = runtime
        bench = load_split(args.data_root, args.dataset, "train", 0, rank == 0,
                           combiner_training=True)
        pool = FeaturePool(
            args.assets_root, bench, device,
            basis=args.basis,
            need_hub=flags["complement"],
            need_values=flags["gate"],
            need_modes=flags["local"],
        )
        static_nn = load_static_neighbors(args.assets_root, args.dataset)
        if args.limit and args.limit < len(bench.queries):
            bench.queries = bench.queries[:args.limit]
            if static_nn is not None:
                static_nn = static_nn[:args.limit]
        queries = TrainQueries(bench, pool, static_nn)
        if not len(queries):
            raise ValueError("No training queries found.")

        clip = ClipTower(args.clip_path, need_text=True, need_vision=False).to(device)
        model = CIRModel(clip, hub=pool.hub, variant=args.variant)
        if not args.no_lora:
            model.enable_text_lora(args.lora_rank, args.lora_alpha)
        model.to(device)

        if rank == 0:
            print(model.describe(), flush=True)
            print(f"Train | {args.dataset} | {args.variant} | {len(queries)} queries | "
                  f"{world} GPU(s) x {args.batch_size} = {world * args.batch_size}/step | "
                  f"{run_dir}", flush=True)

        text_params = [p for n, p in model.named_parameters() if p.requires_grad and ".lora_" in n]
        head_params = [p for n, p in model.named_parameters() if p.requires_grad and ".lora_" not in n]
        all_params = text_params + head_params
        param_groups = []
        if text_params:
            param_groups.append({"params": text_params, "lr": args.lr_text})
        if head_params:
            param_groups.append({"params": head_params, "lr": args.lr_head})

        optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
        sampler = ShardedBatchSampler(len(queries), args.batch_size, world, rank, seed=42)
        steps_per_epoch = len(sampler)
        if steps_per_epoch == 0:
            raise ValueError(
                f"batch_size={args.batch_size} x world={world} exceeds {len(queries)} queries."
            )
        total_steps = steps_per_epoch * args.epochs
        warmup = max(1, int(args.warmup_ratio * total_steps))

        def lr_lambda(step):
            if step < warmup:
                return (step + 1) / warmup
            progress = (step - warmup) / max(1, total_steps - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        net = DDP(model, device_ids=[device.index], find_unused_parameters=False) if world > 1 else model

        save_dir = run_dir / "train"
        if rank == 0:
            if args.clean and save_dir.is_dir():
                for stale in save_dir.iterdir():
                    if stale.is_file():
                        stale.unlink()
            save_dir.mkdir(parents=True, exist_ok=True)
        synchronize()

        ckpt_path = save_dir / "last.pt"
        start_epoch, start_step, history = 0, 0, []
        if ckpt_path.is_file() and not args.clean:
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            meta = payload["meta"]
            if meta["variant"] != args.variant or meta["basis"] != args.basis:
                raise ValueError(
                    f"{ckpt_path} is {meta['variant']}/{meta['basis']}, expected "
                    f"{args.variant}/{args.basis}. Use another --run or pass --clean."
                )
            model.load_trainable_state(payload["weights"])
            optimizer.load_state_dict(payload["optimizer"])
            scheduler.load_state_dict(payload["scheduler"])
            start_epoch, start_step = int(payload["epoch"]), int(payload["step"])
            history = list(payload["history"])
            if rank == 0:
                print(f"Resumed from epoch {start_epoch} step {start_step}", flush=True)

        meta_info = {
            "dataset": args.dataset,
            "variant": args.variant,
            "basis": args.basis,
            "lora": model.lora_config,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "world": world,
            "lr_text": args.lr_text,
            "lr_head": args.lr_head,
            "tau1": args.tau1,
            "tau2": args.tau2,
            "alpha1": args.alpha1,
            "alpha2": args.alpha2,
            "hard_pool": args.hard_pool,
            "queries": len(queries),
            "seed": 42,
        }
        if rank == 0:
            write_json(run_dir / "config.json", meta_info)

        def save_ckpt(epoch_idx, step_idx):
            torch.save({
                "weights": model.trainable_state(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "meta": meta_info,
                "epoch": epoch_idx,
                "step": step_idx,
                "history": history,
            }, ckpt_path)

        net.train()
        for epoch in range(start_epoch, args.epochs):
            batches = sampler.batches(epoch)
            begin = start_step if epoch == start_epoch else 0
            stat_sum = torch.zeros(4, device=device)
            extra_sum = torch.zeros(4, device=device)
            bar = tqdm(total=len(batches), initial=begin, desc=f"epoch {epoch}", unit="step",
                       disable=rank != 0)
            for step in range(begin, len(batches)):
                batch = queries.gather(batches[step])
                tensors = prepare_batch(pool, batch, flags, device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, stats, extra = net(
                        tensors, batch["caption"],
                        tau1=args.tau1, tau2=args.tau2,
                        alpha1=args.alpha1, alpha2=args.alpha2,
                        hard_pool=args.hard_pool,
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                optimizer.step()
                scheduler.step()

                stat_sum += stats.float()
                extra_sum += extra.float()
                bar.set_postfix(
                    s1=f"{stats[0].item():.3f}",
                    rr=f"{stats[1].item():.3f}",
                    cal=f"{stats[2].item():.3f}",
                    van=f"{stats[3].item():.3f}",
                )
                bar.update(1)
                if args.save_every and (step + 1) % args.save_every == 0 and rank == 0:
                    save_ckpt(epoch, step + 1)
            bar.close()

            done = len(batches) - begin
            if done > 0:
                means = (stat_sum / done).cpu()
                emeans = (extra_sum / done).cpu()
                row = {
                    "epoch": epoch,
                    "first": float(means[0]),
                    "rerank": float(means[1]),
                    "calibrate": float(means[2]),
                    "vanish": float(means[3]),
                    "step_norm": float(emeans[0]),
                    "lambda1": float(emeans[1]),
                    "lambda2": float(emeans[2]),
                    "lambda3": float(emeans[3]),
                    "lr_text": float(scheduler.get_last_lr()[0]),
                }
                history.append(row)
                if rank == 0:
                    print(
                        f"epoch {epoch} | S1 {row['first']:.4f} | rerank {row['rerank']:.4f} | "
                        f"cal {row['calibrate']:.4f} | vanish {row['vanish']:.4f} | "
                        f"|dq| {row['step_norm']:.3f} | "
                        f"lam ({row['lambda1']:.2f},{row['lambda2']:.2f},{row['lambda3']:.2f})",
                        flush=True,
                    )
            start_step = 0
            if rank == 0:
                save_ckpt(epoch + 1, 0)
                plot_curves(history, save_dir)
                write_json(save_dir / "history.json", history)
        synchronize()
        if rank == 0:
            print(f"Saved checkpoint: {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
