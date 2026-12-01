"""Fine-tune the TIP26 COMBINER backbone and heads on CIRR or FashionIQ."""

import argparse
from pathlib import Path
import random

import faiss
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from data import load_split
import metrics
from runtime import atomic_file, digest_file, distributed, inputs_signature, stage_directory, synchronize
from .checkpoints import EpochCheckpoints, state_bytes
from .engine import create_model, Images, TrainingObjective
from .evaluate import evaluate
from .prepare import REVISION


def shuffled_loader(dataset, args, epoch, phase, rank, world):
    # The release independently shuffles the clustering and optimizer loaders,
    # drops their final partial batch, and addresses clusters by batch offset.
    seed = 42 + 2 * epoch + phase
    rng = torch.Generator().manual_seed(seed)
    n = len(dataset) // args.batch_size * args.batch_size
    order = torch.randperm(len(dataset), generator=rng)[:n].view(-1, args.batch_size)
    local = order.chunk(world, dim=1)[rank].flatten().tolist()
    return DataLoader(Subset(dataset, local), batch_size=args.batch_size // world, num_workers=args.workers,
                      pin_memory=True, generator=torch.Generator().manual_seed(seed + rank))


@torch.no_grad()
def semantic_centers(model, dataset, args, epoch, rank, world, device):
    model.eval()
    loader = shuffled_loader(dataset, args, epoch, 0, rank, world)
    # Unvisited tail rows remain zero exactly as in upstream compute_features.
    vectors = np.zeros((len(dataset), 1024), np.float32) if rank == 0 else None
    for step, (_, _, images) in enumerate(tqdm(loader, desc="Cluster targets", disable=rank != 0)):
        values = model.extract_retrieval_target(images.to(device))
        if world > 1:
            parts = [torch.empty_like(values) for _ in range(world)]
            dist.all_gather(parts, values.contiguous())
            values = torch.cat(parts)
        if rank == 0:
            start = step * args.batch_size
            vectors[start:start + args.batch_size] = values.float().cpu().numpy()
    ids = torch.empty(len(dataset), dtype=torch.long, device=device)
    centers = torch.empty(args.clusters, 1024, device=device)
    if rank == 0:
        # Retain the public FAISS Kmeans call and its Python attribute assignments.
        # Density is omitted: COMBINER.compute_loss only consumes IDs and centroids.
        kmeans = faiss.Kmeans(1024, args.clusters)
        kmeans.niter, kmeans.nredo, kmeans.seed = 20, 5, 0
        kmeans.max_points_per_centroid, kmeans.min_points_per_centroid = 500, 5
        kmeans.index = faiss.IndexFlatIP(1024)
        kmeans.train(vectors)
        _, assignments = kmeans.index.search(vectors, 1)
        ids.copy_(torch.from_numpy(assignments[:, 0]))
        centers.copy_(torch.from_numpy(kmeans.centroids))
    if world > 1:
        dist.broadcast(ids, 0)
        dist.broadcast(centers, 0)
    return ids, centers


def validation_score(result, dataset):
    if dataset == "cirr":
        return sum(result["metrics"][key] for key in ("R@1", "R@5", "R@10", "R@50", "Rs@1", "Rs@2", "Rs@3"))
    return sum(row["R@10"] for row in result["categories"].values())


def optimizer_steps(optimizer, parameter):
    # AdamW creates its state lazily. GradScaler may skip an update on FP16 overflow.
    state = optimizer.state.get(parameter)
    return int(state["step"].item()) if state else 0


def plot(history, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    axes[0].plot(epochs, [row["loss"] for row in history], marker="o")
    axes[0].set(xlabel="Epoch", ylabel="Mean training loss")
    axes[1].plot(epochs, [row["selection_score"] for row in history], marker="o")
    axes[1].set(xlabel="Epoch", ylabel="Validation selection score")
    fig.tight_layout()
    with atomic_file(path, "wb") as out:
        fig.savefig(out, format="png", dpi=140)
    plt.close(fig)


def fit(args, rank, world, device):
    if args.batch_size % world or min(args.batch_size, args.eval_batch_size, args.epochs, args.clusters) < 1:
        raise ValueError("Positive batch sizes, epochs and clusters required. Global batch must divide by world size.")
    if args.encoder_microbatch < 0 or args.workers < 0:
        raise ValueError("Encoder microbatch and workers must be nonnegative")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    bench = load_split(args.data_root, args.dataset, "train", args.limit, rank == 0, combiner_training=True)
    val = load_split(args.data_root, args.dataset, "val", args.val_limit, rank == 0)
    use_clusters = args.rho > 0 or args.mu > 0
    if len(bench.queries) < args.batch_size or (args.epochs > 1 and use_clusters and len(bench.queries) < args.clusters):
        raise ValueError("Need at least one full training batch and at least as many training rows as clusters")
    architecture = dict(global_tokens=args.global_tokens, local_tokens=args.local_tokens, temperature=args.temperature)
    config = {k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()
              if k not in {"output_dir", "clean"}}
    config.update(source=REVISION, protocol=metrics.PROTOCOL, world_size=world,
                  inputs=inputs_signature(args, bench) if rank == 0 else "",
                  val_inputs=inputs_signature(args, val) if rank == 0 else "",
                  clip_sha256=digest_file(args.clip_path) if rank == 0 else "", seed=42)
    with stage_directory(args.output_dir, config, args.clean, rank):
        checkpoints = EpochCheckpoints(args.output_dir)
        if rank == 0:
            checkpoints.recover()
        synchronize()
        if checkpoints.complete.is_file():
            return
        if not args.save_restart and (args.output_dir / "history.json").exists():
            raise RuntimeError("This interrupted run saved best weights only. Use --clean to restart.")
        model, train_transform, val_transform = create_model(args.clip_path, **architecture)
        model = model.to(device)
        if args.checkpoint_encoder:
            # OpenCLIP 2.24 uses reentrant checkpointing. The same visual block is
            # invoked for both images; non-reentrant wrappers also support DDP's
            # unused-parameter detection and preserve the upstream state-dict keys.
            clip = model.backbone.clip
            for tower in (clip.visual.transformer, clip.transformer):
                for i, block in enumerate(tower.resblocks):
                    tower.resblocks[i] = checkpoint_wrapper(block)
        dataset = Images(bench, bench.queries, train_transform, "triplet")
        groups = [{"params": [p for n,p in model.named_parameters() if "clip" in n], "lr":args.clip_lr},
                  {"params": [p for n,p in model.named_parameters() if "clip" not in n], "lr":args.lr}]
        optimizer = torch.optim.AdamW(groups, weight_decay=0.01, foreach=False)
        scaler = torch.amp.GradScaler("cuda")
        objective = TrainingObjective(model, args.encoder_microbatch)
        if world > 1:
            objective = DistributedDataParallel(objective, device_ids=[device.index], find_unused_parameters=True,
                                               gradient_as_bucket_view=True)
        start_epoch, history = checkpoints.restore(model, optimizer, scaler)
        if rank == 0:
            if history:
                plot(history, args.output_dir / "loss.png")
            clip = model.backbone.clip
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"TIP26 COMBINER | {args.dataset} train={len(dataset)} val={len(val.queries)} | "
                  f"ViT-H-14 | global batch={args.batch_size} | encoder microbatch={args.encoder_microbatch} "
                  f"| block checkpoint={args.checkpoint_encoder} | epoch={start_epoch}/{args.epochs} | "
                  f"k-means={args.clusters} | pairing=release (independent shuffles)", flush=True)
            print(f"ViT-H/14 | image/text blocks={len(clip.visual.transformer.resblocks)}/"
                  f"{len(clip.transformer.resblocks)} | final image/text tokens → "
                  f"{args.global_tokens} global + {args.local_tokens} local prototypes | "
                  f"{trainable:,} parameters enabled for training", flush=True)
        for epoch in range(start_epoch, args.epochs):
            # Epoch-based seeds make restarting independent of prior data-loader workers.
            random.seed(42 + epoch + rank)
            np.random.seed(42 + epoch + rank)
            torch.manual_seed(42 + epoch + rank)
            if epoch + 1 in (5, 10):
                for group in optimizer.param_groups:
                    group["lr"] *= 0.1
            state = semantic_centers(model, dataset, args, epoch, rank, world, device) if epoch and use_clusters else None
            model.train()
            loader = shuffled_loader(dataset, args, epoch, 1, rank, world)
            starts_at = optimizer_steps(optimizer, model.loss_T)
            totals = torch.zeros(5, device=device)
            bar = tqdm(loader, desc=f"Epoch {epoch+1}/{args.epochs}", disable=rank != 0)
            for i, (reference, captions, target) in enumerate(bar):
                optimizer.zero_grad(set_to_none=True)
                centers = None
                if state is not None:
                    cluster_ids, prototypes = state
                    centers = prototypes[cluster_ids[i*args.batch_size:(i+1)*args.batch_size]]
                with torch.autocast("cuda", dtype=torch.float16):
                    parts = objective(reference.to(device), list(captions), target.to(device), centers)
                    loss = parts["rank"] + args.rho*parts["cls"] + args.kappa*parts["kl_p"] + args.mu*parts["kl_c"]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite COMBINER loss at epoch {epoch+1}, batch {i+1}")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                totals += torch.stack([loss, parts["rank"], parts["cls"], parts["kl_p"], parts["kl_c"]]).detach()
                if rank == 0 and (i == 0 or (i + 1) % 10 == 0):
                    bar.set_postfix(loss=f"{loss.item():.4f}", gpu_GiB=f"{torch.cuda.max_memory_allocated()/2**30:.1f}")
            optimizer.zero_grad(set_to_none=True)
            updates = optimizer_steps(optimizer, model.loss_T) - starts_at
            if updates == 0:
                raise FloatingPointError(f"GradScaler skipped all {len(loader)} batches in epoch {epoch+1}. "
                                         "A debug run needs enough batches for FP16 loss-scale adjustment.")
            if rank == 0:
                print(f"Epoch {epoch+1} | optimizer updates={updates}/{len(loader)} "
                      f"| FP16 scale={scaler.get_scale():g}", flush=True)
            if rank == 0 and epoch == start_epoch:
                weight_bytes = state_bytes(model.state_dict())
                moment_bytes = state_bytes(optimizer.state_dict()["state"])
                print(f"Checkpoint size | model={weight_bytes/2**30:.2f} GiB, AdamW={moment_bytes/2**30:.2f} GiB "
                      f"| two restart epochs + distinct best model up to "
                      f"{(3*weight_bytes+2*moment_bytes)/2**30:.2f} GiB in this run", flush=True)
            # Recompute a partially written validation if the epoch has to replay.
            eval_dir = args.output_dir / "validation" / f"epoch-{epoch+1}"
            result = evaluate(model, val_transform, val, eval_dir, dict(config, epoch=epoch+1),
                              args.eval_batch_size, args.workers, rank, world, clean=True)
            if rank == 0:
                means = (totals/len(loader)).tolist()
                score = validation_score(result, args.dataset)
                history.append(dict(epoch=epoch+1, selection_score=score, optimizer_updates=updates,
                                    **dict(zip(("loss","rank","cls","kl_p","kl_c"), means, strict=True))))
                weights = dict(source=REVISION, dataset=args.dataset, architecture=architecture,
                               model=model.state_dict(), epoch=epoch+1)
                plot(history, args.output_dir / "loss.png")
                checkpoints.publish(weights, optimizer, scaler, history, args.save_restart, epoch+1 == args.epochs)
            synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["cirr", "fashioniq"], required=True)
    parser.add_argument("--clip-path", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32, help="Combined optimizer batch across GPUs")
    parser.add_argument("--encoder-microbatch", type=int, default=0)
    parser.add_argument("--checkpoint-encoder", action="store_true")
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--clusters", type=int, default=1900)
    parser.add_argument("--global-tokens", type=int, default=4)
    parser.add_argument("--local-tokens", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--clip-lr", type=float, default=1e-6)
    parser.add_argument("--rho", type=float, default=1.6)
    parser.add_argument("--kappa", type=float, default=0.5)
    parser.add_argument("--mu", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--save-restart", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    with distributed() as runtime:
        fit(args, *runtime)


if __name__ == "__main__":
    main()
