"""Jointly train the query and gallery branches of SR-LKA on frozen Base features."""

import math
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

from data import load_split
from gallery_cache import shards
from metrics import scope_signature
from runtime import (arguments, atomic_file, digest_file, distributed, experiment_dir, inputs_signature,
                     model_signature, read_json, save_tensor, stage_directory, synchronize, write_json)
from sr_lka.features import load_tensor, training_features
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.joint import JointVisualHead
from sr_lka.visual_cache import VISUAL_TEMPERATURE, training_visual_features


def publish(dest, args, head, base_model, calibration):
    model_args = dict(mode="sr_lka", architecture="joint_visual", layer=14,
                      dim=args.dim, score_width=args.score_width, factors=args.factors,
                      beta=args.beta, visual_temperature=VISUAL_TEMPERATURE)
    weights = {"adapter": {name: value.detach().cpu() for name, value in head.state_dict().items()},
               "visual_calibration": {name: value.detach().cpu() for name, value in calibration.items()}}
    save_tensor(dest / "adapter.pt", dict(dataset=args.dataset, base_model=base_model,
                                         model_args=model_args, weights=weights))


def plot_loss(history, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot([row["epoch"] for row in history], [row["loss"] for row in history], marker="o")
    ax.set(xlabel="Epoch", ylabel="Training cross-entropy")
    fig.tight_layout()
    with atomic_file(path, "wb") as stream:
        fig.savefig(stream, format="png", dpi=140)
    plt.close(fig)


def prepare_inputs(args, bench, inputs, signature, rank, world, device):
    names, features = training_features(args, bench, inputs, signature, rank, world, device)
    residuals, calibration = training_visual_features(args, bench, names, features, inputs,
                                                      signature, rank, world, device)
    return names, features, residuals, calibration


def fit(args, dest, bench, rows, names, features, residuals, calibration, signature, rank, world, device):
    gallery = GalleryObjective(bench, rows, names, F.normalize(features.images, dim=1))
    q = features.query
    torch.manual_seed(42)
    head = JointVisualHead(q.size(1), args.dim, args.score_width, args.factors, args.beta).to(device)
    model = DistributedDataParallel(head, device_ids=[device.index]) if world > 1 else head
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=.01)
    steps = math.ceil(len(q) / args.global_batch)
    total = args.epochs * steps
    warm = int(.05 * total)

    def rate(step):
        if step < warm:
            return (step + 1) / warm
        return .5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    checkpoint = dest / "checkpoint.pt"
    history = []
    if checkpoint.is_file():
        saved = load_tensor(checkpoint)
        head.load_state_dict(saved["head"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["schedule"])
        history = saved["history"]
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(len(history), args.epochs):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        order = torch.randperm(len(q), generator=torch.Generator().manual_seed(42 + epoch)).to(device)
        accumulated = q.new_zeros(())
        for a, b in tqdm(shards(len(q), args.global_batch), total=steps, desc=f"SR-LKA epoch {epoch + 1}",
                         disable=rank != 0):
            ids = order[a:b]
            local = ids[rank::world]
            # Recompute the trainable gallery projection under autograd for every optimizer step.
            scores = model(q[local], gallery.gallery[gallery.ref[local]], *features.batch(local),
                           gallery.gallery, residuals)
            loss = gallery.loss_from_scores(scores, local, args.temperature)
            optimizer.zero_grad(set_to_none=True)
            (loss * (world / len(ids))).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            accumulated += loss.detach()
        if world > 1:
            dist.all_reduce(accumulated)
        torch.cuda.synchronize(device)
        value = float(accumulated / len(q))
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite training loss at epoch {epoch + 1}")
        history.append(dict(epoch=epoch + 1, loss=value, seconds=time.perf_counter() - start))
        if rank == 0:
            save_tensor(checkpoint, dict(head=head.state_dict(), optimizer=optimizer.state_dict(),
                                         schedule=scheduler.state_dict(), history=history))
            write_json(dest / "history.json", history)
            print(history[-1], flush=True)
        synchronize()
    if rank == 0:
        # Also repair a history file if a previous process stopped immediately after checkpoint publication.
        write_json(dest / "history.json", history)
        plot_loss(history, dest / "loss.png")
        write_json(dest / "timing.json", dict(train_queries=len(q), epochs=args.epochs, optimizer_steps=total,
                   train_seconds=sum(row["seconds"] for row in history), train_gallery=gallery.gallery_counts,
                   trainable_parameters=sum(p.numel() for p in head.parameters()),
                   peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20))
        publish(dest, args, head, signature, calibration)


def main():
    parser = arguments(__doc__)
    parser.set_defaults(run="sr_lka_joint")
    parser.add_argument("--mode", choices=["sr_lka"], default="sr_lka")
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--score-width", type=int, default=32)
    parser.add_argument("--factors", type=int, default=32, help="Number of training edit directions.")
    parser.add_argument("--beta", type=float, default=.1, help="Maximum local correction to the global score.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--global-batch", type=int, default=256)
    parser.add_argument("--cache-batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--cache-only", action="store_true", help="Prepare and verify frozen training inputs.")
    args = parser.parse_args()
    if (min(args.dim, args.score_width, args.factors, args.epochs, args.global_batch, args.cache_batch_size) < 1
            or args.limit < 0 or not all(math.isfinite(x) and x > 0 for x in (args.lr, args.temperature, args.beta))):
        parser.error("Expected positive model dimensions, batch sizes, learning rate, temperature and beta, and limit >= 0")
    dest = experiment_dir(args) / "train/sr_lka"
    with distributed() as (rank, world, device):
        complete = load_split(args.data_root, args.dataset, "train")
        bench = load_split(args.data_root, args.dataset, "train", args.limit) if args.limit else complete
        if rank == 0:
            signature = model_signature(args.model_path)
            inputs = inputs_signature(args, bench)
        else:
            signature, inputs = None, None
        if world > 1:
            shared = [signature, inputs]
            dist.broadcast_object_list(shared, src=0, device=device)
            signature, inputs = shared
        if args.cache_only:
            prepare_inputs(args, bench, inputs, signature, rank, world, device)
            return
        root = Path(__file__).parent
        sources = ("train.py", "encoder.py", "model.py", "joint.py", "features.py", "visual_cache.py",
                   "gallery_objective.py")
        config = dict(dataset=args.dataset, mode=args.mode, architecture="joint_visual", base_model=signature,
                      train_scope=scope_signature(complete), selected_scope=scope_signature(bench), inputs=inputs,
                      limit=args.limit, dim=args.dim, score_width=args.score_width, factors=args.factors,
                      beta=args.beta, visual_temperature=VISUAL_TEMPERATURE, seed=42, epochs=args.epochs,
                      global_batch=args.global_batch, cache_batch_size=args.cache_batch_size, world=world,
                      lr=args.lr, temperature=args.temperature, source={s: digest_file(root / s) for s in sources})
        adapter = dest / "adapter.pt"
        manifest = dest / "config.json"
        stage_config = config
        if not args.clean and adapter.is_file() and manifest.is_file():
            saved = read_json(manifest)
            # A completed fit can be reused across launch sizes; preserve its recorded settings.
            stage_config = {**config, **{k: saved[k] for k in ("world", "cache_batch_size") if k in saved}}
        with stage_directory(dest, stage_config, args.clean, rank):
            if adapter.is_file():
                if rank == 0:
                    print(f"Already trained: {adapter}", flush=True)
                return
            if read_json(manifest) != config:
                raise ValueError("Resuming an incomplete fit requires the original training and launch settings")
            training = prepare_inputs(args, bench, inputs, signature, rank, world, device)
            fit(args, dest, complete, bench.queries, *training, signature, rank, world, device)


if __name__ == "__main__":
    main()
