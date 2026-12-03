"""Train the aligned-token SR-LKA head on frozen Base features."""

import math
from pathlib import Path
import shutil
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
from sr_lka.model import WeightedPlane


def publish(dest, args, head, base_model):
    model_args = dict(mode="sr_lka", architecture="aligned_tokens", layer=14,
                      dim=args.dim, score_width=args.score_width)
    weights = {name: value.detach().cpu() for name, value in head.state_dict().items()}
    save_tensor(dest / "adapter.pt", dict(dataset=args.dataset, base_model=base_model,
                                         model_args=model_args, weights={"adapter": weights}))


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


def export_trained(args, dest, complete, signature, rank):
    source = args.from_trained / "train/math_token"
    val_dir = args.from_trained / "eval/math_token/val/all"
    adapter = source / "adapter.pt"
    recipe, val_cfg = read_json(source / "config.json"), read_json(val_dir / "config.json")
    state = load_tensor(adapter)
    checksum = digest_file(adapter)
    expected = dict(dataset=args.dataset, split="train", arm="aligned", limit=args.limit,
                    width=args.dim, score_width=args.score_width, seed=42, train_scope=scope_signature(complete))
    if (any(recipe.get(key) != value for key, value in expected.items())
            or state["base_model"] != signature or state["dataset"] != args.dataset or state["arm"] != "aligned"
            or (state["width"], state["score_width"]) != (args.dim, args.score_width)
            or val_cfg.get("dataset") != args.dataset or val_cfg.get("arm") != "aligned"
            or val_cfg.get("split") != "val" or val_cfg.get("limit") != 0
            or val_cfg.get("adapter_sha256") != checksum or not (val_dir / "metrics.json").is_file()):
        raise ValueError("The source must be the aligned head evaluated on this dataset with this Base model")
    config = dict(dataset=args.dataset, mode="sr_lka", architecture="aligned_tokens", base_model=signature,
                  source_run=args.from_trained.name, adapter_sha256=checksum,
                  training_manifest=digest_file(source / "config.json"),
                  validation_manifest=digest_file(val_dir / "config.json"))
    with stage_directory(dest, config, args.clean, rank):
        if rank == 0:
            # Strict loading checks parameter names and shapes without refitting the validated model.
            head = WeightedPlane(state["hidden"], args.dim, args.score_width)
            head.load_state_dict(state["head"], strict=True)
            for name in ("timing.json", "history.json", "loss.png"):
                with (source / name).open("rb") as old, atomic_file(dest / name, "wb") as new:
                    shutil.copyfileobj(old, new)
            # Publish last, so a successful checkpoint also implies complete ancillary files.
            if not (dest / "adapter.pt").exists():
                publish(dest, args, head, signature)
            print(f"Verified and exported the trained aligned head to {dest / 'adapter.pt'}", flush=True)


def fit(args, dest, bench, rows, names, features, signature, rank, world, device):
    gallery = GalleryObjective(bench, rows, names, F.normalize(features.images, dim=1))
    q = features.query
    torch.manual_seed(42)
    head = WeightedPlane(q.size(1), args.dim, args.score_width).to(device)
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
            encoded = model(q[local], gallery.gallery[gallery.ref[local]], *features.batch(local))
            loss = gallery.loss_sum(encoded, local, args.temperature)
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
        publish(dest, args, head, signature)


def main():
    parser = arguments(__doc__)
    parser.set_defaults(run="sr_lka_tokens")
    parser.add_argument("--mode", choices=["sr_lka"], default="sr_lka")
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--score-width", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--global-batch", type=int, default=256)
    parser.add_argument("--cache-batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--temperature", type=float, default=.05)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--cache-only", action="store_true", help="Prepare and verify frozen training inputs.")
    action.add_argument("--from-trained", type=Path, metavar="RUN", help="Export a verified aligned research run.")
    args = parser.parse_args()
    if (min(args.dim, args.score_width, args.epochs, args.global_batch, args.cache_batch_size) < 1 or args.limit < 0
            or not all(math.isfinite(x) and x > 0 for x in (args.lr, args.temperature))):
        parser.error("Training dimensions, batch sizes, learning rate and temperature must be positive")
    dest = experiment_dir(args) / "train/sr_lka"
    with distributed() as (rank, world, device):
        complete = load_split(args.data_root, args.dataset, "train")
        bench = load_split(args.data_root, args.dataset, "train", args.limit) if args.limit else complete
        if rank == 0:
            signature = model_signature(args.model_path)
            inputs = inputs_signature(args, bench) if args.from_trained is None else None
        else:
            signature, inputs = None, None
        if world > 1:
            shared = [signature, inputs]
            dist.broadcast_object_list(shared, src=0, device=device)
            signature, inputs = shared
        if args.from_trained is not None:
            export_trained(args, dest, complete, signature, rank)
            return
        if args.cache_only:
            training_features(args, bench, inputs, signature, rank, world, device)
            return
        root = Path(__file__).parent
        sources = ("train.py", "encoder.py", "model.py", "features.py", "gallery_objective.py")
        config = dict(dataset=args.dataset, mode=args.mode, architecture="aligned_tokens", base_model=signature,
                      train_scope=scope_signature(complete), selected_scope=scope_signature(bench), inputs=inputs,
                      limit=args.limit, dim=args.dim, score_width=args.score_width, seed=42, epochs=args.epochs,
                      global_batch=args.global_batch, cache_batch_size=args.cache_batch_size, world=world,
                      lr=args.lr, temperature=args.temperature, source={s: digest_file(root / s) for s in sources})
        with stage_directory(dest, config, args.clean, rank):
            if (dest / "adapter.pt").is_file():
                if rank == 0:
                    print(f"Already trained: {dest / 'adapter.pt'}", flush=True)
                return
            names, features = training_features(args, bench, inputs, signature, rank, world, device)
            fit(args, dest, complete, bench.queries, names, features, signature, rank, world, device)


if __name__ == "__main__":
    main()
