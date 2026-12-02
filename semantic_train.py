"""Train a query adapter on cached, frozen Qwen features from the training split."""

import math
import random

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

from data import load_split
from gradient_cache import contrastive_loss
from runtime import (arguments, atomic_file, distributed, experiment_dir, run_config,
                     save_tensor, stage_directory, synchronize, write_json)
from semantic_cache import prepare_features
from semantic_change import (PlainAdapter, SemanticAdapter, confident_pairs, fit_basis,
                             paired_losses, transition_loss)


def epoch_batches(count, pairs, batch_size, epoch):
    """Visit every row, keeping disjoint supervised pairs in the same global batch."""
    rng = random.Random(42 + epoch)
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    batches = [[] for _ in range(math.ceil(count / batch_size))]
    paired_indices = [[] for _ in batches]
    # Deal pairs around the batches so that supervision is spread over the epoch.
    positions = list(range(len(batches)))
    rng.shuffle(positions)
    used = set()
    num_pairs = 0
    for a, b in shuffled:
        if a in used or b in used or num_pairs == len(batches) * (batch_size // 2):
            continue
        dest = positions[num_pairs % len(batches)]
        left = len(batches[dest])
        paired_indices[dest].append((left, left + 1))
        batches[dest].extend((a, b))
        used.update((a, b))
        num_pairs += 1
    rows = [i for i in range(count) if i not in used]
    rng.shuffle(rows)
    # Match the existing training convention for the final incomplete global batch.
    rows.extend(rng.sample(range(count), len(batches) * batch_size - count))
    remaining = iter(rows)
    for batch in batches:
        batch.extend(next(remaining) for _ in range(batch_size - len(batch)))
    return zip(batches, paired_indices)


def training_supervision(path, args, store, bench, rank):
    """Fit on unique training rows once, then load the identical basis on every rank."""
    file = path / "supervision.pt"
    if rank == 0 and not file.exists():
        q0, targets = store.pair_embeddings()
        pairs = confident_pairs([q.reference for q in bench.queries], [q.caption for q in bench.queries],
                                [q.target for q in bench.queries], q0, targets, margin=args.confidence_margin)
        del q0, targets
        state = None
        if args.mode == "semantic_change":
            reference, target, language = store.summaries()
            state = fit_basis(reference, language, target, args.change_rank, ridge=args.ridge)
        save_tensor(file, {"basis": state, "pairs": pairs})
    synchronize()
    return torch.load(file, map_location="cpu", weights_only=True)


def loss_on_batch(network, adapter, data, ids, pairs, args, rank, world):
    query, pred = network(*(data[key] for key in ("visual", "visual_mask", "text", "text_mask", "eos", "q0")))
    nce = contrastive_loss(query, data["target"], ids, rank, world, args.temperature)
    if args.mode == "frozen_adapter":
        return {"loss": nce, "InfoNCE": nce}
    truth, weights = adapter.change_targets(data["x_ref"], data["language"], data["x_target"])
    trans = transition_loss(pred, truth, weights)
    swap = diff = query.new_zeros(())
    if pairs:
        # The two ends of a pair may be on different GPUs. Every rank computes the
        # same global pair mean; gather backward and DDP averaging preserve its scale.
        def global_rows(value):
            return torch.cat(all_gather(value.contiguous())) if world > 1 else value

        pair_rows = torch.tensor(pairs, dtype=torch.long, device=query.device)
        swap, diff = paired_losses(global_rows(query), global_rows(data["target"]),
                                   global_rows(pred), global_rows(truth), pair_rows, args.pair_margin)
    total = nce + args.trans_weight * trans + args.pair_weight * (swap + args.diff_weight * diff)
    return {"loss": total, "InfoNCE": nce, "transition": trans, "pair": swap, "difference": diff}


def plot_losses(history, dest):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for name in ("loss", "InfoNCE", "transition", "pair", "difference"):
        if name in history[0]:
            rows = [r for r in history if name not in ("pair", "difference") or r["pairs"]]
            if rows:
                ax.plot([r["step"] for r in rows], [r[name] for r in rows], label=name,
                        marker="." if len(rows) < 10 else None)
    ax.set(xlabel="Optimizer step", ylabel="Loss")
    ax.legend()
    fig.tight_layout()
    with atomic_file(dest, "wb") as stream:
        fig.savefig(stream, format="png", dpi=150)
    plt.close(fig)


def train(args, rank, world, device):
    if args.global_batch < 2 or args.global_batch % world:
        raise ValueError("--global-batch must be at least two and divisible by the GPU count.")
    if min(args.cache_batch_size, args.epochs, args.save_every, args.lr, args.temperature,
           args.visual_dim, args.slots, args.change_rank, args.ridge) <= 0:
        raise ValueError("Batch sizes, dimensions, learning rate, temperature and ridge must be positive.")
    if (min(args.confidence_margin, args.pair_margin, args.trans_weight, args.pair_weight, args.diff_weight) < 0
            or not 0 <= args.warmup_ratio < 1):
        raise ValueError("Margins and loss weights must be nonnegative, warmup ratio must be in [0,1).")
    bench = load_split(args.data_root, args.dataset, "train", args.limit, rank == 0)
    n = len(bench.queries)
    if not args.cache_only and n < args.global_batch:
        raise ValueError(f"{n} queries for a global batch of {args.global_batch}. Reduce --global-batch.")
    if not args.cache_only and args.mode == "semantic_change" and args.change_rank > min(n - 1, args.visual_dim):
        raise ValueError("Use --change-rank <= min(number of training rows - 1, --visual-dim).")
    sources = ("semantic_train.py", "semantic_encoder.py", "semantic_cache.py", "semantic_change.py",
               "model.py", "data.py", "runtime.py", "gradient_cache.py")
    config = run_config(args, bench, rank, sources)
    config.pop("clean_cache")
    config.pop("cache_only")
    config["world_size"] = world
    path = experiment_dir(args) / "train" / args.mode
    store = prepare_features(args, bench, config, rank, world, device)
    if args.cache_only:
        if rank == 0:
            print(f"Frozen train features ready: {store.directory}", flush=True)
        store.close()
        return
    steps_per_epoch = math.ceil(n / args.global_batch)
    steps = args.epochs * steps_per_epoch
    local_batch = args.global_batch // world
    ids = {key: i for i, key in enumerate(bench.image_paths)}
    target_ids = [ids[q.target] for q in bench.queries]

    with stage_directory(path, config, args.clean, rank):
        supervision = training_supervision(path, args, store, bench, rank)
        pairs = supervision["pairs"]
        # Initial weights must not depend on whether this process built the feature cache.
        torch.manual_seed(42)
        if args.mode == "semantic_change":
            adapter = SemanticAdapter(store.hidden_size, args.visual_dim, args.change_rank, args.slots)
            adapter.set_basis(supervision["basis"])
        else:
            adapter = PlainAdapter(store.hidden_size, args.visual_dim)
        model_args = dict(mode=args.mode, layer=args.layer, visual_dim=args.visual_dim,
                          change_rank=args.change_rank, slots=args.slots)
        adapter.to(device).train()
        network = DistributedDataParallel(adapter, device_ids=[device.index], broadcast_buffers=False) if world > 1 else adapter
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=0.01)
        warmup = int(steps * args.warmup_ratio)

        def lr_factor(i):
            if i < warmup:
                return (i + 1) / warmup
            return (1 + math.cos(math.pi * (i - warmup) / (steps - warmup))) / 2

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
        start = 0
        history = []
        checkpoint = path / "checkpoint.pt"
        if checkpoint.is_file():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            adapter.load_state_dict(saved["adapter"])
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            start = saved["step"]
            history = saved["history"] if rank == 0 else []
            del saved
        if rank == 0:
            print(f"{args.mode} | frozen Qwen | adapter parameters={sum(p.numel() for p in adapter.parameters()):,}"
                  f" | {n} training queries | {len(pairs)} confident same-reference pairs"
                  f" | {world} GPU(s) | resume step={start}/{steps} | {path}", flush=True)
        for epoch in range(start // steps_per_epoch, args.epochs):
            plan = epoch_batches(n, pairs, args.global_batch, epoch)
            initial = max(0, start - epoch * steps_per_epoch)
            progress = tqdm(enumerate(plan), total=steps_per_epoch, desc=f"Epoch {epoch + 1}/{args.epochs}",
                            disable=rank != 0)
            for index, (batch, pair_positions) in progress:
                if index < initial:
                    continue
                step = epoch * steps_per_epoch + index + 1
                local = batch[rank * local_batch:(rank + 1) * local_batch]
                data = store.batch(local, device)
                global_ids = torch.tensor([target_ids[i] for i in batch], device=device)
                optimizer.zero_grad(set_to_none=True)
                losses = loss_on_batch(network, adapter, data, global_ids, pair_positions, args, rank, world)
                values = torch.stack([v.detach() for v in losses.values()])
                if world > 1:
                    dist.all_reduce(values)
                    values /= world
                if not torch.isfinite(values).all():
                    raise FloatingPointError(f"Nonfinite training loss at step {step}: {values.tolist()}")
                losses["loss"].backward()
                norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
                lr = scheduler.get_last_lr()[0]
                optimizer.step()
                scheduler.step()
                if rank == 0:
                    row = dict(zip(losses, values.tolist()))
                    row.update(step=step, epoch=epoch + 1, lr=lr, grad_norm=norm.item(), pairs=len(pair_positions))
                    history.append(row)
                    progress.set_postfix(loss=f"{row['loss']:.4f}", pairs=len(pair_positions))
                    if step % args.save_every == 0 or index + 1 == steps_per_epoch:
                        save_tensor(checkpoint, {"step": step, "adapter": adapter.state_dict(),
                                                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                                "history": history})
                        write_json(path / "history.json", history)
        if rank == 0:
            if start != steps or not (path / "adapter.pt").is_file():
                weights = {"adapter": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
                           "projection": store.projection}
                save_tensor(path / "adapter.pt", dict(dataset=args.dataset, model_args=model_args,
                                                      base_model=config["base_model"], weights=weights, step=steps))
            write_json(path / "history.json", history)
            plot_losses(history, path / "loss.png")
            print(f"Saved {path / 'adapter.pt'} | {path / 'history.json'} | {path / 'loss.png'}", flush=True)
    store.close()


def main():
    parser = arguments(__doc__)
    parser.add_argument("--mode", choices=("semantic_change", "frozen_adapter"), default="semantic_change")
    parser.add_argument("--layer", type=int, default=28)
    parser.add_argument("--visual-dim", type=int, default=256)
    parser.add_argument("--change-rank", type=int, default=64)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--cache-batch-size", type=int, default=4, help="Frozen encoder examples per GPU forward.")
    parser.add_argument("--cache-format", choices=("raw-and-projected", "projected"), default="raw-and-projected",
                        help="Save original selected-layer hidden states alongside projected training features.")
    parser.add_argument("--cache-only", action="store_true", help="Prepare training hidden states and exit before fitting.")
    parser.add_argument("--clean-cache", action="store_true", help="Rebuild the selected training feature cache.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--global-batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--trans-weight", type=float, default=1.0)
    parser.add_argument("--pair-weight", type=float, default=0.2)
    parser.add_argument("--diff-weight", type=float, default=0.2)
    parser.add_argument("--confidence-margin", type=float, default=0.02)
    parser.add_argument("--pair-margin", type=float, default=0.1)
    parser.add_argument("--save-every", type=int, default=50)
    args = parser.parse_args()
    with distributed() as runtime:
        train(args, *runtime)


if __name__ == "__main__":
    main()
