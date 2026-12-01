"""Fine-tune one shared query/gallery encoder on one benchmark's training split."""

import math

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

from data import load_split
from model import CIRModel
from runtime import (arguments, atomic_file, distributed, experiment_dir, run_config,
                     save_tensor, stage_directory, write_json)


def contrastive_loss(query, target, ids, rank, world, temperature):
    """Local query rows against the global target batch, with gradients across GPUs.

    Follows OpenCLIP's local-loss, gather-with-grad pattern:
    https://github.com/mlfoundations/open_clip/blob/main/src/open_clip/loss.py
    Repeated target IDs
    share one image's probability mass, including when they occur on other GPUs.
    """
    gallery = torch.cat(all_gather(target.contiguous())) if world > 1 else target
    unique, inverse, counts = torch.unique(ids, return_inverse=True, return_counts=True)
    if len(unique) < 2:
        raise ValueError("InfoNCE needs at least two distinct target images per global batch.")
    scores = (query.float() @ gallery.float().T) / temperature - counts[inverse].float().log()
    local_ids = ids.chunk(world)[rank]
    positives = local_ids[:, None].eq(ids[None, :])
    return (scores.logsumexp(1) - scores.masked_fill(~positives, -torch.inf).logsumexp(1)).mean()


def plot_history(history, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    # Plot short-window means so large training runs remain legible.
    width = max(1, len(history) // 160)
    for key in ("loss", "InfoNCE", "visual"):
        points = [history[i:i + width] for i in range(0, len(history), width)]
        ax.plot([p[-1]["step"] for p in points],
                [sum(row[key] for row in p) / len(p) for p in points], label=key)
    ax.set(xlabel="Optimizer step", ylabel="Loss")
    ax.legend()
    fig.tight_layout()
    with atomic_file(path, "wb") as stream:
        fig.savefig(stream, format="png", dpi=150)
    plt.close(fig)


def train(args, rank, world, device):
    path = experiment_dir(args) / "train" / args.mode
    batch = args.global_batch
    if batch < 2 or batch % world:
        raise ValueError("--global-batch must be >= 2 and divisible by the number of GPUs.")
    if (min(args.epochs, args.save_every, args.lora_lr, args.editor_lr, args.temperature) <= 0
            or args.align_weight < 0 or not 0 <= args.warmup_ratio < 1):
        raise ValueError("Invalid epochs, save interval, learning rate, temperature or loss weights.")
    bench = load_split(args.data_root, args.dataset, "train", args.limit, rank == 0)
    n = len(bench.queries)
    if n < batch:
        raise ValueError(f"Got {n} training queries. Set --global-batch <= {n} or increase --limit.")
    per_epoch = math.ceil(n / batch)
    total = per_epoch * args.epochs
    model_args = {key: getattr(args, key) for key in
                  ("mode", "layer", "visual_dim", "rank", "lora_rank", "lora_alpha")}
    config = run_config(args, bench, rank, ("train.py", "model.py", "method.py", "data.py", "runtime.py"))
    config["world_size"] = world
    with stage_directory(path, config, args.clean, rank):
        model = CIRModel(args.model_path, **model_args).to(device)
        model.train()
        network = (DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False)
                   if world > 1 else model)
        group_lr = [(model.backbone, args.lora_lr)]
        if model.editor is not None:
            group_lr.append((model.editor, args.editor_lr))
        groups = [{"params": [p for p in module.parameters() if p.requires_grad], "lr": lr}
                  for module, lr in group_lr]
        optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
        warmup = int(total * args.warmup_ratio)

        def lr_factor(step):
            if step < warmup:
                return (step + 1) / warmup
            progress = (step - warmup) / max(1, total - warmup)
            return 0.5 * (1 + math.cos(math.pi * progress))

        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
        history = []
        start_step = 0
        resume = path / "checkpoint.pt"
        if resume.exists():
            ckpt = torch.load(resume, weights_only=True, map_location="cpu")
            model.load_adapter_state(ckpt["weights"])
            optimizer.load_state_dict(ckpt["optimizer"])
            schedule.load_state_dict(ckpt["scheduler"])
            start_step = ckpt["step"]
            history = ckpt["history"] if rank == 0 else []
            torch.set_rng_state(ckpt["rng"][rank][0])
            torch.cuda.set_rng_state(ckpt["rng"][rank][1], device)
            del ckpt
        if rank == 0:
            print(model.describe(), flush=True)
            print(f"train | {args.dataset} | {n} queries | {args.epochs} epochs | "
                  f"global batch={batch}, per GPU={batch // world} | resume step={start_step}/{total} | "
                  f"each epoch cycles {per_epoch * batch - n} shuffled samples to fill the final batch",
                  flush=True)
        target_index = {image_id: i for i, image_id in enumerate(bench.image_paths)}
        for epoch in range(start_step // per_epoch, args.epochs):
            order = torch.randperm(n, generator=torch.Generator().manual_seed(42 + epoch)).tolist()
            order += order[:per_epoch * batch - n]
            initial = max(0, start_step - epoch * per_epoch)
            progress = tqdm(range(initial, per_epoch), total=per_epoch, initial=initial,
                            desc=f"Epoch {epoch + 1}/{args.epochs}", disable=rank != 0)
            for k in progress:
                step = epoch * per_epoch + k + 1
                rows = [bench.queries[i] for i in order[k * batch:(k + 1) * batch]]
                local_size = batch // world
                local = rows[rank * local_size:(rank + 1) * local_size]
                ids = torch.tensor([target_index[q.target] for q in rows], device=device)
                optimizer.zero_grad(set_to_none=True)
                query, target, visual = network(
                    [bench.image_paths[q.reference] for q in local],
                    [q.caption for q in local],
                    [bench.image_paths[q.target] for q in local],
                )
                retrieval = contrastive_loss(query, target, ids, rank, world, args.temperature)
                loss = retrieval + args.align_weight * visual
                values = torch.stack((loss, retrieval, visual)).detach()
                if world > 1:
                    dist.all_reduce(values)
                    values /= world
                if not torch.isfinite(values).all():
                    raise FloatingPointError(f"Non-finite loss at step {step}: {values.tolist()}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                schedule.step()
                if rank == 0:
                    overall, nce, alignment = values.tolist()
                    history.append(dict(step=step, epoch=epoch + 1, loss=overall, InfoNCE=nce, visual=alignment))
                    progress.set_postfix(loss=f"{overall:.3f}", nce=f"{nce:.3f}", visual=f"{alignment:.3f}")
                if step % args.save_every == 0 or k + 1 == per_epoch:
                    local_rng = (torch.get_rng_state(), torch.cuda.get_rng_state(device))
                    states = [None] * world
                    if world > 1:
                        dist.all_gather_object(states, local_rng)
                    else:
                        states[0] = local_rng
                    if rank == 0:
                        save_tensor(resume, dict(step=step, weights=model.adapter_state(), rng=states,
                                                 optimizer=optimizer.state_dict(), scheduler=schedule.state_dict(),
                                                 history=history))
        if rank == 0:
            # A completed run can regenerate missing side products from the final checkpoint.
            if start_step != total or not (path / "adapter.pt").is_file():
                save_tensor(path / "adapter.pt", dict(model_args=model_args, dataset=args.dataset,
                                                      base_model=config["base_model"],
                                                      weights=model.adapter_state(), step=total))
            write_json(path / "history.json", history)
            plot_history(history, path / "loss.png")
            print(f"Saved {path / 'adapter.pt'} | {path / 'loss.png'}", flush=True)


def main():
    parser = arguments(__doc__)
    parser.add_argument("--mode", choices=["full", "lora"], default="full")
    parser.add_argument("--layer", type=int, default=14, help="1-based decoder block after which to intervene.")
    parser.add_argument("--visual-dim", type=int, default=256)
    parser.add_argument("--rank", type=int, default=16, help="Rank of the visual transformation.")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--global-batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lora-lr", type=float, default=2e-5)
    parser.add_argument("--editor-lr", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--align-weight", type=float, default=0.1)
    parser.add_argument("--save-every", type=int, default=50)
    args = parser.parse_args()
    with distributed() as runtime:
        train(args, *runtime)


if __name__ == "__main__":
    main()
