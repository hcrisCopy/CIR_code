"""Train the semantic change adapter or a LoRA baseline on one benchmark."""

import argparse
import math

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

from data import load_split
from gradient_cache import cached_backward, contrastive_loss
from model import CIRModel
from plain_lora import PlainLoRA, adapter_stage, add_lora_targets
from checkpoint_compat import compatible_training_config
from runtime import (arguments, atomic_file, distributed, experiment_dir, run_config,
                     save_tensor, stage_directory, write_json)


def plot_history(history, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    def save(figure, destination):
        figure.tight_layout()
        with atomic_file(destination, "wb") as stream:
            figure.savefig(stream, format="png", dpi=150)
        plt.close(figure)

    fig, ax = plt.subplots(figsize=(7, 4))
    # Plot short-window means so large training runs remain legible.
    width = max(1, len(history) // 160)
    points = [history[i:i + width] for i in range(0, len(history), width)]
    curves = ("loss", "InfoNCE", "visual") if "visual" in history[0] else ("InfoNCE",)
    for key in curves:
        ax.plot([p[-1]["step"] for p in points],
                [sum(row[key] for row in p) / len(p) for p in points], label=key,
                marker="o" if len(points) == 1 else None)
    ax.set(xlabel="Optimizer step", ylabel="Loss")
    ax.legend()
    save(fig, path)

    sampled = [row for row in history if "inherited_visual" in row]
    if sampled:
        steps = [row["step"] for row in sampled]
        fig, (alignment, gain, magnitude) = plt.subplots(3, 1, figsize=(7, 6.8), sharex=True)
        for key, label, color, style in (("inherited_visual", "Inherited reference", "#777777", "--"),
                                         ("visual", "Edited prediction", "#176a9d", "-")):
            alignment.plot(steps, [r[key] for r in sampled], label=label, color=color,
                           linestyle=style, marker="o", markersize=3)
        alignment.set(title="Visual states matched to the same target", ylabel="Matching loss (lower is better)")
        alignment.legend()
        gain.axhline(0, color="#888888", linewidth=0.8)
        gain.plot(steps, [r["visual_gain"] for r in sampled], color="#237749", marker="o", markersize=3)
        gain.set(ylabel="Inherited − edited loss")
        magnitude.plot(steps, [100 * r["relative_visual_edit"] for r in sampled],
                       color="#a34621", marker="o", markersize=3)
        magnitude.set(xlabel="Training step (before update)", ylabel="Edit / reference norm (%)")
        magnitude.set_ylim(bottom=0)
        save(fig, path.with_name("mechanism.png"))


def train(args, rank, world, device):
    path = experiment_dir(args) / "train" / adapter_stage(args)
    batch = args.global_batch
    if batch < 2 or batch % world:
        raise ValueError("--global-batch must be >= 2 and divisible by the number of GPUs.")
    local_size = batch // world
    if args.encoder_microbatch < 0:
        raise ValueError("--encoder-microbatch must be nonnegative (0 uses the full per-GPU batch).")
    use_cache = 0 < args.encoder_microbatch < local_size
    if (min(args.epochs, args.save_every, args.lora_lr, args.editor_lr, args.temperature) <= 0
            or args.align_weight < 0 or not 0 <= args.warmup_ratio < 1):
        raise ValueError("Invalid epochs, save interval, learning rate, temperature or loss weights.")
    bench = load_split(args.data_root, args.dataset, "train", args.limit, rank == 0)
    n = len(bench.queries)
    if n < batch:
        raise ValueError(f"Got {n} training queries. Set --global-batch <= {n} or increase --limit.")
    per_epoch = math.ceil(n / batch)
    total = per_epoch * args.epochs
    plain = args.mode == "plain_lora"
    curves_for_progress = ("InfoNCE",) if plain else ("loss", "InfoNCE", "visual")
    model_args = dict(mode=args.mode, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha)
    sources = ["train.py", "model.py", "method.py", "data.py", "runtime.py", "gradient_cache.py"]
    if plain:
        model_args["lora_targets"] = args.lora_targets
        sources.append("plain_lora.py")
    else:
        model_args.update(layer=args.layer, visual_dim=args.visual_dim, rank=args.rank)
    config = run_config(args, bench, rank, sources)
    if plain:
        for key in ("layer", "visual_dim", "rank", "editor_lr", "align_weight"):
            del config[key]
    config["world_size"] = world
    if rank == 0 and not args.clean and (path / "config.json").is_file():
        config = compatible_training_config(config, path / "config.json")
    with stage_directory(path, config, args.clean, rank):
        model_class = PlainLoRA if plain else CIRModel
        model = model_class(args.model_path, **model_args).to(device)
        model.train()
        if args.checkpoint_decoder:
            blocks = model.enable_decoder_checkpointing()
            if rank == 0:
                hook_block = str(model.layer + 1) if model.editor is not None else "none"
                print(f"Non-reentrant decoder activation checkpointing | blocks={blocks} | "
                      f"excluded intervention block={hook_block}", flush=True)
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
            if plain:
                print(f"Objective: query-to-target InfoNCE | temperature={args.temperature} | "
                      f"LoRA r={args.lora_rank}, alpha={args.lora_alpha}, lr={args.lora_lr:g}", flush=True)
            print(f"train | {args.dataset} | {n} queries | {args.epochs} epochs | "
                  f"global batch={batch}, per GPU={batch // world} | resume step={start_step}/{total} | "
                  f"each epoch cycles {per_epoch * batch - n} shuffled samples to fill the final batch",
                  flush=True)
            print(f"rank 0 GPU={torch.cuda.get_device_name(device)} | world size={world} | output={path}", flush=True)
            if use_cache:
                print(f"Gradient cache | encoder microbatch={args.encoder_microbatch} pairs/GPU | "
                      f"{math.ceil(local_size / args.encoder_microbatch)} chunks/GPU | "
                      f"{batch} global candidates per InfoNCE | one optimizer update per global batch", flush=True)
            else:
                print(f"Direct encoder backward | {local_size} pairs/GPU | {batch} global candidates per InfoNCE",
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
                local = rows[rank * local_size:(rank + 1) * local_size]
                ids = torch.tensor([target_index[q.target] for q in rows], device=device)
                optimizer.zero_grad(set_to_none=True)
                checkpoint_step = step % args.save_every == 0 or k + 1 == per_epoch
                diagnose = model.editor is not None and (step == 1 or checkpoint_step)
                references = [bench.image_paths[q.reference] for q in local]
                edits = [q.caption for q in local]
                targets = [bench.image_paths[q.target] for q in local]
                if use_cache:
                    metrics = cached_backward(network, references, edits, targets, ids, rank, world,
                                              args.temperature, args.align_weight, args.encoder_microbatch, diagnose)
                else:
                    outputs = network(references, edits, targets, diagnostics=diagnose)
                    query, target, visual = outputs[:3]
                    retrieval = contrastive_loss(query, target, ids, rank, world, args.temperature)
                    loss = retrieval + args.align_weight * visual
                    metrics = {"loss": loss, "InfoNCE": retrieval, "visual": visual}
                    if diagnose:
                        metrics.update(outputs[3])
                if plain:
                    del metrics["visual"]
                values = torch.stack([value.detach() for value in metrics.values()])
                if world > 1:
                    dist.all_reduce(values)
                    values /= world
                if not torch.isfinite(values).all():
                    raise FloatingPointError(f"Non-finite training metric at step {step}: "
                                             f"{dict(zip(metrics, values.tolist()))}")
                if not use_cache:
                    loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                learning_rates = schedule.get_last_lr()
                optimizer.step()
                schedule.step()
                if rank == 0:
                    row = dict(zip(metrics, values.tolist()))
                    row.update(step=step, epoch=epoch + 1, grad_norm=grad_norm.item(), lora_lr=learning_rates[0])
                    if model.editor is not None:
                        row["editor_lr"] = learning_rates[1]
                    if diagnose:
                        row["visual_gain"] = row["inherited_visual"] - row["visual"]
                        tqdm.write(f"step={step} | same-target matching loss: inherited={row['inherited_visual']:.5f}, "
                                   f"predicted={row['visual']:.5f}, gain={row['visual_gain']:+.5f} | "
                                   f"edit/reference norm={row['relative_visual_edit']:.3%}")
                    history.append(row)
                    shown = {name: f"{row[name]:.3f}" for name in curves_for_progress}
                    progress.set_postfix(**shown, grad=f"{row['grad_norm']:.3f}")
                if checkpoint_step:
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
                        write_json(path / "history.json", history)
                        if k + 1 == per_epoch and step < total:
                            plot_history(history, path / "loss.png")
                        tqdm.write(f"Saved step {step}/{total} | {resume} | {path / 'history.json'}")
        if rank == 0:
            # A completed run can regenerate missing side products from the final checkpoint.
            if start_step != total or not (path / "adapter.pt").is_file():
                save_tensor(path / "adapter.pt", dict(model_args=model_args, dataset=args.dataset,
                                                      base_model=config["base_model"],
                                                      weights=model.adapter_state(), step=total))
            write_json(path / "history.json", history)
            plot_history(history, path / "loss.png")
            figures = [path / "loss.png"]
            if any("inherited_visual" in row for row in history):
                figures.append(path / "mechanism.png")
            print("Saved " + " | ".join(str(p) for p in (path / "adapter.pt", *figures)), flush=True)


def main():
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--mode", default="semantic_change",
                          choices=("semantic_change", "frozen_adapter", "plain_lora", "lora", "full"))
    mode = selector.parse_known_args()[0].mode
    if mode in {"semantic_change", "frozen_adapter"}:
        from semantic_train import main as train_external_adapter
        return train_external_adapter()
    if mode == "full":
        selector.error("The legacy three-module training mode 'full' is retired. "
                       "Use --mode semantic_change to train the new main method.")
    parser = arguments(__doc__)
    parser.add_argument("--mode", choices=["lora", "plain_lora"], required=True)
    add_lora_targets(parser)
    parser.add_argument("--layer", type=int, default=14, help="1-based decoder block after which to intervene.")
    parser.add_argument("--visual-dim", type=int, default=256)
    parser.add_argument("--rank", type=int, default=16, help="Rank of the visual transformation.")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--global-batch", type=int, default=32)
    parser.add_argument("--encoder-microbatch", type=int, default=0,
                        help="Encoder pairs per GPU forward for gradient caching (0 = direct full local batch).")
    parser.add_argument("--checkpoint-decoder", action="store_true",
                        help="Recompute language decoder activations during backward to reduce training memory.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lora-lr", type=float, default=2e-5)
    parser.add_argument("--editor-lr", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--align-weight", type=float, help="Visual loss weight (full default: 0.1).")
    parser.add_argument("--save-every", type=int, default=50)
    args = parser.parse_args()
    if args.align_weight is None:
        args.align_weight = 0.0 if args.mode == "plain_lora" else 0.1
    if args.mode == "plain_lora" and args.align_weight != 0:
        parser.error("plain_lora uses only InfoNCE and requires --align-weight 0.")
    with distributed() as runtime:
        train(args, *runtime)


if __name__ == "__main__":
    main()
