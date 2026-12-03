"""Train SR-LKA on frozen training triples. All variants use the same global batches."""

import math
import time
from copy import copy
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

from data import load_split
from gradient_cache import contrastive_loss
from metrics import scope_signature
from runtime import (arguments, atomic_file, distributed, experiment_dir, run_config,
                     save_tensor, stage_directory, synchronize, write_json)
from sr_lka.cache import prepare_features
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.mining import known_targets_by_reference, mine_negatives, positive_index_signature
from sr_lka.model import SRLKA, VARIANTS, dsc_loss, fit_calibration, variant_for
from sr_lka.paired import annotated_edit_targets, build_partner_table, plan_batch_pairs, swap_loss_sum
from sr_lka.provenance import compatible_batch_manifest, package_sources
from sr_lka.recovery import mine_recovery


def plot_history(history, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    retrieval_key = "retrieval_CE" if history and "retrieval_CE" in history[0] else "InfoNCE"
    keys = ["loss", retrieval_key, "ranking"]
    if history and "swap" in history[0]:
        keys.append("swap")
    for key in keys:
        ax.plot([r["step"] for r in history], [r[key] for r in history], label=key)
    ax.set(xlabel="Optimizer step", ylabel="Loss")
    ax.legend()
    fig.tight_layout()
    with atomic_file(path, "wb") as handle:
        fig.savefig(handle, format="png", dpi=150)
    plt.close(fig)


def load_supervision(args, store, bench, path, rank, world, device, known_targets):
    means, gallery = store.image_tables()
    calibration = None
    if variant_for(args.mode) in ("full", "random_basis"):
        # Share the identical fit across ablations and across different worker counts.
        calibration_dir = store.directory / "calibration" / f"ridge-{args.ridge:g}"
        source = package_sources("model.py") if rank == 0 else {}
        file = calibration_dir / "weights.pt"
        with stage_directory(calibration_dir, {"ridge": args.ridge, "source": source}, False, rank):
            if rank == 0 and not file.exists():
                print(f"Calibrating {len(means)} distinct training images | ridge={args.ridge:g}", flush=True)
                save_tensor(file, fit_calibration(means, gallery, ridge=args.ridge))
        calibration = torch.load(file, weights_only=True, map_location="cpu")
        store.prepare_bases(calibration, args.basis_rank, rank, world, device)
    labels = None
    if args.mode in ("sr_lka", "sr_lka_random") and args.dsc_weight > 0:
        file = path / "negatives.pt"
        if rank == 0 and not file.exists():
            settings = dict(known_targets=known_targets, top_k=args.mine_top_k, keep=args.negatives,
                            gap=args.positive_gap, edit_gap=args.edit_gap, duplicate_cos=args.duplicate_cos,
                            device=device)
            inputs = (bench.queries, store.image_names, gallery, store.query_embeddings())
            if args.mining_policy == "original":
                labels = mine_negatives(*inputs, **settings)
            else:
                labels, summary, details = mine_recovery(
                    *inputs, **settings, match_counts=args.mining_policy == "edit-recovery-matched")
                write_json(path / "mining_summary.json", summary)
                save_tensor(path / "mining_details.pt", details)
                print(f"Edit recovery | {summary['recovery']['pairs']} recovery pairs | "
                      f"{summary['newly_covered_queries']} previously uncovered queries", flush=True)
            save_tensor(file, labels)
        synchronize()
        labels = torch.load(file, map_location="cpu", weights_only=True)
        if rank == 0:
            count = labels.ge(0)
            print(f"Train negatives | {count.any(1).sum().item()}/{len(count)} queries covered"
                  f" | {count.sum().item()} accepted candidate pairs", flush=True)
    return gallery, calibration, labels


def ranking_sum(output, target, negatives, valid, args):
    if args.negative_loss == "split":
        return dsc_loss(output, target, negatives, valid, margin=args.margin, reduction="sum")
    # Same negatives and scale as DSC, with one margin in the full space.
    delta = target[:, None] - negatives
    gap = (output["query"][:, None] * delta).sum(-1)
    penalty = F.relu(args.margin * delta.norm(dim=-1) - gap)
    return penalty.masked_fill(~valid, 0).sum()


def epoch_order(n, batch, epoch):
    order = torch.randperm(n, generator=torch.Generator().manual_seed(42 + epoch)).tolist()
    order.extend(order[:(-n) % batch])
    return order


def load_partners(args, bench, target_ids, gallery, path, rank, edit_targets):
    file = path / "partners.pt"
    if rank == 0 and not file.exists():
        partners = build_partner_table(bench.queries, target_ids, gallery, known_targets=edit_targets,
                                       duplicate_cos=args.duplicate_cos)
        eligible = partners.ge(0).nonzero().flatten().tolist()
        summary = dict(training_queries=len(partners), eligible_queries=len(eligible),
                       eligible_references=len({bench.queries[i].reference for i in eligible}),
                       eligible_fraction=len(eligible) / len(partners))
        write_json(path / "pair_summary.json", summary)
        save_tensor(file, partners)
    synchronize()
    partners = torch.load(file, weights_only=True, map_location="cpu")
    covered = int(partners.ge(0).sum())
    if rank == 0:
        print(f"Same-reference edits | {covered}/{len(partners)} eligible training queries", flush=True)
    return partners


def optimize(args, bench, store, path, config, rank, world, device, known_targets, edit_targets):
    before = time.perf_counter()
    gallery, calibration, labels = load_supervision(args, store, bench, path, rank, world, device, known_targets)
    lookup = {name: i for i, name in enumerate(store.image_names)}
    target_ids = torch.tensor([lookup[q.target] for q in bench.queries], dtype=torch.long)
    partners = load_partners(args, bench, target_ids, gallery, path, rank, edit_targets) if args.pair_weight else None
    # Keep the native frozen embeddings in one compact table; only selected rows enter each batch.
    gallery = F.normalize(gallery.to(device), dim=-1)
    retrieval = None
    if args.retrieval_loss != "batch":
        retrieval = GalleryObjective(bench, bench.queries, store.image_names, gallery, known_targets=known_targets)
        if rank == 0:
            print(f"Retrieval CE | {args.retrieval_loss} | eligible train gallery {retrieval.gallery_counts}", flush=True)
    torch.manual_seed(42)
    model = SRLKA(store.hidden_size, args.dim, args.basis_rank, variant_for(args.mode)).to(device)
    model_args = dict(mode=args.mode, layer=args.layer, dim=args.dim, basis_rank=args.basis_rank)
    network = DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False) if world > 1 else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    n = len(bench.queries)
    per_epoch = math.ceil(n / args.global_batch)
    steps = per_epoch * args.epochs
    warmup = int(steps * args.warmup_ratio)
    local_size = args.global_batch // world

    def lr_factor(i):
        if i < warmup:
            return (i + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (i - warmup) / (steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    checkpoint = path / "checkpoint.pt"
    start, history = 0, []
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["adapter"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start = saved["step"]
        history = saved["history"] if rank == 0 else []
        del saved
    if rank == 0:
        print(f"{args.mode} | {sum(p.numel() for p in model.parameters()):,} trainable parameters"
              f" | {world} GPU(s) | resume {start}/{steps} | {path}", flush=True)
    torch.cuda.synchronize(device)
    ready = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start // per_epoch, args.epochs):
        order = epoch_order(n, args.global_batch, epoch)
        initial = max(0, start - epoch * per_epoch)
        progress = tqdm(range(initial, per_epoch), total=per_epoch, initial=initial,
                        desc=f"Epoch {epoch + 1}/{args.epochs}", disable=rank != 0)
        for i in progress:
            step = epoch * per_epoch + i + 1
            batch = order[i * args.global_batch:(i + 1) * args.global_batch]
            offset = rank * local_size
            local = batch[offset:offset + local_size]
            anchor_rows, partner_ids = [], []
            pair_count = 0
            if partners is not None:
                positions, others = plan_batch_pairs(batch, partners, fraction=args.pair_fraction)
                pair_count = len(positions)
                for pos, other in zip(positions, others):
                    if offset <= pos < offset + local_size:
                        anchor_rows.append(pos - offset)
                        partner_ids.append(other)
            data = store.batch(local + partner_ids, device)
            output = network(data["visual"], data["visual_mask"], data["text"], data["text_mask"],
                             data["q0"], data.get("basis"))
            if partner_ids:
                partner_query = output["query"][local_size:]
                # Only original primary rows enter InfoNCE and the mined-candidate loss.
                output = {key: value[:local_size] if value is not None else None for key, value in output.items()}
            ids = target_ids[batch].to(device)
            target = gallery[ids.chunk(world)[rank]]
            if retrieval is None:
                nce = contrastive_loss(output["query"], target, ids, rank, world, args.temperature)
            else:
                pool = "gallery" if args.retrieval_loss == "gallery" else "batch"
                nce = retrieval.loss_sum(output["query"], local, batch, pool, args.temperature) / local_size
            auxiliary = nce.new_zeros(())
            valid_count = 0
            if labels is not None:
                neg_ids = labels[local].to(device)
                valid = neg_ids.ge(0)
                # Each rank has the same global plan. Count all accepted comparisons, even
                # when one GPU has none; DDP then averages the scaled local sums exactly.
                valid_count = int(labels[batch].ge(0).sum())
                if valid_count:
                    auxiliary = ranking_sum(output, target, gallery[neg_ids.clamp_min(0)], valid, args)
                    auxiliary = auxiliary * (world / valid_count)
            loss = nce + args.dsc_weight * auxiliary
            if partners is not None:
                swap = nce.new_zeros(())
                if partner_ids:
                    other_targets = gallery[target_ids[partner_ids].to(device)]
                    swap = swap_loss_sum(output["query"][anchor_rows], partner_query, target[anchor_rows],
                                         other_targets, margin=args.margin, temperature=args.temperature)
                    swap = swap * (world / pair_count)
                loss = loss + args.pair_weight * swap
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            values = [loss.detach(), nce.detach(), auxiliary.detach()]
            if partners is not None:
                values.append(swap.detach())
            metrics = torch.stack(values)
            if world > 1:
                dist.all_reduce(metrics)
                metrics /= world
            if not metrics.isfinite().all():
                raise FloatingPointError(f"Nonfinite loss at step {step}: {metrics.tolist()}")
            lr = scheduler.get_last_lr()[0]
            optimizer.step()
            scheduler.step()
            if rank == 0:
                total, ce, ranking, *extra = metrics.tolist()
                history.append(dict(step=step, epoch=epoch + 1, loss=total, ranking=ranking,
                                    negative_pairs=valid_count, grad_norm=norm.item(), lr=lr))
                history[-1]["InfoNCE" if retrieval is None else "retrieval_CE"] = ce
                if partners is not None:
                    history[-1].update(swap=extra[0], same_reference_pairs=pair_count)
                progress.set_postfix(loss=f"{total:.3f}", pairs=valid_count,
                                     **({"edit_pairs": pair_count} if partners is not None else {}))
                if step % args.save_every == 0 or i + 1 == per_epoch:
                    save_tensor(checkpoint, dict(step=step, adapter=model.state_dict(), optimizer=optimizer.state_dict(),
                                                 scheduler=scheduler.state_dict(), history=history))
                    write_json(path / "history.json", history)
    if rank == 0:
        if start != steps or not (path / "adapter.pt").is_file():
            weights = {"adapter": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                       "calibration": calibration}
            save_tensor(path / "adapter.pt", dict(weights=weights, model_args=model_args, step=steps,
                                                  dataset=args.dataset, base_model=config["base_model"]))
        if start < steps:
            torch.cuda.synchronize(device)
            write_json(path / "timing.json", dict(preparation_seconds=ready - before, start_step=start,
                                                  optimizer_steps=steps - start, training_seconds=time.perf_counter() - ready,
                                                  peak_train_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20))
        write_json(path / "history.json", history)
        plot_history(history, path / "loss.png")
        print(f"Saved {path / 'adapter.pt'} | {path / 'history.json'} | {path / 'loss.png'}", flush=True)


def train(args, rank, world, device):
    if not math.isfinite(args.pair_weight) or args.pair_weight < 0 or not 0 <= args.pair_fraction <= 1:
        raise ValueError("Pair weight must be finite and nonnegative and pair fraction must be in [0, 1].")
    if args.pair_weight and not args.pair_fraction:
        raise ValueError("Positive pair weight requires a positive fraction for partner rows.")
    if args.mining_policy != "original" and (args.mode not in ("sr_lka", "sr_lka_random") or args.dsc_weight <= 0):
        raise ValueError("Edit-recovery mining needs a model with an active ranking loss.")
    bench = load_split(args.data_root, args.dataset, "train", args.limit, rank == 0)
    if not args.cache_only and (not 2 <= args.global_batch <= len(bench.queries) or args.global_batch % world):
        raise ValueError("The global batch must be between 2 and the training count and divisible by GPU count.")
    if min(args.layer, args.dim, args.basis_rank, args.ridge, args.cache_batch_size, args.epochs,
           args.lr, args.temperature, args.save_every, args.negatives) <= 0:
        raise ValueError("Model dimensions, batch size, epochs, temperatures and learning rates must be positive.")
    if not (0 <= args.warmup_ratio < 1 and args.mine_top_k >= args.negatives
            and 0 <= args.duplicate_cos <= 1 and min(args.margin, args.positive_gap, args.edit_gap, args.dsc_weight) >= 0):
        raise ValueError("Invalid warmup, mining settings or loss weights.")
    config = run_config(args, bench, rank, ("model.py", "data.py", "runtime.py", "gradient_cache.py"))
    if rank == 0:
        config["source"].update(package_sources("train.py", "cache.py", "model.py", "encoder.py", "mining.py"))
        if args.mining_policy != "original":
            config["source"].update(package_sources("recovery.py"))
        if args.pair_weight:
            config["source"].update(package_sources("paired.py"))
        if args.retrieval_loss != "batch":
            config["source"].update(package_sources("gallery_objective.py"))
    if args.retrieval_loss == "batch":
        config.pop("retrieval_loss")
    if not args.pair_weight:
        config.pop("pair_weight")
        config.pop("pair_fraction")
    if args.mining_policy == "original":
        config.pop("mining_policy")
    # An imported archive and its already-verified local copy describe the same training data.
    for key in ("cache_only", "clean_cache", "raw_cache", "cache_run"):
        config.pop(key)
    config["world_size"] = world
    cache_args = args
    if args.cache_run and args.cache_run != args.run:
        if args.clean_cache:
            raise ValueError("Cannot clean another run's shared cache.")
        cache_args = copy(args)
        cache_args.run = args.cache_run
        scope = f"first-{args.limit}" if args.limit else "all"
        cache_path = experiment_dir(cache_args) / "cache/sr_lka" / f"layer-{args.layer}" / scope
        if not (cache_path / "config.json").is_file():
            raise FileNotFoundError(f"No existing training cache in {cache_path}")
    store = prepare_features(cache_args, bench, config, rank, world, device)
    try:
        if args.cache_only:
            if rank == 0:
                print(f"Frozen train features ready: {store.directory}", flush=True)
            return
        known_targets, edit_targets = None, None
        needs_mining = args.mode in ("sr_lka", "sr_lka_random") and args.dsc_weight > 0
        masked_retrieval = args.retrieval_loss != "batch"
        if masked_retrieval or (rank == 0 and (needs_mining or args.pair_weight)):
            complete = bench if len(bench.queries) == bench.total_queries else load_split(args.data_root, args.dataset, "train")
            if needs_mining or masked_retrieval:
                known_targets = known_targets_by_reference(complete.queries, bench.queries, store.image_names)
                if rank == 0:
                    config["train_positive_index_sha256"] = positive_index_signature(known_targets)
            if rank == 0 and masked_retrieval:
                config["complete_train_scope_sha256"] = scope_signature(complete)
            if rank == 0 and args.pair_weight:
                edit_targets = annotated_edit_targets(complete.queries, bench.queries)
                # Even a target outside the limited gallery can be annotated for both edits.
                config["train_edit_targets_sha256"] = positive_index_signature(edit_targets)
        path = experiment_dir(args) / "train" / args.mode
        if rank == 0 and not args.clean and not masked_retrieval:
            config = compatible_batch_manifest(config, path / "config.json")
        with stage_directory(path, config, args.clean, rank):
            optimize(args, bench, store, path, config, rank, world, device, known_targets, edit_targets)
    finally:
        store.close()


def main():
    parser = arguments(__doc__)
    parser.add_argument("--mode", choices=tuple(VARIANTS), default="sr_lka")
    parser.add_argument("--layer", type=int, default=28)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--basis-rank", type=int, default=32)
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--raw-cache", type=Path, help="Import matching archived training HS from a previous run.")
    parser.add_argument("--cache-run", help="Reuse an existing, identity-checked SR-LKA train cache in this dataset.")
    parser.add_argument("--cache-batch-size", type=int, default=4)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--clean-cache", action="store_true")
    parser.add_argument("--global-batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--retrieval-loss", choices=("batch", "masked-batch", "gallery"), default="batch",
                        help="Original batch InfoNCE, or train-label-masked CE over batch targets or the cached gallery.")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--mine-top-k", type=int, default=64)
    parser.add_argument("--mining-policy", choices=("original", "edit-recovery", "edit-recovery-matched"),
                        default="original", help="Matched recovery preserves the original pair count per query.")
    parser.add_argument("--negatives", type=int, default=4)
    parser.add_argument("--positive-gap", type=float, default=0.02)
    parser.add_argument("--edit-gap", type=float, default=0.02)
    parser.add_argument("--duplicate-cos", type=float, default=0.95)
    parser.add_argument("--margin", type=float, default=0.1)
    parser.add_argument("--negative-loss", choices=("split", "global"), default="split")
    parser.add_argument("--dsc-weight", type=float, default=0.2)
    parser.add_argument("--pair-weight", type=float, default=0.0, help="Weight of same-reference edit assignment loss.")
    parser.add_argument("--pair-fraction", type=float, default=0.25, help="Maximum partner fraction per global batch.")
    args = parser.parse_args()
    with distributed() as runtime:
        train(args, *runtime)


if __name__ == "__main__":
    main()
