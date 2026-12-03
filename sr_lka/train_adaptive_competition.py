"""Use frozen training-query score changes to weight conditional visual-panel cross-entropy.

Global CE and the visual top-k panel are identical in both arms. For each eligible competitor c,
d = score(r,c)-score(r,t) and h = score(q,c)-score(q,t). When 0<h<d, the instruction narrowed
the competitor's lead without reversing it. Its score is 4*(h/d)*(1-h/d), zero otherwise.
The same annotated target, competitor, and frozen Base score scale enter both comparisons.
"""

import argparse
from collections import defaultdict
import hashlib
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
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.provenance import package_sources
from sr_lka.train_competition import make_panels
from sr_lka.train_math_head import RetrievalHead, plot_loss, training_examples, validate


def _hash(tensor):
    return hashlib.sha256(tensor.cpu().contiguous().numpy().tobytes()).hexdigest()


def _stats(values):
    v = values.double()
    quantiles = torch.quantile(v, v.new_tensor([0., .1, .5, .9, 1.])).tolist()
    return dict(mean=float(v.mean()), std=float(v.std(unbiased=False)),
                quantiles=dict(zip(("min", "p10", "median", "p90", "max"), quantiles)))


def _midranks(scores):
    # Twice the empirical mid-distribution. Identical evidence receives identical weight.
    _, inverse, count = scores.unique(sorted=True, return_inverse=True, return_counts=True)
    return ((2 * count.cumsum(0) - count).double() / len(scores))[inverse].float()


@torch.no_grad()
def weight_queries(q, objective, panel, mode, scale):
    gallery = objective.gallery
    scores = torch.empty(len(q), dtype=torch.float32)
    counts = panel.ge(0).sum(1)
    state_counts = dict(reference_trails=0, partial_recovery=0, reversed_or_tied=0)
    for a, b in shards(len(q), 128):
        ids = panel[a:b].to(q.device)
        valid = ids.ge(0)
        target = gallery[objective.target[a:b]]
        diff = gallery[ids.clamp_min(0)] - target[:, None]
        d = (gallery[objective.ref[a:b], None, :] * diff).sum(-1)
        h = (F.normalize(q[a:b], dim=1)[:, None] * diff).sum(-1)
        if not (torch.isfinite(d) & torch.isfinite(h)).all():
            raise ValueError("Non-finite frozen query or reference pair score")
        partial = valid & (h > 0) & (d > h)
        fraction = torch.where(partial, h, 0.) / torch.where(partial, d, 1.)
        evidence = 1 - (2 * fraction - 1).square()
        scores[a:b] = (evidence.sum(1) / valid.sum(1).clamp_min(1)).cpu()
        state_counts["reference_trails"] += int((valid & (d > 0)).sum())
        state_counts["partial_recovery"] += int(partial.sum())
        state_counts["reversed_or_tied"] += int((valid & (d > 0) & (h <= 0)).sum())
    if not scores.isfinite().all() or (scores < 0).any() or (scores > 1).any() or not counts.any():
        raise ValueError("Invalid partial-recovery evidence or empty training panels")

    # Both category and eligible panel size are preserved, including every empty panel.
    strata = defaultdict(list)
    for i, pair in enumerate(zip(objective.category.cpu().tolist(), counts.tolist())):
        strata[pair].append(i)
    real = torch.empty_like(scores)
    donor = torch.arange(len(scores))
    rng = torch.Generator().manual_seed(42)
    for key in sorted(strata):
        ix = torch.tensor(strata[key], dtype=torch.long)
        real[ix] = _midranks(scores[ix])
        if mode == "permute" and len(ix) > 1:
            cycle = ix[torch.randperm(len(ix), generator=rng)]
            donor[cycle] = cycle.roll(1)
    applied = real[donor]
    if (not torch.equal(real.sort().values, applied.sort().values)
            or not torch.equal(counts, counts[donor])
            or not torch.equal(objective.category.cpu(), objective.category.cpu()[donor])
            or abs(real.double().mean().item() - 1) > 1e-6):
        raise ValueError("Permutation changed the category, local CE scale or candidate budget")
    category_stats = {}
    for ci, name in enumerate(objective.gallery_counts):
        rows = objective.category.cpu() == ci
        if rows.any():
            category_stats[name] = dict(rows=int(rows.sum()), evidence=_stats(scores[rows]),
                                        effective_coefficient=_stats(scale * applied[rows]))
    details = dict(formula="mean(panel: 4*(h/d)*(1-h/d) when 0<h<d, else 0)",
                   calibration="twice empirical mid-distribution within (category,eligible panel count)",
                   pair_counts=state_counts, nonzero_evidence_rows=int(scores.gt(0).sum()),
                   scoring_rows=len(q), empty_panels=int(counts.eq(0).sum()), strata=len(strata),
                   donor_rows_changed=int((donor != torch.arange(len(q))).sum()),
                   effective_weights_changed=int((applied != real).sum()),
                   evidence=_stats(scores), effective_coefficient=_stats(scale * applied),
                   effective_weighted_candidate_count=float((scale * applied.double() * counts).sum()),
                   panel_ids_sha256=_hash(panel), source_weights_sha256=_hash(real),
                   applied_weights_sha256=_hash(applied), category=category_stats)
    return dict(panel=panel, evidence=scores, real=real, donor=donor, applied=applied), details


def _local_ce(encoded, target, candidates, gallery, temperature):
    positive = (encoded * gallery[target]).sum(1, keepdim=True)
    others = (encoded[:, None, :] * gallery[candidates.clamp_min(0)]).sum(-1)
    scores = torch.cat((positive, others.masked_fill(candidates.lt(0), -torch.inf)), dim=1) / temperature
    labels = torch.zeros(len(encoded), dtype=torch.long, device=encoded.device)
    return F.cross_entropy(scores, labels, reduction="none")


def train(args, stage, bench, cache, identity, rank, world, device):
    q, text, objective = training_examples(args, bench, cache, identity, rank, device)
    if len(q) < args.batch_size:
        raise ValueError("Select at least one global training batch")
    supervision = stage / "train_weights.pt"
    rows = load_split(args.data_root, args.dataset, "train", args.limit).queries if args.limit else bench.queries
    row_ids = [row.key for row in rows]
    if rank == 0 and not supervision.is_file():
        panels, panel_stats = make_panels(objective, "visual", args.panel_size, args.duplicate_cos)
        data, summary = weight_queries(q, objective, panels, args.weights, args.local_weight)
        data["ids"] = row_ids
        write_json(stage / "weight_summary.json", {**panel_stats, **summary})
        save_tensor(supervision, data)
    synchronize()
    payload = torch.load(supervision, map_location="cpu", weights_only=True)
    panels, weights = payload["panel"].to(device), payload["applied"].to(device)
    summary = read_json(stage / "weight_summary.json")
    if (payload["ids"] != row_ids or len(weights) != len(q)
            or _hash(payload["panel"]) != summary["panel_ids_sha256"]
            or _hash(payload["applied"]) != summary["applied_weights_sha256"]):
        raise ValueError("Cached adaptive supervision disagrees with the training run")
    torch.manual_seed(42)
    head = RetrievalHead(identity["hidden_size"], args.width, "plane").to(device)
    model = DistributedDataParallel(head, device_ids=[device.index]) if world > 1 else head
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=.01)
    steps = math.ceil(len(q) / args.batch_size)
    total, warm = steps * args.epochs, int(.05 * steps * args.epochs)

    def rate(i):
        if i < warm:
            return (i + 1) / warm
        return .5 * (1 + math.cos(math.pi * (i - warm) / (total - warm)))

    schedule = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    ckpt, history = stage / "checkpoint.pt", []
    if ckpt.is_file():
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        head.load_state_dict(state["head"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        history = state["history"]
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(len(history), args.epochs):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        sums = torch.zeros(3, dtype=torch.float64, device=device)
        order = torch.randperm(len(q), generator=torch.Generator().manual_seed(42 + epoch)).to(device)
        for a, b in tqdm(shards(len(q), args.batch_size), total=steps, disable=rank != 0,
                         desc=f"Adaptive competition {epoch+1}/{args.epochs}"):
            batch = order[a:b]
            local = batch[rank::world]
            encoded = model(q[local], objective.gallery[objective.ref[local]], text[local])
            full = objective.loss_sum(encoded, local, batch, "gallery", args.temperature)
            panel = _local_ce(encoded, objective.target[local], panels[local], objective.gallery, args.temperature)
            weighted = (panel * weights[local]).sum()
            opt.zero_grad(set_to_none=True)
            ((full + args.local_weight * weighted) * (world / len(batch))).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            sums += torch.stack((full.detach(), panel.detach().sum(), weighted.detach()))
        if world > 1:
            dist.all_reduce(sums)
        if not sums.isfinite().all():
            raise FloatingPointError(f"Nonfinite training loss at epoch {epoch+1}")
        full, panel, weighted = (sums / len(order)).tolist()
        torch.cuda.synchronize(device)
        history.append(dict(epoch=epoch+1, loss=full+args.local_weight*weighted, gallery_ce=full,
                            panel_ce=panel, weighted_panel_ce=weighted, seconds=time.perf_counter()-start))
        if rank == 0:
            save_tensor(ckpt, dict(head=head.state_dict(), optimizer=opt.state_dict(),
                                   schedule=schedule.state_dict(), history=history))
            write_json(stage / "history.json", history)
            print(history[-1], flush=True)
        synchronize()
    if rank == 0:
        plot_loss(history, stage / "loss.png")
        write_json(stage / "timing.json", dict(train_queries=len(q), epochs=args.epochs, optimizer_steps=total,
                   train_seconds=sum(row["seconds"] for row in history), train_gallery=objective.gallery_counts,
                   peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
                   trainable_parameters=sum(p.numel() for p in head.parameters())))
        save_tensor(stage / "adapter.pt", dict(head={k: v.cpu() for k, v in head.state_dict().items()},
                    hidden=identity["hidden_size"], structure="plane", width=args.width,
                    dataset=args.dataset, base_model=identity["base_model"], layer=28))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["fashioniq", "cirr"], required=True)
    parser.add_argument("--weights", choices=["real", "permute"], required=True)
    parser.add_argument("--panel-size", type=int, default=32)
    parser.add_argument("--local-weight", type=float, default=.5)
    parser.add_argument("--duplicate-cos", type=float, default=.95)
    parser.add_argument("--run")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--limit", type=int, default=0, help="Training query limit. Validation uses the full split.")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    args.run = args.run or f"math_adaptive_{args.weights}"
    args.structure, args.objective = "plane", f"gallery + {args.weights} weighted visual conditional CE"
    if (args.run in {".", ".."} or Path(args.run).name != args.run or args.batch_size < 2 or args.limit < 0
            or min(args.panel_size, args.epochs, args.width) < 1 or not 0 <= args.duplicate_cos <= 1
            or not all(math.isfinite(x) and x > 0 for x in (args.local_weight, args.lr, args.temperature))):
        parser.error("Invalid run or training parameters")
    with distributed() as (rank, world, device):
        if args.batch_size % world:
            parser.error("Global batch must be divisible by number of GPUs")
        root = args.output_root / args.dataset
        run = root / args.run
        bench = load_split(args.data_root, args.dataset, "train")
        cache = root / "main/cache/sr_lka/layer-28/all"
        identity = read_json(cache / "config.json")
        if identity["kind"] != "sr_lka_raw" or identity["layer"] != 28:
            raise ValueError("Expected the frozen full layer-28 training cache")
        config = {k: v for k, v in vars(args).items() if k not in {"data_root", "output_root", "clean"}}
        config.update(seed=42, split="train", world=world, train_scope=scope_signature(bench),
                      raw_train_cache=digest_file(cache / "config.json"),
                      source=package_sources("train_adaptive_competition.py", "train_competition.py",
                                             "train_math_head.py", "edit_plane.py", "gallery_objective.py",
                                             "mining.py", "probe_readout.py", "probe_geometry.py"))
        with stage_directory(run / "train/math_head", config, args.clean, rank) as stage:
            if not (stage / "adapter.pt").is_file():
                train(args, stage, bench, cache, identity, rank, world, device)
        validate(args, root, run, rank, world, device)


if __name__ == "__main__":
    main()
