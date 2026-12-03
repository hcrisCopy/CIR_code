"""Compare two directional pair margins with the original average assignment margin."""

import argparse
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
from sr_lka.mining import positive_index_signature
from sr_lka.paired import annotated_edit_targets, build_partner_table, plan_batch_pairs, swap_loss_sum
from sr_lka.provenance import package_sources
from sr_lka.train_math_head import RetrievalHead, plot_loss, training_examples, validate


def pair_losses(first, second, target_first, target_second, margin, temperature):
    """Both penalties count each pair once and coincide when its two directional gaps agree."""
    delta = target_first.float() - target_second.float()
    g1 = (first.float() * delta).sum(1)
    g2 = -(second.float() * delta).sum(1)
    threshold = margin * delta.norm(dim=1)
    directional = .5 * (F.softplus((threshold - g1) / temperature)
                        + F.softplus((threshold - g2) / temperature))
    assignment = swap_loss_sum(first, second, target_first, target_second, margin=margin, temperature=temperature)
    return directional.sum(), assignment, g1, g2


def partners_for_run(args, stage, bench, rows, objective, rank):
    file = stage / "partners.pt"
    keys = [row.key for row in rows]
    if rank == 0 and not file.is_file():
        # Even with --limit, a target annotated for both edits elsewhere excludes their pair.
        known = annotated_edit_targets(bench.queries, rows)
        table = build_partner_table(rows, objective.target.cpu(), objective.gallery,
                                    known_targets=known, duplicate_cos=args.duplicate_cos, seed=42)
        eligible = table.ge(0).nonzero(as_tuple=True)[0].tolist()
        if not eligible:
            raise ValueError("No eligible training pair. Increase --limit or use the full training split.")
        summary = dict(training_queries=len(rows), eligible_queries=len(eligible),
                       eligible_references=len({rows[i].reference for i in eligible}),
                       duplicate_cos=args.duplicate_cos, partner_seed=42,
                       annotated_edit_targets_sha256=positive_index_signature(known),
                       partner_indices_sha256=hashlib.sha256(table.numpy().tobytes()).hexdigest())
        write_json(stage / "pair_summary.json", summary)
        save_tensor(file, dict(ids=keys, partners=table))
    synchronize()
    data = torch.load(file, map_location="cpu", weights_only=True)
    table, summary = data["partners"], read_json(stage / "pair_summary.json")
    if (data["ids"] != keys or table.shape != (len(keys),) or table.dtype != torch.long
            or hashlib.sha256(table.numpy().tobytes()).hexdigest() != summary["partner_indices_sha256"]):
        raise ValueError("Cached pair supervision disagrees with the selected training queries")
    return table


@torch.no_grad()
def audit_losses(args, q, objective, partners):
    rows = partners.ge(0).nonzero(as_tuple=True)[0][:32]
    other = partners[rows].to(q.device)
    rows = rows.to(q.device)
    first, second = F.normalize(q[rows], dim=1), F.normalize(q[other], dim=1)
    t1, t2 = objective.gallery[objective.target[rows]], objective.gallery[objective.target[other]]
    direct, assignment, g1, g2 = pair_losses(first, second, t1, t2, args.margin, args.temperature)
    threshold = args.margin * (t1 - t2).norm(dim=1)
    formula = F.softplus((threshold - .5 * (g1 + g2)) / args.temperature).sum()
    torch.testing.assert_close(assignment, formula, rtol=1e-5, atol=1e-5)
    # Convexity gives directional >= assignment. Balanced gaps must have the same loss.
    balanced, balanced_swap, _, _ = pair_losses(first, -first, t1, t2, args.margin, args.temperature)
    torch.testing.assert_close(balanced, balanced_swap, rtol=1e-5, atol=1e-5)
    if direct < assignment - 1e-5 * len(rows):
        raise ValueError("Directional loss violates the convexity bound")
    return dict(pairs=len(rows), assignment_formula_error=float((assignment-formula).abs()),
                balanced_gap_error=float((balanced-balanced_swap).abs()),
                native_mean_directional_minus_assignment=float((direct-assignment)/len(rows)))


def train(args, stage, bench, cache, identity, rank, world, device):
    q, text, gallery_loss = training_examples(args, bench, cache, identity, rank, device)
    rows = load_split(args.data_root, args.dataset, "train", args.limit).queries if args.limit else bench.queries
    if len(rows) != len(q) or len(rows) < args.batch_size:
        raise ValueError("Select at least one full training batch in the frozen query order")
    partners = partners_for_run(args, stage, bench, rows, gallery_loss, rank)
    if rank == 0:
        write_json(stage / "loss_audit.json", audit_losses(args, q, gallery_loss, partners))
    torch.manual_seed(args.seed)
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
    directional_weight = float(args.pair_loss == "bottleneck")
    for epoch in range(len(history), args.epochs):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        sums = torch.zeros(8, dtype=torch.float64, device=device)
        order = torch.randperm(len(q), generator=torch.Generator().manual_seed(args.seed + epoch)).tolist()
        plan_hash = hashlib.sha256()
        expected = 0
        for a, b in tqdm(shards(len(q), args.batch_size), total=steps, disable=rank != 0,
                         desc=f"Paired edit margins {epoch+1}/{args.epochs}"):
            batch = order[a:b]
            positions, others = plan_batch_pairs(batch, partners, fraction=args.pair_fraction)
            expected += len(positions)
            # Keep batch boundaries in the digest for exact matched-compute checks across runs.
            plan_hash.update(repr((a, [(batch[i], j) for i, j in zip(positions, others)])).encode())
            selected = [(pos // world, other) for pos, other in zip(positions, others) if pos % world == rank]
            batch_ids = torch.tensor(batch, dtype=torch.long, device=device)
            local = batch_ids[rank::world]
            anchors = torch.tensor([pos for pos, _ in selected], dtype=torch.long, device=device)
            extra = torch.tensor([other for _, other in selected], dtype=torch.long, device=device)
            # Partners enter one shared forward. Full-gallery CE uses only the original primary rows.
            forward = torch.cat((local, extra))
            encoded = model(q[forward], gallery_loss.gallery[gallery_loss.ref[forward]], text[forward])
            primary = encoded[:len(local)]
            ce = gallery_loss.loss_sum(primary, local, batch_ids, "gallery", args.temperature)
            t1 = gallery_loss.gallery[gallery_loss.target[local[anchors]]]
            t2 = gallery_loss.gallery[gallery_loss.target[extra]]
            direct, assignment, g1, g2 = pair_losses(primary[anchors], encoded[len(local):],
                                                     t1, t2, args.margin, args.temperature)
            # Both graphs run in both arms. Only the chosen penalty has a nonzero gradient weight.
            chosen = directional_weight * direct + (1 - directional_weight) * assignment
            loss = ce * (world / len(batch)) + args.pair_weight * chosen * (world / max(1, len(positions)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            both = ((g1 > 0) & (g2 > 0)).sum()
            assigned = (g1 + g2 > 0).sum()
            sums += torch.stack((ce.detach(), direct.detach(), assignment.detach(), both, assigned,
                                 g1.new_tensor(len(extra)), torch.minimum(g1, g2).detach().sum(),
                                 loss.detach() * (len(batch) / world)))
        if world > 1:
            dist.all_reduce(sums)
        if not sums.isfinite().all() or int(sums[5]) != expected or not expected:
            raise ValueError("Non-finite loss or inconsistent global pair count")
        ce, direct, assignment, both, assigned, pairs, weak, objective_total = sums.tolist()
        ce, direct, assignment = ce / len(q), direct / pairs, assignment / pairs
        torch.cuda.synchronize(device)
        history.append(dict(epoch=epoch+1, loss=objective_total/len(q),
                            gallery_ce=ce, directional_pair_loss=direct, assignment_pair_loss=assignment,
                            pair_rows=int(pairs), pair_plan_sha256=plan_hash.hexdigest(),
                            both_correct=both/pairs, assignment_correct=assigned/pairs,
                            assignment_correct_but_one_wrong=(assigned-both)/pairs,
                            mean_weaker_margin=weak/pairs, seconds=time.perf_counter()-start))
        if rank == 0:
            save_tensor(ckpt, dict(head=head.state_dict(), optimizer=opt.state_dict(),
                                   schedule=schedule.state_dict(), history=history))
            write_json(stage / "history.json", history)
            print(history[-1], flush=True)
        synchronize()
    if rank == 0:
        plot_loss(history, stage / "loss.png")
        write_json(stage / "timing.json", dict(train_queries=len(q), epochs=args.epochs, optimizer_steps=total,
                   primary_rows=len(q)*args.epochs, extra_forward_rows=sum(row["pair_rows"] for row in history),
                   train_seconds=sum(row["seconds"] for row in history), train_gallery=gallery_loss.gallery_counts,
                   peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
                   trainable_parameters=sum(p.numel() for p in head.parameters())))
        save_tensor(stage / "adapter.pt", dict(head={k: v.cpu() for k, v in head.state_dict().items()},
                    hidden=identity["hidden_size"], structure="plane", width=args.width,
                    dataset=args.dataset, base_model=identity["base_model"], layer=28))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["fashioniq", "cirr"], required=True)
    parser.add_argument("--pair-loss", choices=["bottleneck", "assignment"], required=True)
    parser.add_argument("--pair-weight", type=float, default=.2)
    parser.add_argument("--pair-fraction", type=float, default=.25)
    parser.add_argument("--margin", type=float, default=.1)
    parser.add_argument("--duplicate-cos", type=float, default=.95)
    parser.add_argument("--seed", type=int, default=42, help="Head and batch order seed. Partner sampling uses 42.")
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
    suffix = "" if args.seed == 42 else f"_seed{args.seed}"
    args.run = args.run or f"math_pair_{args.pair_loss}{suffix}"
    args.structure, args.objective = "plane", f"gallery + {args.pair_loss} pair margin"
    if (args.run in {".", ".."} or Path(args.run).name != args.run or args.batch_size < 2 or args.limit < 0
            or min(args.epochs, args.width) < 1 or not 0 <= args.seed <= 2**63 - 1 - args.epochs
            or not math.isfinite(args.margin) or args.margin < 0 or not 0 <= args.duplicate_cos <= 1
            or not 0 < args.pair_fraction <= 1
            or not all(math.isfinite(x) and x > 0 for x in (args.pair_weight, args.lr, args.temperature))):
        parser.error("Invalid run, pair margin or training parameters")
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
        config.update(partner_seed=42, split="train", world=world, train_scope=scope_signature(bench),
                      raw_train_cache=digest_file(cache / "config.json"),
                      source=package_sources("train_pair_margin.py", "train_math_head.py", "paired.py",
                                             "edit_plane.py", "gallery_objective.py", "mining.py",
                                             "probe_readout.py", "probe_geometry.py"))
        with stage_directory(run / "train/math_head", config, args.clean, rank) as stage:
            if not (stage / "adapter.pt").is_file():
                train(args, stage, bench, cache, identity, rank, world, device)
        validate(args, root, run, rank, world, device)


if __name__ == "__main__":
    main()
