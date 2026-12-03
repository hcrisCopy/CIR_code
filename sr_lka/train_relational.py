"""Distill the annotated target's training-gallery neighborhood into the original plane head.

The endpoint loss remains full-gallery cross-entropy. The additional KL matches a sparse
teacher on the target's nearest images to a student distribution over all eligible images.
The control relocates exactly the same probability masses to uniform distinct image IDs.
"""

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
from gallery_cache import shard_file, shards
from metrics import scope_signature
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.provenance import package_sources
from sr_lka.train_math_head import RetrievalHead, plot_loss, training_examples, validate


def relation_pool(objective, rows):
    # GalleryObjective obtains blocked IDs from ALL training annotations, also in limited-query runs.
    mask = objective.allowed[objective.category[rows]]
    target = objective.target[rows]
    blocked = objective.blocked[rows]
    row, col = blocked.ge(0).nonzero(as_tuple=True)
    mask[row, blocked[row, col]] = False
    mask.scatter_(1, target[:, None], False)
    return mask


def _seed(key):
    stream = hashlib.sha256(("42:" + key).encode()).digest()
    return int.from_bytes(stream[:8], "little") % (2**63)


def _hash(values):
    return hashlib.sha256(values.contiguous().cpu().numpy().tobytes()).hexdigest()


@torch.no_grad()
def teacher_shard(objective, keys, rows, width, temperature):
    device = objective.gallery.device
    pool = relation_pool(objective, rows)
    eligible_count = pool.sum(1)
    if eligible_count.eq(0).any():
        raise ValueError("A training query has no eligible image after excluding all known positives and its reference")
    score = objective.gallery[objective.target[rows]] @ objective.gallery.T
    if not score.isfinite().all():
        raise ValueError("Non-finite frozen training-gallery similarity")
    # Exact exhaustive cosine ranking, with cache order breaking ties deterministically.
    k = min(width, score.size(1))
    top = torch.argsort(score.masked_fill(~pool, -torch.inf), dim=1, descending=True, stable=True)[:, :k]
    valid = pool.gather(1, top)
    teacher_logits = (score.gather(1, top) / temperature).masked_fill(~valid, -torch.inf)
    logp = F.log_softmax(teacher_logits, dim=1)
    prob = logp.exp()
    entropy = -(prob * logp.masked_fill(~valid, 0.)).sum(1)
    top = top.masked_fill(~valid, -1).cpu()
    pool_cpu = pool.cpu()
    random_ids = torch.full_like(top, -1)
    for i, key in enumerate(keys):
        eligible = pool_cpu[i].nonzero(as_tuple=True)[0]
        count = min(k, len(eligible))
        # Prefix of a uniform permutation is an ordered sample without replacement.
        rng = torch.Generator().manual_seed(_seed(key))
        chosen = torch.randperm(len(eligible), generator=rng)[:count]
        random_ids[i, :count] = eligible[chosen]
    random_scores = score.gather(1, random_ids.clamp_min(0).to(device))
    return dict(ids=keys, real=top, permute=random_ids, probability=prob.cpu(), entropy=entropy.cpu(),
                eligible=eligible_count.cpu(), target_neighbor_cos=(prob * score.gather(1, top.clamp_min(0).to(device))).sum(1).cpu(),
                random_neighbor_cos=(prob * random_scores).sum(1).cpu())


def build_teacher(args, stage, objective, keys, rank, world, device):
    folder = stage / "teacher"
    width = min(args.neighbors, len(objective.gallery))
    for a, b in tqdm(list(shards(len(keys), 128, rank, world)), desc="Build target-neighbor teacher", disable=rank != 0):
        path = shard_file(folder, a, b, "pt")
        if not path.is_file():
            rows = torch.arange(a, b, device=device)
            part = teacher_shard(objective, keys[a:b], rows, width, args.teacher_temperature)
            save_tensor(path, part)
    synchronize()
    blocks = []
    for a, b in shards(len(keys), 128):
        part = torch.load(shard_file(folder, a, b, "pt"), map_location="cpu", weights_only=True)
        if part["ids"] != keys[a:b] or part["probability"].shape != (b - a, width):
            raise ValueError(f"Training teacher image or query order changed at row {a}")
        blocks.append(part)
    data = {key: torch.cat([part[key] for part in blocks]) for key in blocks[0] if key != "ids"}
    real, perm, prob = data["real"], data["permute"], data["probability"]
    valid = real.ge(0)
    counts = valid.sum(1)
    if (not torch.equal(valid, perm.ge(0)) or not torch.equal(counts, data["eligible"].clamp_max(width))
            or not torch.allclose(prob.sum(1), torch.ones(len(keys)), rtol=1e-6, atol=1e-6)
            or (prob < 0).any() or prob[~valid].ne(0).any() or not data["entropy"].isfinite().all()):
        raise ValueError("Invalid teacher support, probability mass or entropy")
    if rank == 0:
        sorted_real = real.sort(dim=1).values.contiguous()
        insertion = torch.searchsorted(sorted_real, perm.contiguous()).clamp_max(width - 1)
        overlap = ((sorted_real.gather(1, insertion) == perm) & valid).sum()
        summary = dict(queries=len(keys), assigned_teacher=args.teacher, neighbors_max=width,
                       student_domain="all eligible training images excluding reference and all annotated targets",
                       eligible_min=int(data["eligible"].min()), eligible_max=int(data["eligible"].max()),
                       support_entries=int(counts.sum()), support_overlap=int(overlap),
                       mean_entropy_nats=float(data["entropy"].double().mean()),
                       mean_effective_neighbors=float(data["entropy"].double().exp().mean()),
                       mean_real_target_cosine=float(data["target_neighbor_cos"].double().mean()),
                       mean_permuted_target_cosine=float(data["random_neighbor_cos"].double().mean()),
                       teacher_probability_sha256=_hash(prob), entropy_sha256=_hash(data["entropy"]),
                       eligible_count_sha256=_hash(data["eligible"]), real_support_sha256=_hash(real),
                       permuted_support_sha256=_hash(perm), assigned_support_sha256=_hash(data[args.teacher]))
        write_json(stage / "teacher_summary.json", summary)
        print(f"Teacher: {summary['queries']} queries, {summary['support_entries']} entries, "
              f"mean entropy {summary['mean_entropy_nats']:.4f} nats", flush=True)
    return data[args.teacher].to(device), prob.to(device), data["entropy"].to(device)


def losses(encoded, objective, rows, supports, probability, entropy, temperature):
    logits = (encoded @ objective.gallery.T) / temperature
    target = objective.target[rows]
    pool = relation_pool(objective, rows)
    # Log-softmax sees precisely the same domain in the true and permuted arms.
    log_student = F.log_softmax(logits.masked_fill(~pool, -torch.inf), dim=1)
    ids = supports[rows]
    values = log_student.gather(1, ids.clamp_min(0)).masked_fill(ids < 0, 0.)
    kl = (-(probability[rows] * values).sum(1) - entropy[rows]).sum()
    endpoint_pool = pool.scatter(1, target[:, None], True)
    endpoint = F.cross_entropy(logits.masked_fill(~endpoint_pool, -torch.inf), target, reduction="sum")
    return endpoint, kl


@torch.no_grad()
def audit_losses(q, objective, supports, probability, entropy, temperature):
    """Check the efficient loss against the baseline CE and a dense KL on actual training rows."""
    rows = torch.arange(min(16, len(q)), device=q.device)
    query = F.normalize(q[rows], dim=1)
    ce, kl = losses(query, objective, rows, supports, probability, entropy, temperature)
    expected_ce = objective.loss_sum(query, rows, rows, "gallery", temperature)
    pool = relation_pool(objective, rows)
    student = F.log_softmax(((query @ objective.gallery.T) / temperature).masked_fill(~pool, -torch.inf), dim=1)
    dense = torch.zeros_like(student)
    dense.scatter_add_(1, supports[rows].clamp_min(0), probability[rows])
    if dense[~pool].ne(0).any():
        raise ValueError("Teacher assigned probability to an excluded image")
    expected_kl = F.kl_div(student.masked_fill(~pool, 0.), dense, reduction="sum")
    torch.testing.assert_close(ce, expected_ce, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(kl, expected_kl, rtol=1e-5, atol=1e-5)
    return dict(rows=len(rows), endpoint_ce_error=float((ce - expected_ce).abs()),
                sparse_vs_dense_kl_error=float((kl - expected_kl).abs()))


def train(args, stage, bench, cache, identity, rank, world, device):
    q, text, objective = training_examples(args, bench, cache, identity, rank, device)
    selected = load_split(args.data_root, args.dataset, "train", args.limit).queries if args.limit else bench.queries
    if len(q) != len(selected) or len(q) < args.batch_size:
        raise ValueError("Select at least one full training batch in the frozen query order")
    supports, prob, entropy = build_teacher(args, stage, objective, [row.key for row in selected], rank, world, device)
    if rank == 0:
        write_json(stage / "loss_audit.json", audit_losses(q, objective, supports, prob, entropy, args.temperature))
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
        data = torch.load(ckpt, map_location="cpu", weights_only=True)
        head.load_state_dict(data["head"])
        opt.load_state_dict(data["optimizer"])
        schedule.load_state_dict(data["schedule"])
        history = data["history"]
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(len(history), args.epochs):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        sums = torch.zeros(2, dtype=torch.float64, device=device)
        order = torch.randperm(len(q), generator=torch.Generator().manual_seed(args.seed + epoch)).to(device)
        for a, b in tqdm(shards(len(q), args.batch_size), total=steps, disable=rank != 0,
                         desc=f"Relational teacher {epoch+1}/{args.epochs}"):
            batch = order[a:b]
            local = batch[rank::world]
            encoded = model(q[local], objective.gallery[objective.ref[local]], text[local])
            ce, kl = losses(encoded, objective, local, supports, prob, entropy, args.temperature)
            opt.zero_grad(set_to_none=True)
            ((ce + args.relational_weight * kl) * (world / len(batch))).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            sums += torch.stack((ce.detach(), kl.detach()))
        if world > 1:
            dist.all_reduce(sums)
        if not sums.isfinite().all():
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch+1}")
        ce, kl = (sums / len(order)).tolist()
        torch.cuda.synchronize(device)
        history.append(dict(epoch=epoch+1, loss=ce+args.relational_weight*kl, gallery_ce=ce,
                            relational_kl=kl, seconds=time.perf_counter()-start))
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
    parser.add_argument("--teacher", choices=["real", "permute"], required=True)
    parser.add_argument("--neighbors", type=int, default=32)
    parser.add_argument("--relational-weight", type=float, default=.5)
    parser.add_argument("--teacher-temperature", type=float, default=.05)
    parser.add_argument("--seed", type=int, default=42, help="Head initialization and batch order. Teacher uses seed 42.")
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
    args.run = args.run or f"math_relational_{args.teacher}"
    args.structure, args.objective = "plane", f"gallery + {args.teacher} target-neighborhood KL"
    if (args.run in {".", ".."} or Path(args.run).name != args.run or args.batch_size < 2 or args.limit < 0
            or min(args.neighbors, args.epochs, args.width) < 1 or not 0 <= args.seed <= 2**63 - 1 - args.epochs
            or not all(math.isfinite(x) and x > 0 for x in (args.relational_weight, args.lr,
                                                            args.temperature, args.teacher_temperature))):
        parser.error("Invalid run or training parameters")
    torch.set_float32_matmul_precision("highest")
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
        config.update(teacher_seed=42, split="train", world=world, train_scope=scope_signature(bench),
                      raw_train_cache=digest_file(cache / "config.json"),
                      source=package_sources("train_relational.py", "train_math_head.py", "edit_plane.py",
                                             "gallery_objective.py", "mining.py", "probe_readout.py", "probe_geometry.py"))
        with stage_directory(run / "train/math_head", config, args.clean, rank) as stage:
            if not (stage / "adapter.pt").is_file():
                train(args, stage, bench, cache, identity, rank, world, device)
        validate(args, root, run, rank, world, device)


if __name__ == "__main__":
    main()
