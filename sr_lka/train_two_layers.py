"""Compare layer-14 and layer-28 edit features with the same frozen-gallery retrieval head."""

import argparse
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.cache_layer_edits import cache_directory, load_layer_edits
from sr_lka.math_val_cache import BATCH, load_val_features, rank_vectors
from sr_lka.probe_readout import RidgeDesign, shuffle_by_category
from sr_lka.provenance import package_sources
from sr_lka.summarize_experiments import ENDPOINTS, load_run, paired_effect
from sr_lka.train_math_head import RetrievalHead, plot_loss, training_examples


ARMS = ("plain28", "only14", "repeat28", "concat14", "innovation", "shuffled")
INNOVATION = {"innovation", "shuffled"}
SOURCES = ("train_two_layers.py", "cache_layer_edits.py", "train_math_head.py", "edit_plane.py",
           "gallery_objective.py", "mining.py", "probe_readout.py", "math_val_cache.py")


def run_name(args, arm):
    return f"math_layers_{arm}" + (f"_first{args.limit}" if args.limit else "")


def needs_early(arm):
    return arm not in {"plain28", "repeat28"}


def layer_signature(args, split):
    path = cache_directory(args.output_root, args.dataset, split, 14)
    return digest_file(path / "verified.json")


def early_text(args, bench, rows, late, base_model):
    ids, terminal, edits, meta = load_layer_edits(args.output_root, args.dataset, bench.split, 14, bench, limit=0)
    if list(ids) != [q.key for q in bench.queries] or edits.shape != terminal.shape or edits.dtype != torch.float32:
        raise ValueError(f"Layer-14 cache disagrees with {bench.split} query order or feature shape")
    main = args.output_root / args.dataset / "main"
    folder = "cache/sr_lka/layer-28/all" if bench.split == "train" else "analysis/sr_lka/math-val-features"
    if (meta["base_model"] != base_model or meta["q0_and_counts_exact_rows"] != len(ids)
            or meta["native_source_sha256"] != digest_file(main / folder / "config.json")):
        raise ValueError("Layer-14 and layer-28 differ in their verified frozen query source")
    positions = {key: i for i, key in enumerate(ids)}
    early = edits[[positions[q.key] for q in rows]].to(late.device)
    if early.shape != late.shape or not torch.equal(early.ne(0).any(1), late.ne(0).any(1)):
        raise ValueError("Layer-14 and layer-28 edit spans or feature widths disagree")
    return early


def rotation(hidden, device):
    # A signed, permuted Walsh-Hadamard transform gives two complementary orthogonal blocks.
    if hidden <= 1 or hidden & (hidden - 1):
        raise ValueError("Expected a power-of-two frozen hidden width")
    rng = torch.Generator().manual_seed(42)
    signs = (2 * torch.randint(2, (hidden,), generator=rng) - 1).float().to(device)
    perm = torch.randperm(hidden, generator=rng).to(device)
    base = torch.ones(1, 1, device=device)
    for _ in range(hidden.bit_length() - 1):
        base = torch.cat((torch.cat((base, base), 1), torch.cat((base, -base), 1)), 0)
    return (signs[:, None] * base[:, perm]) / math.sqrt(hidden)


def late_design(q, late):
    # q is the native normalized layer-28 terminal. Preserve both its direction and edit text direction.
    return torch.cat((F.normalize(q.float(), dim=1), F.normalize(late, dim=1)), 1)


@torch.no_grad()
def fit_features(arm, q, late, early, ridge):
    fit = {"arm": arm}
    if arm in {"plain28", "only14"}:
        return fit, {}
    valid = late.ne(0).any(1)
    matrix = rotation(late.shape[1], late.device)
    left, right = matrix.chunk(2, dim=1)
    lo = late[valid] @ left
    hi = (late if arm == "repeat28" else early)[valid] @ right
    report = {"nonempty_training_edits": int(valid.sum()), "projection_seed": 42, "block_width": left.shape[1]}
    if arm in INNOVATION:
        # Regress the projected response directly: projection commutes with centered multivariate ridge.
        x = late_design(q[valid], late[valid]).double()
        design = RidgeDesign(x, ridge)
        y = hi.double()
        y_mean = y.mean(0)
        centered = y - y_mean
        if design.dual:
            coef = design.x.T @ torch.cholesky_solve(centered, design.factor)
        else:
            coef = torch.cholesky_solve(design.x.T @ centered, design.factor)
        fit.update(coef=coef.float().cpu(), intercept=(y_mean - design.mean @ coef).float().cpu())
        hi -= x.float() @ fit["coef"].to(q.device) + fit["intercept"].to(q.device)
        report["ridge_train_residual_variance_fraction"] = float(hi.double().square().sum() / centered.square().sum())
        report["fixed_ridge_coefficients_including_intercept"] = coef.numel() + y_mean.numel()
    rms = torch.stack((lo.square().mean().sqrt(), hi.square().mean().sqrt()))
    if not torch.isfinite(rms).all() or (rms <= 0).any():
        raise ValueError("Cannot scale constant or nonfinite training feature blocks")
    fit["rms"] = rms.cpu()
    report["block_rms_from_train"] = rms.tolist()
    return fit, report


@torch.no_grad()
def feature_input(fit, q, late, early, rows, split):
    arm = fit["arm"]
    if arm == "plain28":
        return late
    if arm == "only14":
        return early
    valid = late.ne(0).any(1)
    left, right = rotation(late.shape[1], late.device).chunk(2, dim=1)
    lo = late @ left
    hi = (late if arm == "repeat28" else early) @ right
    if arm in INNOVATION:
        hi -= late_design(q, late) @ fit["coef"].to(q.device) + fit["intercept"].to(q.device)
    if arm == "shuffled":
        # Independent, label-free derangements for train and val. Empty instructions stay empty.
        active = valid.nonzero().flatten()
        active_rows = [rows[i] for i in active.tolist()]
        groups = {}
        for row in active_rows:
            groups[row.category] = groups.get(row.category, 0) + 1
        if any(count < 2 for count in groups.values()):
            raise ValueError("Need at least two nonempty edits per represented category for a shuffled control")
        order = shuffle_by_category(active_rows, random.Random(f"42:{split}"))
        hi[active] = hi[active[order]]
    scales = fit["rms"].to(q.device)
    text = torch.cat((lo / scales[0], hi / scales[1]), 1)
    return text.masked_fill(~valid[:, None], 0)


def train(args, dest, bench, cache, identity, rank, world, device):
    q, late, objective = training_examples(args, bench, cache, identity, rank, device)
    rows = load_split(args.data_root, args.dataset, "train", args.limit).queries if args.limit else bench.queries
    if len(rows) < args.batch_size:
        raise ValueError("Select at least one full global training batch")
    early = early_text(args, bench, rows, late, identity["base_model"]) if needs_early(args.arm) else None
    fit_path = dest / "feature_transform.pt"
    if rank == 0 and not fit_path.is_file():
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        fit, report = fit_features(args.arm, q, late, early, args.ridge)
        torch.cuda.synchronize(device)
        write_json(dest / "feature_fit.json", dict(arm=args.arm, fit_split="train", fit_queries=len(rows),
                   fit_seconds=time.perf_counter()-start, **report))
        save_tensor(fit_path, fit)
    synchronize()
    fit = torch.load(fit_path, weights_only=True, map_location="cpu")
    text = feature_input(fit, q, late, early, rows, "train")
    del early, late
    torch.manual_seed(42)
    head = RetrievalHead(q.size(1), args.width, "plane").to(device)
    model = DistributedDataParallel(head, device_ids=[device.index]) if world > 1 else head
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=.01)
    steps = math.ceil(len(rows) / args.batch_size)
    total = steps * args.epochs
    warm = int(.05 * total)

    def rate(i):
        if i < warm:
            return (i + 1) / warm
        return .5 * (1 + math.cos(math.pi * (i - warm) / (total - warm)))

    lr = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    checkpoint = dest / "checkpoint.pt"
    history = []
    if checkpoint.is_file():
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        head.load_state_dict(saved["head"])
        opt.load_state_dict(saved["optimizer"])
        lr.load_state_dict(saved["schedule"])
        history = saved["history"]
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(len(history), args.epochs):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(42 + epoch)).to(device)
        loss_epoch = q.new_zeros(())
        for a, b in tqdm(shards(len(rows), args.batch_size), total=steps, desc=f"{args.arm} epoch {epoch+1}",
                         disable=rank != 0):
            ids = order[a:b]
            local = ids[rank::world]
            output = model(q[local], objective.gallery[objective.ref[local]], text[local])
            loss = objective.loss_sum(output, local, ids, "gallery", args.temperature)
            opt.zero_grad(set_to_none=True)
            (loss * (world / len(ids))).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            lr.step()
            loss_epoch += loss.detach()
        if world > 1:
            dist.all_reduce(loss_epoch)
        torch.cuda.synchronize(device)
        value = float(loss_epoch / len(rows))
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch+1}")
        history.append(dict(epoch=epoch+1, loss=value, seconds=time.perf_counter()-start))
        if rank == 0:
            save_tensor(checkpoint, dict(head=head.state_dict(), optimizer=opt.state_dict(),
                                         schedule=lr.state_dict(), history=history))
            write_json(dest / "history.json", history)
            print(history[-1], flush=True)
        synchronize()
    if rank == 0:
        plot_loss(history, dest / "loss.png")
        write_json(dest / "timing.json", dict(train_queries=len(q), train_gallery=objective.gallery_counts,
                   epochs=args.epochs, optimizer_steps=total, train_seconds=sum(r["seconds"] for r in history),
                   trainable_parameters=sum(p.numel() for p in head.parameters()),
                   peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20))
        save_tensor(dest / "adapter.pt", dict(head={k: v.cpu() for k, v in head.state_dict().items()},
                    hidden=q.size(1), width=args.width, dataset=args.dataset, base_model=identity["base_model"],
                    structure="plane", arm=args.arm, feature_transform_sha256=digest_file(fit_path)))


@torch.inference_mode()
def validate(args, root, run, rank, world, device):
    bench = load_split(args.data_root, args.dataset, "val")
    train_dir = run / "train/math_head"
    adapter = train_dir / "adapter.pt"
    fit_path = train_dir / "feature_transform.pt"
    schema = dict(dataset=args.dataset, run=run.name, mode="math_head", arm=args.arm, structure="plane",
                  objective="gallery", split="val", limit=0, protocol=PROTOCOL, batch_size=BATCH,
                  head_batch=args.batch_size, scope_sha256=scope_signature(bench), adapter_sha256=digest_file(adapter),
                  layer14=layer_signature(args, "val") if needs_early(args.arm) else None,
                  val_features=digest_file(root / "main/analysis/sr_lka/math-val-features/config.json"),
                  source=package_sources(*SOURCES))
    with stage_directory(run / "eval/math_head/val/all", schema, args.clean, rank) as dest:
        if (dest / "metrics.json").is_file():
            return
        state = torch.load(adapter, weights_only=True, map_location="cpu")
        q, late, images, meta = load_val_features(args.output_root, args.dataset, bench)
        if (state["base_model"] != meta["gallery"]["base_model"] or state["dataset"] != args.dataset
                or state["arm"] != args.arm or state["feature_transform_sha256"] != digest_file(fit_path)):
            raise ValueError("Training state, feature transformation or frozen validation model differs")
        q, late = q.to(device), late.to(device)
        early = early_text(args, bench, bench.queries, late, state["base_model"]) if needs_early(args.arm) else None
        fit = torch.load(fit_path, weights_only=True, map_location="cpu")
        text = feature_input(fit, q, late, early, bench.queries, "val")
        head = RetrievalHead(state["hidden"], state["width"], "plane").to(device).eval()
        head.load_state_dict(state["head"])
        for a, b in tqdm(list(shards(len(q), args.batch_size, rank, world)), desc="Encode full validation",
                         disable=rank != 0):
            file = shard_file(dest / "queries", a, b, "pt")
            if file.is_file():
                continue
            rows = bench.queries[a:b]
            ref = torch.stack([images[row.reference] for row in rows]).to(device)
            save_tensor(file, dict(ids=[row.key for row in rows], vectors=head(q[a:b], ref, text[a:b]).cpu()))
        synchronize()
        if rank == 0:
            parts = []
            for a, b in shards(len(q), args.batch_size):
                part = torch.load(shard_file(dest / "queries", a, b, "pt"), weights_only=True, map_location="cpu")
                if part["ids"] != [row.key for row in bench.queries[a:b]] or part["vectors"].shape != q[a:b].shape:
                    raise ValueError("Validation shard differs from official query order or hidden width")
                parts.append(part["vectors"])
            records = rank_vectors(bench, torch.cat(parts), images)
            for a, b in shards(len(q), BATCH):
                write_json(shard_file(dest / "rankings", a, b, "json"), records[a:b])
            context = dict(dataset=args.dataset, split="val", partial=False, queries=len(q),
                           protocol=PROTOCOL, scope_sha256=schema["scope_sha256"], method_label=f"Layers {args.arm}")
            stats = summarize(args.dataset, records)
            write_json(dest / "report_context.json", context)
            write_json(dest / "metrics.json", {**context, **stats})
            print("Full validation", stats["metrics"], flush=True)


def compare(args):
    bench = load_split(args.data_root, args.dataset, "val")
    root = args.output_root / args.dataset
    scope = scope_signature(bench)
    expected = dict(dataset=args.dataset, split="val", partial=False, protocol=PROTOCOL,
                    queries=len(bench.queries), scope_sha256=scope)
    metrics, hits, comparisons, costs = {}, {}, {}, {}
    names = [x[0] for x in ENDPOINTS[args.dataset]]
    names.append(f"mean({','.join(names)})")
    budget = None
    for arm in ARMS:
        run = run_name(args, arm)
        cfg = read_json(root / run / "train/math_head/config.json")
        matched = {k: cfg[k] for k in ("seed", "width", "global_batch", "lr", "temperature", "epochs", "limit",
                                        "world", "train_scope", "raw_cache", "objective", "structure", "ridge")}
        if cfg["arm"] != arm or cfg["limit"] != args.limit or (budget is not None and budget != matched):
            raise ValueError(f"Unmatched training configuration for {run}")
        budget = matched
        metrics[arm], hits[arm] = load_run(root / run / "eval/math_head/val/all", bench, expected, run, "math_head")
        stage = root / run / "train/math_head"
        costs[arm] = {"head": read_json(stage / "timing.json"), "preprocessing": read_json(stage / "feature_fit.json")}
    contrasts = [("repeat28", "plain28"), ("only14", "plain28"), ("concat14", "repeat28"),
                 ("innovation", "repeat28"), ("innovation", "concat14"), ("innovation", "shuffled"),
                 ("innovation", "plain28")]
    official = root / "math_plane_gallery"
    if not args.limit and (official / "eval/math_head/val/all/metrics.json").is_file():
        old = read_json(official / "train/math_head/config.json")
        checks = ("seed", "width", "lr", "temperature", "epochs", "limit", "global_batch", "world",
                  "train_scope", "structure", "objective")
        if all(old[key] == budget[key] for key in checks) and old["raw_train_cache"] == budget["raw_cache"]:
            metrics["math_plane_gallery"], hits["math_plane_gallery"] = load_run(
                official / "eval/math_head/val/all", bench, expected, official.name, "math_head")
            contrasts.append(("plain28", "math_plane_gallery"))
    for arm, control in contrasts:
        diff = paired_effect(bench.queries, hits[arm] - hits[control], args.draws, names)
        for key in names:
            if not np.isclose(diff[key]["delta_pp"], metrics[arm][key] - metrics[control][key], atol=1e-8):
                raise ValueError(f"Paired macro difference disagrees for {arm}/{control}/{key}")
        comparisons[f"{arm}_minus_{control}"] = diff
    folder = args.output_root / "math_exploration_1203/two_layers" / (f"first-{args.limit}" if args.limit else "all")
    write_json(folder / f"{args.dataset}.json", dict(**expected, seed=42, draws=args.draws, budget=budget,
               reference_count=len({r.reference for r in bench.queries}), metrics=metrics, costs=costs,
               comparisons=comparisons))
    for name, diff in comparisons.items():
        print(name, names[-1], diff[names[-1]], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["fashioniq", "cirr"], required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--arm", choices=ARMS)
    action.add_argument("--compare", action="store_true", help="Compare the six saved runs (CPU only)")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256, help="Global batch size")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--ridge", type=float, default=.01, help="Penalty relative to average train design eigenvalue")
    parser.add_argument("--limit", type=int, default=0, help="Select training rows from full caches; val stays full")
    parser.add_argument("--draws", type=int, default=2000, help="Reference bootstrap draws for --compare")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if (min(args.width, args.epochs) < 1 or args.batch_size < 2 or args.limit < 0 or args.draws < 2
            or not all(math.isfinite(v) and v > 0 for v in (args.lr, args.temperature, args.ridge))):
        parser.error("Invalid width, query count, budget or resampling settings")
    if args.compare:
        compare(args)
        return
    with distributed() as (rank, world, device):
        if args.batch_size % world:
            parser.error("The global batch must be divisible by world size")
        root = args.output_root / args.dataset
        run = root / run_name(args, args.arm)
        bench = load_split(args.data_root, args.dataset, "train")
        cache = root / "main/cache/sr_lka/layer-28/all"
        identity = read_json(cache / "config.json")
        if identity["kind"] != "sr_lka_raw" or identity["layer"] != 28:
            raise ValueError("Expected the frozen layer-28 training cache")
        cfg = dict(dataset=args.dataset, split="train", run=run.name, seed=42, arm=args.arm, structure="plane",
                   objective="gallery", ridge=args.ridge, width=args.width, lr=args.lr, temperature=args.temperature,
                   epochs=args.epochs, global_batch=args.batch_size, limit=args.limit, world=world,
                   raw_cache=digest_file(cache / "config.json"), train_scope=scope_signature(bench),
                   layer14=layer_signature(args, "train") if needs_early(args.arm) else None,
                   source=package_sources(*SOURCES))
        with stage_directory(run / "train/math_head", cfg, args.clean, rank) as dest:
            if not (dest / "adapter.pt").is_file():
                train(args, dest, bench, cache, identity, rank, world, device)
        validate(args, root, run, rank, world, device)


if __name__ == "__main__":
    main()
