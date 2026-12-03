"""Learn which frozen layer-28 edit tokens to pool, varying only the auxiliary scoring tokens."""

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.cache import _read
from sr_lka.cache_layer_edits import cache_directory
from sr_lka.math_token_cache import _dest, load_packed_tokens
from sr_lka.math_val_cache import BATCH, load_val_features, rank_vectors
from sr_lka.provenance import package_sources
from sr_lka.summarize_experiments import ENDPOINTS, load_run, paired_effect
from sr_lka.train_math_head import RetrievalHead, plot_loss, training_examples
from sr_lka.train_token_head import PackedBatch


ARMS = ("late", "aligned", "shifted")
SOURCES = ("train_layer_token_pool.py", "train_math_head.py", "train_token_head.py", "math_token_cache.py",
           "math_val_cache.py", "cache_layer_edits.py", "edit_plane.py", "gallery_objective.py", "mining.py")


def run_name(args, arm):
    return f"token_layer_pool_{arm}" + (f"_first{args.limit}" if args.limit else "")


def inputs(args, split):
    late = _dest(args.output_root, args.dataset, split)
    early = cache_directory(args.output_root, args.dataset, split, 14)
    return dict(late=digest_file(late / "verified.json"),
                early=digest_file(early / "verified.json") if args.arm != "late" else None)


class LayerTokens:
    """Fill the auxiliary tensor in memory against the exact verified layer-28 token offsets."""

    def __init__(self, args, bench, rows, base_model, device, rank):
        self.arm = args.arm
        split, ds = bench.split, bench.dataset
        packed = load_packed_tokens(args.output_root, ds, split, bench)
        native = args.output_root / ds / "main"
        native /= "cache/sr_lka/layer-28/all" if split == "train" else "analysis/sr_lka/math-val-features"
        source_sha = digest_file(native / "config.json")
        late_cfg = read_json(_dest(args.output_root, ds, split) / "config.json")
        if late_cfg["source_manifest"] != source_sha:
            raise ValueError("Packed layer-28 tokens and native retrieval features differ")
        self.late = PackedBatch(packed, bench, rows, device)
        if self.arm == "late":
            return
        directory = cache_directory(args.output_root, ds, split, 14)
        cfg, status = read_json(directory / "config.json"), read_json(directory / "verified.json")
        if ((cfg["dataset"], cfg["split"], cfg["layer"], cfg["limit"]) != (ds, split, 14, 0)
                or cfg["base_model"] != base_model or cfg["native_source_sha256"] != source_sha
                or status["config_sha256"] != digest_file(directory / "config.json")
                or cfg["full_scope_sha256"] != scope_signature(bench)
                or status["q0_and_counts_exact_rows"] != len(packed["ids"])
                or status["tokens"] != len(packed["tokens"])):
            raise ValueError("Layer-14 and layer-28 tokens must come from the same prompts, spans and model")
        self.early = torch.empty_like(self.late.tokens)
        offsets = packed["offsets"]
        for a, b in tqdm(list(shards(len(bench.queries), cfg["file_rows"])), desc=f"Verify {split} token positions",
                         disable=rank != 0):
            file = shard_file(directory / "queries", a, b, "pt")
            if digest_file(file) != status["shards_sha256"][file.name]:
                raise ValueError(f"Changed layer-14 token archive: {file}")
            part = _read(file)
            start, stop = int(offsets[a]), int(offsets[b])
            if (part["ids"] != packed["ids"][a:b] or part["config_sha256"] != status["config_sha256"]
                    or not torch.equal(part["offsets"], offsets[a:b+1] - start)
                    or part["tokens"].shape != (stop-start, self.late.tokens.size(1))
                    or part["tokens"].dtype != torch.bfloat16):
                raise ValueError(f"Inconsistent edit position or query identity at {file}")
            self.early[start:stop].copy_(part["tokens"])

    def batch(self, rows):
        late, valid = self.late.batch(rows)
        if self.arm == "late" or not len(self.late.tokens):
            return late, late, valid
        lengths = self.late.lengths[rows, None]
        pos = torch.arange(valid.size(1), device=rows.device)[None, :]
        if self.arm == "shifted":
            # Every real position moves for n >= 2. No source token enters another instruction.
            pos = (pos + lengths // 2) % lengths.clamp_min(1)
        idx = (self.late.starts[rows, None] + pos).clamp_max(len(self.early) - 1)
        return late, self.early[idx], valid


class WeightedPlane(nn.Module):
    def __init__(self, hidden, width, score_width):
        super().__init__()
        self.plane = RetrievalHead(hidden, width, "plane")
        self.context = nn.Linear(2 * hidden, score_width)
        self.late = nn.Linear(hidden, score_width, bias=False)
        self.aux = nn.Linear(hidden, score_width, bias=False)
        self.score = nn.Linear(score_width, 1, bias=False)
        nn.init.zeros_(self.score.weight)
        self.scale = math.sqrt(hidden)

    def forward(self, q, r, late, aux, mask, diagnostics=False):
        context = torch.cat((F.normalize(q, dim=1), F.normalize(r, dim=1)), 1)
        late = late.float()
        # Separate nonlinear branches keep both scoring projections useful even when both read layer 28.
        keys = F.gelu(self.late(F.normalize(late, dim=-1) * self.scale))
        keys = keys + F.gelu(self.aux(F.normalize(aux.float(), dim=-1) * self.scale))
        logits = self.score(torch.tanh(keys + self.context(context * self.scale)[:, None])).squeeze(-1)
        weights = logits.masked_fill(~mask, torch.finfo(logits.dtype).min).softmax(1) * mask
        # The scoring elements never enter the value path: pool original unnormalized layer-28 states.
        pooled = (late * weights[:, :, None]).sum(1)
        result = self.plane(q, r, pooled)
        if not diagnostics:
            return result
        counts = mask.sum(1).float()
        uniform = mask.float() / counts.clamp_min(1)[:, None]
        eff = (counts * weights.square().sum(1)).clamp_min(1e-12).reciprocal()
        return result, torch.stack((counts, eff, .5 * (weights-uniform).abs().sum(1), weights.max(1).values), 1)


def train(args, dest, bench, cache, raw, rank, world, device):
    q, mean, gallery = training_examples(args, bench, cache, raw, rank, device)
    rows = load_split(args.data_root, args.dataset, "train", args.limit).queries if args.limit else bench.queries
    if len(rows) < args.batch_size:
        raise ValueError("Select at least one full global training batch")
    packed = LayerTokens(args, bench, rows, raw["base_model"], device, rank)
    torch.manual_seed(42)
    head = WeightedPlane(q.size(1), args.width, args.score_width).to(device)
    # All arms start from the native pooled edit and the same zero-update plane head.
    with torch.no_grad():
        active = torch.arange(min(128, len(rows)), device=device)
        late, _, mask = packed.batch(active)
        replay = (late.float() * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        if not torch.allclose(replay, mean[active], atol=2e-5, rtol=1e-5):
            raise ValueError("Initial uniform edit pooling disagrees with the existing native means")
    del mean
    model = DistributedDataParallel(head, device_ids=[device.index]) if world > 1 else head
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=.01)
    steps = math.ceil(len(q) / args.batch_size)
    total = args.epochs * steps
    warm = int(.05 * total)

    def rate(i):
        if i < warm:
            return (i+1) / warm
        return .5 * (1 + math.cos(math.pi * (i-warm) / (total-warm)))

    lr = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    checkpoint = dest / "checkpoint.pt"
    history = []
    if checkpoint.is_file():
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        head.load_state_dict(saved["head"])
        optimizer.load_state_dict(saved["optimizer"])
        lr.load_state_dict(saved["schedule"])
        history = saved["history"]
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(len(history), args.epochs):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        order = torch.randperm(len(q), generator=torch.Generator().manual_seed(42 + epoch)).to(device)
        accumulated = q.new_zeros(())
        for a,b in tqdm(shards(len(q), args.batch_size), total=steps, desc=f"{args.arm} epoch {epoch+1}",
                        disable=rank != 0):
            ids = order[a:b]
            local = ids[rank::world]
            out = model(q[local], gallery.gallery[gallery.ref[local]], *packed.batch(local))
            loss = gallery.loss_sum(out, local, ids, "gallery", args.temperature)
            optimizer.zero_grad(set_to_none=True)
            (loss * (world / len(ids))).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            lr.step()
            accumulated += loss.detach()
        if world > 1:
            dist.all_reduce(accumulated)
        torch.cuda.synchronize(device)
        value = float(accumulated / len(q))
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite gallery loss at epoch {epoch+1}")
        history.append(dict(epoch=epoch+1, loss=value, seconds=time.perf_counter()-start))
        if rank == 0:
            save_tensor(checkpoint, dict(head=head.state_dict(), optimizer=optimizer.state_dict(),
                                         schedule=lr.state_dict(), history=history))
            write_json(dest / "history.json", history)
            print(history[-1], flush=True)
        synchronize()
    if rank == 0:
        plot_loss(history, dest / "loss.png")
        params = sum(p.numel() for p in head.parameters())
        write_json(dest / "timing.json", dict(train_queries=len(q), epochs=args.epochs, optimizer_steps=total,
                   train_seconds=sum(r["seconds"] for r in history), train_gallery=gallery.gallery_counts,
                   trainable_parameters=params, score_parameters=params-sum(p.numel() for p in head.plane.parameters()),
                   peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20))
        save_tensor(dest / "adapter.pt", dict(head={k: v.cpu() for k,v in head.state_dict().items()},
                    arm=args.arm, dataset=args.dataset, hidden=q.size(1), base_model=raw["base_model"],
                    width=args.width, score_width=args.score_width))


@torch.inference_mode()
def validate(args, run, rank, world, device):
    bench = load_split(args.data_root, args.dataset, "val")
    checkpoint = run / "train/math_token/adapter.pt"
    native = run.parent / "main/analysis/sr_lka/math-val-features/config.json"
    cfg = dict(dataset=args.dataset, run=run.name, mode="math_token", split="val", limit=0, protocol=PROTOCOL,
               arm=args.arm, batch_size=BATCH, head_batch=args.batch_size, scope_sha256=scope_signature(bench),
               val_features=digest_file(native), tokens=inputs(args, "val"), adapter_sha256=digest_file(checkpoint),
               source=package_sources(*SOURCES))
    with stage_directory(run / "eval/math_token/val/all", cfg, args.clean, rank) as dest:
        if (dest / "metrics.json").is_file():
            return
        q, _, images, meta = load_val_features(args.output_root, args.dataset, bench)
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if state["base_model"] != meta["gallery"]["base_model"] or (state["dataset"], state["arm"]) != (args.dataset, args.arm):
            raise ValueError("Model, dataset or token arm differs between training and validation")
        tokens = LayerTokens(args, bench, bench.queries, state["base_model"], device, rank)
        head = WeightedPlane(state["hidden"], state["width"], state["score_width"]).to(device).eval()
        head.load_state_dict(state["head"])
        # Each row has exactly one owner; collect query vectors in RAM and publish only ranks and small statistics.
        packed = torch.zeros((len(q), q.size(1) + 4), device=device)
        for a,b in tqdm(list(shards(len(q), args.batch_size, rank, world)), desc="Encode full validation",
                        disable=rank != 0):
            ref = torch.stack([images[row.reference] for row in bench.queries[a:b]]).to(device)
            values = tokens.batch(torch.arange(a, b, device=device))
            vec, stats = head(q[a:b].to(device), ref, *values, diagnostics=True)
            packed[a:b] = torch.cat((vec, stats), 1)
        if world > 1:
            dist.reduce(packed, dst=0)
        if rank == 0:
            vec, stats = packed.cpu().split((q.size(1), 4), 1)
            if not vec.isfinite().all() or not stats.isfinite().all() or vec.norm(dim=1).eq(0).any():
                raise ValueError("Missing validation vector or nonfinite token weights")
            records = rank_vectors(bench, vec, images)
            for a,b in shards(len(q), BATCH):
                write_json(shard_file(dest / "rankings", a, b, "json"), records[a:b])
            n = stats[:, 0]
            multi = n > 1
            pool = dict(empty=int((n == 0).sum()), single=int((n == 1).sum()), multiple=int(multi.sum()))
            for ix, name in enumerate(("effective_fraction", "total_variation_from_uniform", "largest_weight"), 1):
                pool[name + "_multiple_tokens"] = float(stats[multi, ix].mean()) if multi.any() else None
            write_json(dest / "pool_summary.json", pool)
            context = dict(dataset=args.dataset, split="val", partial=False, queries=len(q), protocol=PROTOCOL,
                           scope_sha256=cfg["scope_sha256"], method_label=f"Layer token pooling ({args.arm})")
            metrics = summarize(args.dataset, records)
            write_json(dest / "report_context.json", context)
            write_json(dest / "metrics.json", {**context, **metrics})
            print("Full validation", metrics["metrics"], pool, flush=True)


def compare(args):
    bench = load_split(args.data_root, args.dataset, "val")
    root = args.output_root / args.dataset
    expected = dict(dataset=args.dataset, split="val", partial=False, protocol=PROTOCOL,
                    scope_sha256=scope_signature(bench), queries=len(bench.queries))
    names = [name for name, _, _ in ENDPOINTS[args.dataset]]
    names.append(f"mean({','.join(names)})")
    metrics, hits, comparisons, readouts = {}, {}, {}, {}
    budget = None
    for arm in ARMS:
        run = root / run_name(args, arm)
        cfg = read_json(run / "train/math_token/config.json")
        cost = read_json(run / "train/math_token/timing.json")
        setting = {k: cfg[k] for k in ("width", "score_width", "global_batch", "epochs", "lr", "temperature",
                                        "limit", "world", "seed", "train_scope", "raw_cache", "source")}
        setting.update(parameters=cost["trainable_parameters"], optimizer_steps=cost["optimizer_steps"])
        if cfg["arm"] != arm or cfg["limit"] != args.limit or (budget is not None and setting != budget):
            raise ValueError(f"Mismatched token-pooling arm or budget: {run}")
        budget = setting
        dest = run / "eval/math_token/val/all"
        metrics[arm], hits[arm] = load_run(dest, bench, expected, run.name, "math_token")
        readouts[arm] = dict(pool=read_json(dest / "pool_summary.json"), timing=cost)
    for new, old in (("aligned","late"), ("aligned","shifted"), ("shifted","late")):
        result = paired_effect(bench.queries, hits[new]-hits[old], args.draws, names)
        for key in names:
            if not np.isclose(result[key]["delta_pp"], metrics[new][key]-metrics[old][key], atol=1e-8):
                raise ValueError(f"Paired difference disagrees with official metrics for {key}")
        comparisons[f"{new}_minus_{old}"] = result
        print(new, "minus", old, result[names[-1]], flush=True)
    folder = args.output_root / "two_layers_14_28/token_pool" / (f"first-{args.limit}" if args.limit else "all")
    write_json(folder / f"{args.dataset}.json", dict(**expected, draws=args.draws, sampling="reference", seed=42,
               budget=budget, metrics=metrics, comparisons=comparisons, readouts=readouts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--arm", choices=ARMS)
    action.add_argument("--compare", action="store_true")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--score-width", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0, help="Limit training only; validation uses the complete split")
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if (min(args.width, args.score_width, args.epochs) < 1 or args.limit < 0 or args.batch_size < 2 or args.draws < 2
            or not all(math.isfinite(x) and x > 0 for x in (args.lr, args.temperature))):
        parser.error("Invalid training or comparison settings")
    if args.compare:
        compare(args)
        return
    with distributed() as (rank, world, device):
        if args.batch_size % world:
            parser.error("The global batch must be divisible by world size")
        root = args.output_root / args.dataset
        run = root / run_name(args, args.arm)
        cache = root / "main/cache/sr_lka/layer-28/all"
        raw = read_json(cache / "config.json")
        bench = load_split(args.data_root, args.dataset, "train")
        if raw["kind"] != "sr_lka_raw" or raw["layer"] != 28:
            raise ValueError("Expected the complete frozen layer-28 training cache")
        cfg = dict(dataset=args.dataset, run=run.name, arm=args.arm, split="train", seed=42, width=args.width,
                   score_width=args.score_width, global_batch=args.batch_size, epochs=args.epochs, limit=args.limit,
                   world=world, lr=args.lr, temperature=args.temperature, train_scope=scope_signature(bench),
                   raw_cache=digest_file(cache / "config.json"), tokens=inputs(args, "train"), source=package_sources(*SOURCES))
        with stage_directory(run / "train/math_token", cfg, args.clean, rank) as dest:
            if not (dest / "adapter.pt").is_file():
                train(args, dest, bench, cache, raw, rank, world, device)
        validate(args, run, rank, world, device)


if __name__ == "__main__":
    main()
