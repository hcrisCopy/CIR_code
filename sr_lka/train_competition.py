"""Train the pooled edit-plane head with global CE and a static conditional candidate CE.

The added term is -log p(target | target or panel). It gives extra weight to
competition inside a chosen panel; ordinary full-gallery CE already includes
the panel candidates in its single global denominator. Unannotated competitors
can still satisfy an edit. Match panel sizes and duplicate filters in the random arm.
"""

import argparse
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
from sr_lka.train_math_head import RetrievalHead, plot_loss, training_examples, validate


@torch.no_grad()
def make_panels(data, policy, width, duplicate_cos):
    gallery, device = data.gallery, data.gallery.device
    width = min(width, len(gallery))
    result = torch.full((len(data.target), width), -1, dtype=torch.long)
    rng = torch.Generator(device=device).manual_seed(42)
    before_duplicate_filter = 0
    cosine_sum = 0.
    for a, b in tqdm(list(shards(len(result), 128)), desc=f"Build {policy} train panels"):
        target = data.target[a:b]
        blocked = data.blocked[a:b]
        eligible = data.allowed[data.category[a:b]]
        row, col = blocked.ge(0).nonzero(as_tuple=True)
        eligible[row, blocked[row, col]] = False
        eligible.scatter_(1, target[:, None], False)
        ref_cos = gallery[data.ref[a:b]] @ gallery.T
        # A stable descending sort gives equal reference cosines the fixed cache-ID order.
        closest = torch.argsort(ref_cos.masked_fill(~eligible, -torch.inf), dim=1,
                                descending=True, stable=True)[:, :width]
        close_valid = eligible.gather(1, closest)
        before_duplicate_filter += int(close_valid.sum())
        different = (gallery[target] @ gallery.T) < duplicate_cos
        close_valid = close_valid & different.gather(1, closest)
        if policy == "visual":
            ids, valid = closest, close_valid
        else:
            # Uniform sample without replacement from the same eligible gallery. The
            # cardinality is determined by the actual post-filter visual panel per query.
            uniform = torch.rand(eligible.shape, device=device, generator=rng)
            ids = uniform.masked_fill(~(eligible & different), -torch.inf).topk(width, dim=1).indices
            valid = torch.arange(width, device=device)[None] < close_valid.sum(1, keepdim=True)
            if not (eligible & different).gather(1, ids)[valid].all():
                raise ValueError("Insufficient eligible random candidates for matched count")
        cosine_sum += ref_cos.gather(1, ids)[valid].double().sum().item()
        result[a:b] = ids.masked_fill(~valid, -1).cpu()
    counts = result.ge(0).sum(1)
    pairs = int(counts.sum())
    return result, dict(queries=len(counts), candidate_pairs=pairs, queries_with_panel=int(counts.gt(0).sum()),
                        filtered_near_duplicates=before_duplicate_filter - pairs,
                        mean_candidates=float(counts.double().mean()), counts_sha256=_count_hash(counts),
                        mean_reference_candidate_cosine=cosine_sum / pairs if pairs else None)


def _count_hash(counts):
    import hashlib
    return hashlib.sha256(counts.numpy().astype("<i8", copy=False).tobytes()).hexdigest()


def local_ce_sum(encoded, target, candidates, gallery, temperature):
    # Each target appears exactly once; padding contributes no probability mass.
    scores = (encoded[:, None, :] * gallery[candidates.clamp_min(0)]).sum(-1)
    positive = (encoded * gallery[target]).sum(-1, keepdim=True)
    logits = torch.cat((positive, scores.masked_fill(candidates.lt(0), -torch.inf)), dim=1) / temperature
    labels = torch.zeros(len(encoded), device=encoded.device, dtype=torch.long)
    return F.cross_entropy(logits, labels, reduction="sum")


def train(args, path, bench, cache, identity, rank, world, device):
    q, text, data = training_examples(args, bench, cache, identity, rank, device)
    if len(data.target) < args.batch_size:
        raise ValueError("Need at least one full global batch of training queries")
    panel_file = path / "candidates.pt"
    if rank == 0 and not panel_file.is_file():
        ids, summary = make_panels(data, args.panel, args.panel_size, args.duplicate_cos)
        write_json(path / "panel_summary.json", summary)
        save_tensor(panel_file, ids)
    synchronize()
    panels = torch.load(panel_file, map_location=device, weights_only=True)
    torch.manual_seed(42)
    head = RetrievalHead(identity["hidden_size"], args.width, args.structure).to(device)
    model = DistributedDataParallel(head, device_ids=[device.index]) if world > 1 else head
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=.01)
    steps = math.ceil(len(q) / args.batch_size)
    total, warm = steps * args.epochs, int(.05 * steps * args.epochs)

    def rate(i):
        if i < warm:
            return (i + 1) / warm
        return .5 * (1 + math.cos(math.pi * (i - warm) / (total - warm)))

    schedule = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    ckpt, history = path / "checkpoint.pt", []
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        head.load_state_dict(state["head"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        history = state["history"]
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(len(history), args.epochs):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        sums = torch.zeros(2, device=device)
        order = torch.randperm(len(q), generator=torch.Generator().manual_seed(42 + epoch)).to(device)
        for a, b in tqdm(shards(len(q), args.batch_size), total=steps, desc=f"Train {epoch+1}/{args.epochs}",
                         disable=rank != 0):
            batch = order[a:b]
            local = batch[rank::world]
            encoded = model(q[local], data.gallery[data.ref[local]], text[local])
            global_ce = data.loss_sum(encoded, local, batch, "gallery", args.temperature)
            local_ce = local_ce_sum(encoded, data.target[local], panels[local], data.gallery, args.temperature)
            loss = (global_ce + args.local_weight * local_ce) * (world / len(batch))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            sums += torch.stack((global_ce.detach(), local_ce.detach()))
        if world > 1:
            dist.all_reduce(sums)
        if not sums.isfinite().all():
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch+1}")
        full, panel = (sums / len(order)).tolist()
        torch.cuda.synchronize(device)
        history.append(dict(epoch=epoch+1, loss=full+args.local_weight*panel, gallery_ce=full,
                            panel_ce=panel, seconds=time.perf_counter()-start))
        if rank == 0:
            print(history[-1], flush=True)
            write_json(path / "history.json", history)
            save_tensor(ckpt, dict(head=head.state_dict(), optimizer=opt.state_dict(),
                                   schedule=schedule.state_dict(), history=history))
        synchronize()
    if rank == 0:
        plot_loss(history, path / "loss.png")
        write_json(path / "timing.json", dict(train_queries=len(q), epochs=args.epochs, optimizer_steps=total,
                   train_seconds=sum(item["seconds"] for item in history), train_gallery=data.gallery_counts,
                   peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
                   trainable_parameters=sum(p.numel() for p in head.parameters())))
        save_tensor(path / "adapter.pt", dict(head={k: v.cpu() for k, v in head.state_dict().items()},
                    hidden=identity["hidden_size"], structure=args.structure, width=args.width, dataset=args.dataset,
                    base_model=identity["base_model"], layer=28))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["fashioniq", "cirr"], required=True)
    parser.add_argument("--panel", choices=["visual", "random"], required=True)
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
    parser.add_argument("--limit", type=int, default=0, help="Training query limit; validation always uses all queries.")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    args.run = args.run or f"math_competition_{args.panel}"
    args.structure, args.objective = "plane", f"gallery + {args.panel} conditional CE"
    if (args.run in {".", ".."} or Path(args.run).name != args.run or args.batch_size < 2 or args.limit < 0
            or min(args.panel_size, args.epochs, args.width) < 1 or not 0 <= args.duplicate_cos <= 1
            or not all(math.isfinite(x) and x > 0 for x in (args.local_weight, args.lr, args.temperature))):
        parser.error("Invalid run, training size or objective parameters")
    with distributed() as (rank, world, device):
        if args.batch_size % world:
            parser.error("Global batch must be divisible by number of GPUs")
        root = args.output_root / args.dataset
        run_dir = root / args.run
        bench = load_split(args.data_root, args.dataset, "train")
        cache = root / "main/cache/sr_lka/layer-28/all"
        identity = read_json(cache / "config.json")
        if identity["kind"] != "sr_lka_raw" or identity["layer"] != 28:
            raise ValueError("Expected the frozen full layer-28 training cache")
        config = {k: v for k,v in vars(args).items() if k not in {"data_root", "output_root", "clean"}}
        config.update(seed=42, split="train", world=world, train_scope=scope_signature(bench),
                      raw_train_cache=digest_file(cache / "config.json"),
                      source=package_sources("train_competition.py", "train_math_head.py", "edit_plane.py",
                                             "gallery_objective.py", "mining.py", "probe_readout.py", "probe_geometry.py"))
        path = run_dir / "train/math_head"
        with stage_directory(path, config, args.clean, rank):
            if not (path / "adapter.pt").is_file():
                train(args, path, bench, cache, identity, rank, world, device)
        validate(args, root, run_dir, rank, world, device)


if __name__ == "__main__":
    main()
