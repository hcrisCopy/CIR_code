"""Fit a global or merger-mean visual readout on a trained two-layer SR-LKA query head."""

import hashlib
import inspect
import math
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import scope_signature
from model import CIRModel
from runtime import (arguments, digest_file, distributed, experiment_dir, inputs_signature, model_signature,
                     read_json, save_tensor, stage_directory, synchronize, write_json)
from sr_lka.experiments.vision_view import FILE_ROWS, pool_views
from sr_lka.features import load_tensor, training_features
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.model import WeightedPlane
from sr_lka.train import plot_loss
from sr_lka.vision_retrieval import VisualHead


ROOT = Path(__file__).parent


def merger_features(args, bench, names, signature, inputs, rank, world, device):
    """Read verified training shards or extract them in fixed, rank-independent image order."""
    cfg = dict(dataset=bench.dataset, split="train", scope=scope_signature(bench), base_model=signature,
               inputs=inputs, readout=hashlib.sha256(inspect.getsource(pool_views).encode()).hexdigest(),
               batch_size=args.merger_batch_size, model_source=digest_file(ROOT.parent / "model.py"),
               file_rows=FILE_ROWS)
    archive = args.output_root / "_checks/upgrade_vision" / args.dataset / "features/train"
    scope = f"first-{args.limit}" if args.limit else "all"
    cache = args.output_root / args.dataset / "cache/sr_lka/vision_retrieval/train" / scope
    if not args.limit and (archive / "config.json").is_file() and read_json(archive / "config.json") == cfg:
        cache = archive
    with stage_directory(cache, cfg, False, rank):
        model = None
        for a, b in tqdm(shards(len(names), FILE_ROWS, rank, world), desc="Cache train visual means", disable=rank != 0):
            path = shard_file(cache / "images", a, b, "pt")
            if path.exists():
                continue
            if cache == archive:
                raise ValueError(f"The experiment visual archive is incomplete: {path}")
            if model is None:
                model = CIRModel(args.model_path).to(device).eval()
            means = []
            for start, end in shards(b-a, args.merger_batch_size):
                paths = [bench.image_paths[name] for name in names[a+start:a+end]]
                mean, _ = pool_views(model, paths)
                means.append(mean)
            save_tensor(path, dict(ids=names[a:b], mean=torch.cat(means)))
        del model
        synchronize()
        pieces = []
        for a, b in shards(len(names), FILE_ROWS):
            shard = load_tensor(shard_file(cache / "images", a, b, "pt"))
            mean = shard["mean"]
            if (shard["ids"] != names[a:b] or mean.shape != (b-a, 2048) or mean.dtype != torch.float32
                    or not mean.isfinite().all()):
                raise ValueError(f"Training merger features changed at rows {a}:{b}")
            pieces.append(mean.clone())
    return F.normalize(torch.cat(pieces).to(device), dim=1)


@torch.no_grad()
def prepare(args, complete, bench, global_head, inputs, signature, rank, world, device):
    names, feat = training_features(args, bench, inputs, signature, rank, world, device)
    obj = GalleryObjective(complete, bench.queries, names, F.normalize(feat.images, dim=1))
    edits, queries = [], []
    for rows in torch.arange(len(bench.queries), device=device).split(128):
        ref, q0 = obj.gallery[obj.ref[rows]], feat.query[rows]
        edit = global_head.pool_edit(q0, ref, *feat.batch(rows))
        queries.append(F.normalize(global_head.plane(q0, ref, edit), dim=1))
        edits.append(edit)
    del feat
    visual = obj.gallery if args.view == "llm_global" else merger_features(
        args, bench, names, signature, inputs, rank, world, device)
    return obj, torch.cat(queries), torch.cat(edits), visual


def fit(args, model, dest, obj, queries, edits, visual, rank, world):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    steps = math.ceil(len(queries) / args.global_batch)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps * args.epochs)
    checkpoint = dest / "checkpoint.pt"
    history = []
    if checkpoint.is_file():
        state = load_tensor(checkpoint)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        history = state["history"]
    for epoch in range(len(history), args.epochs):
        order = torch.randperm(len(queries), generator=torch.Generator().manual_seed(42 + epoch))
        total = visual.new_zeros(())
        for rows in tqdm(order.split(args.global_batch), desc=f"Visual retrieval epoch {epoch+1}", disable=rank != 0):
            ids = rows[rank::world].to(visual.device)
            table = model.visual(visual)
            local = model.compose(edits[ids], table[obj.ref[ids]]) @ table.T
            scores = queries[ids] @ obj.gallery.T + args.weight * local
            loss = obj.loss_from_scores(scores, ids, args.temperature)
            opt.zero_grad(set_to_none=True)
            (loss / len(rows)).backward()
            if world > 1:
                for param in model.parameters():
                    dist.all_reduce(param.grad)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            total += loss.detach()
        if world > 1:
            dist.all_reduce(total)
        history.append(dict(epoch=epoch + 1, loss=float(total / len(queries))))
        if rank == 0:
            print(history[-1], flush=True)
            save_tensor(checkpoint, dict(model=model.state_dict(), optimizer=opt.state_dict(),
                                         scheduler=schedule.state_dict(), history=history))
        synchronize()
    return history


def measured(args, old_sha, signature, train_scope, inputs):
    root = args.output_root / "_checks/upgrade_vision" / args.dataset
    cfg = read_json(root / "evaluation/config.json")
    train = read_json(root / "features/train/config.json")
    expected = dict(adapter=old_sha, rank=args.rank, weight=args.weight, epochs=args.epochs,
                    batch=args.global_batch, temperature=args.temperature, lr=args.lr, seed=42,
                    source=digest_file(ROOT / "experiments/vision_view.py"),
                    replay=digest_file(ROOT / "experiments/replay.py"))
    if (any(cfg.get(k) != v for k, v in expected.items()) or train["base_model"] != signature
            or train["scope"] != train_scope or train["inputs"] != inputs or train["split"] != "train"
            or train["dataset"] != args.dataset or train["batch_size"] != args.merger_batch_size
            or cfg["cache"]["train"] != digest_file(root / "features/train/config.json")):
        raise ValueError("The experiment checkpoint settings or training scope do not match")
    fitted = load_tensor(root / "evaluation" / args.view / "checkpoint.pt")
    if [row["epoch"] for row in fitted["history"]] != list(range(1, args.epochs + 1)):
        raise ValueError("Expected a completed visual-head training run")
    return fitted


def train(args, dest, rank, world, device):
    complete = load_split(args.data_root, args.dataset, "train", show_progress=rank == 0)
    bench = load_split(args.data_root, args.dataset, "train", args.limit, False) if args.limit else complete
    stage = args.output_root / args.dataset / args.global_run / "train/sr_lka"
    original = stage / "adapter.pt"
    metadata = [model_signature(args.model_path), inputs_signature(args, bench), digest_file(original)] if rank == 0 else [None]*3
    if world > 1:
        dist.broadcast_object_list(metadata, src=0, device=device)
    signature, inputs, old_sha = metadata
    ckpt = load_tensor(original)
    old_cfg = read_json(stage / "config.json")
    base = ckpt["model_args"]
    full_scope = scope_signature(complete)
    if (ckpt["dataset"] != args.dataset or ckpt["base_model"] != signature or base["architecture"] != "aligned_tokens"
            or base["layer"] != 14 or old_cfg["train_scope"] != full_scope
            or old_cfg.get("selected_scope", full_scope) != full_scope):
        raise ValueError("Expected a complete two-layer SR-LKA checkpoint on the same backbone and training split")
    model_args = dict(mode="sr_lka", architecture="vision_retrieval", layer=14, view=args.view, weight=args.weight,
                      rank=args.rank, dim=base["dim"], score_width=base["score_width"])
    cfg = dict(dataset=args.dataset, base_model=signature, train_scope=full_scope, selected_scope=scope_signature(bench),
               inputs=inputs, old_head=old_sha, model_args=model_args, seed=42, epochs=args.epochs,
               lr=args.lr, temperature=args.temperature, global_batch=args.global_batch, cache_batch=args.cache_batch_size,
               merger_batch=args.merger_batch_size,
               source={s: digest_file(ROOT / s) for s in ("train_vision_retrieval.py", "vision_retrieval.py",
                       "encoder.py", "features.py", "gallery_objective.py", "experiments/vision_view.py")})
    with stage_directory(dest, cfg, args.clean, rank):
        if (dest / "adapter.pt").is_file():
            return
        torch.manual_seed(42)
        visual_head = VisualHead(2048, args.rank).to(device)
        if args.from_experiment:
            fitted = measured(args, old_sha, signature, full_scope, inputs)
            visual_head.load_state_dict(fitted["model"], strict=True)
            history = fitted["history"]
        else:
            global_head = WeightedPlane(2048, base["dim"], base["score_width"]).to(device).eval()
            global_head.load_state_dict(ckpt["weights"]["adapter"], strict=True)
            arrays = prepare(args, complete, bench, global_head, inputs, signature, rank, world, device)
            history = fit(args, visual_head, dest, *arrays, rank, world)
        if rank == 0:
            write_json(dest / "history.json", history)
            plot_loss(history, dest / "loss.png")
            weights = dict(global_head=ckpt["weights"]["adapter"],
                           visual_head={k: v.detach().cpu() for k, v in visual_head.state_dict().items()})
            save_tensor(dest / "adapter.pt", dict(dataset=args.dataset, base_model=signature, model_args=model_args,
                                                  weights=weights))
            print(f"Saved visual retrieval head: {dest / 'adapter.pt'}", flush=True)


def main():
    parser = arguments(__doc__)
    parser.set_defaults(run="sr_lka_vision")
    parser.add_argument("--global-run", default="sr_lka_tokens")
    parser.add_argument("--view", choices=("merger_mean", "llm_global"), default="merger_mean")
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--weight", type=float, default=.25)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--global-batch", type=int, default=256)
    parser.add_argument("--cache-batch-size", type=int, default=4)
    parser.add_argument("--merger-batch-size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--from-experiment", action="store_true", help="Use the completed train-only visual-head fit.")
    args = parser.parse_args()
    if (min(args.rank, args.global_batch, args.cache_batch_size, args.merger_batch_size, args.epochs) < 1
            or not all(math.isfinite(x) and x > 0 for x in (args.weight, args.temperature, args.lr))
            or args.from_experiment and args.limit):
        parser.error("Expected positive size, weight and optimizer settings and full scope for packaging")
    if args.global_run in {"", ".", ".."} or Path(args.global_run).name != args.global_run or args.global_run == args.run:
        parser.error("The source global run and destination must be separate run directory names")
    dest = experiment_dir(args) / "train/sr_lka"
    with distributed() as (rank, world, device):
        train(args, dest, rank, world, device)


if __name__ == "__main__":
    main()
