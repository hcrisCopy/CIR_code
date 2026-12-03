"""Measure what the frozen Qwen visual merger contributes beyond its LLM image embedding."""

import argparse
import hashlib
import inspect
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, scope_signature
from model import CIRModel
from runtime import digest_file, inputs_signature, model_signature, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.gallery_metric import deltas, paired_cutoffs
from sr_lka.experiments.replay import load_replay, score_replay
from sr_lka.features import image_names, load_tensor
from sr_lka.train import plot_loss


FILE_ROWS = 64
ARMS = ("llm_global", "merger_mean", "merger_regions")


@torch.no_grad()
def pool_views(model, paths):
    inputs, _ = model._inputs(paths, None)
    # Qwen3VLModel.get_image_features runs only the visual encoder and its merger.
    patches, _ = model.backbone.get_image_features(inputs.pixel_values, inputs.image_grid_thw)
    merge = model.backbone.visual.spatial_merge_size
    means, regions = [], []
    for patch, (t, h, w) in zip(patches, inputs.image_grid_thw.tolist(), strict=True):
        if t != 1 or h % merge or w % merge or patch.shape != (h * w // merge**2, 2048):
            raise ValueError(f"Unexpected merged image grid {(t, h, w)} or tokens {patch.shape}")
        patch = patch.float()
        means.append(patch.mean(0))
        grid = patch.reshape(h // merge, w // merge, 2048).permute(2, 0, 1)
        quadrants = F.adaptive_avg_pool2d(grid, (2, 2)).flatten(1).T
        regions.append(quadrants.to(torch.bfloat16))
    return torch.stack(means).cpu(), torch.stack(regions).cpu()


def cache_views(args, destination, split, signature, device):
    bench = load_split(args.data_root, args.dataset, split, show_progress=False)
    names = image_names(bench.queries) if split == "train" else list(bench.image_paths)
    impl = hashlib.sha256(inspect.getsource(pool_views).encode()).hexdigest()
    config = dict(dataset=bench.dataset, split=split, scope=scope_signature(bench), base_model=signature,
                  inputs=inputs_signature(args, bench), readout=impl, batch_size=args.cache_batch_size,
                  model_source=digest_file(Path(__file__).resolve().parents[2] / "model.py"), file_rows=FILE_ROWS)
    directory = destination / "features" / split
    model = None
    with stage_directory(directory, config, False, 0):
        for a, b in tqdm(list(shards(len(names), FILE_ROWS)), desc=f"Visual merger {split} ({len(names)} images)"):
            path = shard_file(directory / "images", a, b, "pt")
            if path.exists():
                continue
            if model is None:
                model = CIRModel(args.model_path, mode="base").to(device).eval()
            means, regions = [], []
            for l, r in shards(b - a, args.cache_batch_size):
                paths = [bench.image_paths[name] for name in names[a+l:a+r]]
                mean, region = pool_views(model, paths)
                means.append(mean)
                regions.append(region)
            save_tensor(path, dict(ids=names[a:b], mean=torch.cat(means), regions=torch.cat(regions)))
    return directory


def load_views(directory, replay):
    means, quadrants = [], []
    for a, b in shards(len(replay.names), FILE_ROWS):
        item = load_tensor(shard_file(directory / "images", a, b, "pt"))
        mean, regions = item["mean"], item["regions"]
        if (item["ids"] != replay.names[a:b] or mean.shape != (b-a, 2048) or regions.shape != (b-a, 4, 2048)
                or mean.dtype != torch.float32 or regions.dtype != torch.bfloat16
                or not mean.isfinite().all() or not regions.isfinite().all()):
            raise ValueError(f"Visual merger shard disagrees with the {replay.bench.split} gallery at row {a}")
        means.append(mean)
        quadrants.append(regions)
    device = replay.queries.device
    return (F.normalize(torch.cat(means).to(device), dim=-1).unsqueeze(1),
            F.normalize(torch.cat(quadrants).to(device, dtype=torch.float32), dim=-1))


class ViewHead(nn.Module):
    """Use the edit to choose reference content and score compatible candidate regions."""

    def __init__(self, hidden, rank, region_temperature):
        super().__init__()
        self.image = nn.Linear(hidden, rank, bias=False)
        self.edit = nn.Linear(hidden, rank, bias=False)
        self.gate = nn.Linear(2 * rank, rank)
        self.region_temperature = region_temperature

    def score(self, edit, refs, table):
        language = F.normalize(self.edit(F.normalize(edit, dim=1)), dim=1)
        source = table[refs]
        weights = ((source * language[:, None]).sum(-1) / self.region_temperature).softmax(dim=1)
        reference = (weights.unsqueeze(-1) * source).sum(1)
        keep = self.gate(torch.cat((language, reference), dim=1)).sigmoid()
        composed = F.normalize(language + keep * reference, dim=1)
        n, regions, width = table.shape
        affinity = (composed @ table.reshape(-1, width).T).reshape(len(composed), n, regions)
        if regions == 1:
            return affinity.squeeze(-1)
        return self.region_temperature * ((affinity / self.region_temperature).logsumexp(-1) - math.log(regions))

    def encode(self, images):
        return F.normalize(self.image(images), dim=-1)


def fit(args, train, views, dest):
    torch.manual_seed(42)
    head = ViewHead(2048, args.rank, args.region_temperature).to(views.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=.01)
    steps = math.ceil(len(train.queries) / args.batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * steps)
    checkpoint = dest / "checkpoint.pt"
    history = []
    if checkpoint.is_file():
        state = load_tensor(checkpoint)
        head.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history = state["history"]
    for epoch in range(len(history), args.epochs):
        start = time.perf_counter()
        order = torch.randperm(len(train.queries), generator=torch.Generator().manual_seed(42 + epoch))
        total = views.new_zeros(())
        for rows in tqdm(order.split(args.batch_size), desc=f"{dest.name} epoch {epoch + 1}", leave=False):
            rows = rows.to(views.device)
            correction = head.score(train.edit[rows], train.refs[rows], head.encode(views))
            scores = train.queries[rows] @ train.images.T + args.weight * correction
            loss = train.objective.loss_from_scores(scores, rows, args.temperature) / len(rows)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            total += len(rows) * loss.detach()
        value = float(total / len(order))
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite visual head training loss")
        history.append(dict(epoch=epoch + 1, loss=value, seconds=time.perf_counter() - start))
        save_tensor(checkpoint, dict(model=head.state_dict(), optimizer=optimizer.state_dict(),
                                     scheduler=scheduler.state_dict(), history=history))
        print(dest.name, history[-1], flush=True)
    write_json(dest / "history.json", history)
    plot_loss(history, dest / "loss.png")
    return head.eval(), history


def run(args):
    device = torch.device("cuda:0")
    signature = model_signature(args.model_path)
    destination = args.runs / "_checks/upgrade_vision" / args.dataset
    stage = args.runs / args.dataset / "sr_lka_tokens"
    train_cfg = read_json(stage / "train/sr_lka/config.json")
    if signature != train_cfg["base_model"]:
        raise ValueError("The frozen visual model differs from the SR-LKA checkpoint")
    directories = {s: cache_views(args, destination, s, signature, device) for s in ("train", "val")}
    if args.cache_only:
        return
    official = read_json(stage / "eval/sr_lka/val/all/metrics.json")
    cfg = dict(seed=42, rank=args.rank, weight=args.weight, temperature=args.temperature,
               region_temperature=args.region_temperature, epochs=args.epochs, batch=args.batch_size, lr=args.lr,
               adapter=digest_file(stage / "train/sr_lka/adapter.pt"), protocol=PROTOCOL,
               cache={s: digest_file(p / "config.json") for s, p in directories.items()},
               source=digest_file(Path(__file__)), replay=digest_file(Path(__file__).with_name("replay.py")))
    with stage_directory(destination / "evaluation", cfg, args.clean, 0) as dest:
        if (dest / "summary.json").is_file():
            print(read_json(dest / "summary.json"), flush=True)
            return
        train, val = (load_replay(args.dataset, s, args.runs, args.data_root, device) for s in ("train", "val"))
        if (official["partial"] or official["queries"] != len(val.queries)
                or official["scope_sha256"] != scope_signature(val.bench) or official["protocol"] != PROTOCOL):
            raise ValueError("Official results cover a different validation scope")
        old = []
        baseline = score_replay(val, lambda rows: val.queries[rows] @ val.images.T, records=old)
        summary = dict(baseline=baseline, official=official["metrics"], scope=scope_signature(val.bench),
                       replay_minus_official=deltas(baseline["metrics"], official["metrics"]), variants={})
        write_json(dest / "baseline_ranks.json", old)
        all_train = (train.images[:, None], *load_views(directories["train"], train))
        all_val = (val.images[:, None], *load_views(directories["val"], val))
        for name, training, validation in zip(ARMS, all_train, all_val, strict=True):
            directory = dest / name
            result_file = directory / "results.json"
            if not result_file.exists():
                head, history = fit(args, train, training, directory)
                with torch.no_grad():
                    candidates = head.encode(validation)

                    def scores(rows):
                        local = head.score(val.edit[rows], val.refs[rows], candidates)
                        return val.queries[rows] @ val.images.T + args.weight * local

                    ranks = []
                    stats = score_replay(val, scores, records=ranks)
                write_json(directory / "ranks.json", ranks)
                write_json(result_file, dict(validation=stats, delta=deltas(stats["metrics"], baseline["metrics"]),
                                             changes=paired_cutoffs(args.dataset, old, ranks),
                                             train_seconds=sum(row["seconds"] for row in history),
                                             parameters=sum(p.numel() for p in head.parameters())))
            summary["variants"][name] = read_json(result_file)
            print(name, summary["variants"][name]["validation"]["metrics"], flush=True)
        write_json(dest / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--weight", type=float, default=.25)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--region-temperature", type=float, default=.12)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--cache-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--clean", action="store_true", help="Rebuild the head experiments, retaining visual features.")
    args = parser.parse_args()
    if min(args.rank, args.batch_size, args.cache_batch_size, args.temperature,
           args.region_temperature, args.weight, args.epochs, args.lr) <= 0:
        parser.error("Sizes, temperatures, score weight, epochs and learning rate must be positive")
    run(args)
