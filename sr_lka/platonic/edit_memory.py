"""Transfer observed training edits to a new reference through a query-to-query memory."""

import argparse
from dataclasses import replace
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from metrics import PROTOCOL, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.experiments.replay import score_replay
from sr_lka.experiments.token_evidence import candidate_lists
from sr_lka.features import load_tensor
from sr_lka.platonic.local_match import SampledObjective
from sr_lka.platonic.transfer import dino_cache, load_dino, load_native, native_stage, whiten
from sr_lka.train import plot_loss
from sr_lka.train_dual_view import fit_phase


def coordinates(native, dino, bases, count=None):
    def project(name, rows):
        center, axes = bases[name]
        return F.normalize((rows - center.to(rows)) @ axes.to(rows), dim=1)

    images = torch.cat((project("qwen", native.replay.images), project("dino", dino)), 1) / math.sqrt(2)
    refs = native.replay.refs[:count]
    keys = torch.cat((math.sqrt(.45) * project("words", native.text[:count]),
                      math.sqrt(.40) * project("composition", native.replay.queries[:count]),
                      math.sqrt(.15) * images[refs]), dim=1)
    return keys, images


@torch.no_grad()
def build_bank(native, dino, args, path):
    replay = native.replay
    if replay.bench.split != "train":
        raise ValueError("An edit memory must be built from the training split")
    count = min(args.train_limit or len(replay.refs), len(replay.refs))
    refs, targets = replay.refs[:count], replay.objective.target[:count]
    image_rows = torch.cat((refs, targets)).unique()
    sources = dict(qwen=replay.images[image_rows], dino=dino[image_rows],
                   words=native.text[:count], composition=replay.queries[:count])
    bases = {k: tuple(x.cpu() for x in whiten(v, args.width)) for k, v in sources.items()}
    keys, images = coordinates(native, dino, bases, count)
    seen, keep = set(), []
    for i, query in enumerate(replay.bench.queries[:count]):
        signature = (query.reference, query.target, " ".join(query.caption.casefold().split()))
        if signature not in seen:
            keep.append(i)
            seen.add(signature)
    save_tensor(path, dict(bases=bases, keys=keys[keep].cpu(), images=images.cpu(),
                           refs=refs[keep].cpu(), targets=targets[keep].cpu(), names=replay.names,
                           train_scope=scope_signature(replay.bench), fit_queries=count))


@torch.no_grad()
def neighbors(keys, ref_ids, memory, k, targets=None):
    # During fitting even the labeled image cannot appear at either end of a retrieved edit.
    found = []
    for rows in tqdm(torch.arange(len(keys), device=keys.device).split(256), desc="Find analogous training edits"):
        affinities = keys[rows] @ memory["keys"].T
        blocked = ((ref_ids[rows, None] == memory["refs"]) | (ref_ids[rows, None] == memory["targets"]))
        if targets is not None:
            blocked |= ((targets[rows, None] == memory["targets"]) | (targets[rows, None] == memory["refs"]))
        values, ids = affinities.masked_fill(blocked, -torch.inf).topk(k, dim=1)
        if not values.isfinite().all():
            raise ValueError("Not enough distinct eligible training edits for the requested neighbor count")
        found.append(ids)
    return torch.cat(found)


class EditMemory(nn.Module):
    """A local kernel on observed edit keys, with one transported visual prototype per neighbor."""

    def __init__(self, dim, metric_dim):
        super().__init__()
        self.metric = nn.Linear(dim, metric_dim, bias=False)
        nn.init.orthogonal_(self.metric.weight)
        self.translation = nn.Parameter(torch.zeros(()))
        self.log_strength = nn.Parameter(torch.tensor(-1.))

    @property
    def strength(self):
        return .05 + .95 * self.log_strength.sigmoid()

    def distribution(self, query, reference, ids, memory, key_temperature):
        # Tip-Adapter uses image keys and one-hot class values. Here each stored key
        # is a reference + instruction, and its value is an observed visual transition.
        example = memory["keys"][ids]
        frozen = (query[:, None] * example).sum(-1)
        learned = (F.normalize(self.metric(query), dim=-1)[:, None] *
                   F.normalize(self.metric(example), dim=-1)).sum(-1)
        targets = memory["targets"][ids]
        repeats = (targets[:, :, None] == targets[:, None, :]).sum(-1)
        log_weights = F.log_softmax((.65 * frozen + .35 * learned) / key_temperature - repeats.float().log(), dim=1)
        source = memory["images"][memory["refs"][ids]]
        destination = memory["images"][targets]
        # Interpolate between the neighbor's absolute target and applying its shift to the new reference.
        predicted = destination + self.translation.sigmoid() * (reference[:, None] - source)
        return log_weights, F.normalize(predicted, dim=-1)

    def adjustment(self, distribution, gallery, bandwidth):
        log_weights, predicted = distribution
        # A spherical kernel mixture preserves multiple plausible target images.
        cosine = predicted @ gallery.transpose(-1, -2)
        density = bandwidth * torch.logsumexp(log_weights[:, :, None] + cosine / bandwidth, dim=1)
        return self.strength * density


def save_mining(args, native, keys, memory, output):
    replay = native.replay
    ids = neighbors(keys, replay.refs[:len(keys)], memory, args.neighbors, replay.objective.target[:len(keys)])
    native_query = torch.cat((native.base_query[:len(keys)], native.location[:len(keys)]), dim=1)
    gallery = torch.cat((native.base_gallery, native.coords), dim=1)
    candidates, fixed = candidate_lists(replace(replay, queries=native_query, images=gallery), args.hard, args.uniform)
    save_tensor(output, dict(ids=ids.cpu(), candidates=candidates.cpu(), fixed=fixed.cpu()))


def train(args, head, native, dino, memory, folder, rank, world):
    count = memory["fit_queries"]
    keys, images = coordinates(native, dino, memory["bases"], count)
    refs = native.replay.refs[:count]
    path = folder / "training_neighbors.pt"
    if rank == 0 and not path.exists():
        save_mining(args, native, keys, memory, path)
    synchronize()
    mined = {k: v.to(keys.device) for k, v in load_tensor(path).items()}

    def scores(rows):
        local = head.distribution(keys[rows], images[refs[rows]], mined["ids"][rows], memory, args.key_temperature)
        return mined["fixed"][rows] + head.adjustment(local, images[mined["candidates"][rows]], args.bandwidth)

    history = fit_phase(head, scores, SampledObjective(refs), args, folder, "view", rank, world)
    if rank == 0:
        plot_loss(history, folder / "loss.png")
        write_json(folder / "history.json", history)
        save_tensor(folder / "head.pt", {k: v.detach().cpu() for k, v in head.state_dict().items()})


@torch.inference_mode()
def validation(args, head, native, dino, memory, folder):
    keys, images = coordinates(native, dino, memory["bases"])
    replay = native.replay
    by_name = {n: i for i, n in enumerate(memory["names"])}
    known_refs = torch.tensor([by_name.get(q.reference, -1) for q in replay.bench.queries], device=keys.device)
    ids = neighbors(keys, known_refs, memory, args.neighbors)

    def scores(rows):
        local = head.distribution(keys[rows], images[replay.refs[rows]], ids[rows], memory, args.key_temperature)
        total = native.scores(rows)
        for start in range(0, len(images), args.gallery_chunk):
            end = min(start + args.gallery_chunk, len(images))
            total[:, start:end] += head.adjustment(local, images[start:end], args.bandwidth)
        return total

    ranks = {}
    for name, score in (("native", native.scores), ("edit_memory", scores)):
        path = folder / f"ranks_{name}.json"
        if path.exists():
            ranks[name] = read_json(path)
        else:
            ranks[name] = []
            score_replay(replay, score, records=ranks[name])
            write_json(path, ranks[name])
    result = summarize(args.dataset, ranks["edit_memory"])
    result.update(protocol=PROTOCOL, native=summarize(args.dataset, ranks["native"])["metrics"],
                  paired=effects(replay.bench, ranks["edit_memory"], ranks["native"]),
                  cutoffs=paired_cutoffs(args.dataset, ranks["native"], ranks["edit_memory"]),
                  memory_entries=len(memory["keys"]), training_queries=memory["fit_queries"],
                  strength=float(head.strength), translation=float(head.translation.sigmoid()),
                  shared_image_ids=len(set(replay.names) & set(memory["names"])))
    print(args.dataset, "edit_memory", result["metrics"], result["paired"], flush=True)
    write_json(folder / "summary.json", result)


def run(args, rank, world):
    folder = args.runs / "_checks/platonic_edit_memory" / args.dataset
    if args.train_limit:
        folder = folder.parent / "smoke" / f"{args.dataset}-first-{args.train_limit}"
    cfg = {}
    if rank == 0:
        cfg = {k: v for k, v in vars(args).items() if k not in ("runs", "clean", "data_root", "model_path", "dino_root")}
        cfg.update(seed=42, protocol=PROTOCOL, source=digest_file(Path(__file__)),
                   adapter=digest_file(native_stage(args) / "adapter.pt"),
                   dino={s: digest_file(dino_cache(args, s)) for s in ("train", "val")},
                   text={s: digest_file(args.runs / "_checks/upgrade_text_view" / args.dataset /
                                        "text_cache" / s / "config.json") for s in ("train", "val")})
    with stage_directory(folder, cfg, args.clean, rank):
        if (folder / "summary.json").is_file():
            return
        native = load_native(args, "train")
        dino = load_dino(args, "train", native.replay)
        device = dino.device
        path = folder / "memory.pt"
        if rank == 0 and not path.exists():
            build_bank(native, dino, args, path)
        synchronize()
        memory = load_tensor(path)
        if memory["train_scope"] != scope_signature(native.replay.bench) or memory["names"] != native.replay.names:
            raise ValueError("Memory index differs from the verified training archive")
        for key in ("keys", "images", "targets", "refs"):
            memory[key] = memory[key].to(device)
        torch.manual_seed(42)
        head = EditMemory(memory["keys"].size(1), args.metric_dim).to(device)
        train(args, head, native, dino, memory, folder, rank, world)
        del native, dino
        synchronize()
        if rank == 0:
            val = load_native(args, "val")
            validation(args, head.eval(), val, load_dino(args, "val", val.replay), memory, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--dino-root", type=Path)
    parser.add_argument("--neighbors", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--metric-dim", type=int, default=48)
    parser.add_argument("--key-temperature", type=float, default=.07)
    parser.add_argument("--bandwidth", type=float, default=.10)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--global-batch", type=int, default=128)
    parser.add_argument("--hard", type=int, default=32)
    parser.add_argument("--uniform", type=int, default=16)
    parser.add_argument("--gallery-chunk", type=int, default=1024)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if (min(args.neighbors, args.width, args.metric_dim, args.hard, args.uniform, args.epochs,
            args.global_batch, args.gallery_chunk) <= 0 or args.train_limit < 0 or
            not all(math.isfinite(v) and v > 0 for v in (args.lr, args.bandwidth, args.key_temperature, args.temperature))):
        parser.error("Expected positive temperatures and model sizes and a nonnegative training limit")
    with distributed() as (rank, world, _):
        run(args, rank, world)
