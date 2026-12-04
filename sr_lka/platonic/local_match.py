"""Read frozen DINO regions with query-conditioned visual directions on the full CIR gallery."""

import argparse
from dataclasses import replace
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from metrics import PROTOCOL, summarize
from runtime import digest_file, distributed, inputs_signature, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.experiments.replay import score_replay
from sr_lka.experiments.token_evidence import candidate_lists
from sr_lka.features import load_tensor
from sr_lka.platonic.transfer import load_native, native_stage
from sr_lka.train import plot_loss
from sr_lka.train_dual_view import fit_phase


class LocalHead(nn.Module):
    def __init__(self, slots):
        super().__init__()
        self.project = nn.Linear(4096, 128)
        self.read = nn.Linear(128, slots * 64)
        self.slots = slots

    def forward(self, words, text):
        combined = torch.cat((words, text), dim=1) * math.sqrt(words.size(1))
        directions = self.read(F.gelu(self.project(combined))).unflatten(-1, (self.slots, 64))
        return F.normalize(directions, dim=-1)


class SampledObjective:
    """The labeled target is always in column zero of the pre-mined training candidate table."""
    def __init__(self, refs):
        self.ref = refs

    def loss_from_scores(self, scores, rows, temperature):
        return F.cross_entropy(scores / temperature, torch.zeros_like(rows), reduction="sum")


def cache_path(args, split):
    root = args.dense_root or args.runs / "_checks/platonic_dense"
    return root / args.dataset / split / "features.pt"


def regions(args, native, split):
    path = cache_path(args, split)
    cfg = read_json(path.parent / "config.json")
    complete = read_json(path.parent / "complete.json")
    train_cfg = read_json(cache_path(args, "train").parent / "config.json")
    data = load_tensor(path)
    names = native.replay.names
    ids = {n: i for i, n in enumerate(data["ids"])}
    if (cfg["dataset"] != args.dataset or cfg["split"] != split or cfg["limit_images"]
            or cfg["inputs"] != inputs_signature(args, native.replay.bench)
            or complete != dict(rows=len(names), sha256=digest_file(path))
            or not (cfg["basis_sha256"] == data["basis_sha256"] == train_cfg["basis_sha256"])
            or len(ids) != len(data["ids"]) or set(ids) != set(names)):
        raise ValueError(f"DINO local features do not match this benchmark: {path}")
    patch = data["patches"]
    if patch.shape != (len(ids), 16, 64):
        raise ValueError(f"Unexpected local descriptor shape {tuple(patch.shape)}")
    patch = patch[[ids[n] for n in names]].to(native.coords.device, dtype=torch.float32)
    if not patch.isfinite().all() or not patch.norm(dim=-1).gt(0).all():
        raise ValueError(f"Invalid local descriptor in {path}")
    return F.normalize(patch, dim=-1)


def local_score(directions, patches, mode, paired):
    if mode == "mean":
        gallery = F.normalize(patches.mean(-2), dim=-1)
        q = directions.mean(1)
        return torch.einsum("bd,bcd->bc", q, gallery) if paired else q @ gallery.T
    if paired:
        sims = torch.einsum("btd,bcpd->bctp", directions, patches)
    else:
        sims = torch.einsum("btd,cpd->bctp", directions, patches)
    # Smooth MaxSim gives each visual condition its own support region.
    return (.08 * (torch.logsumexp(sims / .08, dim=-1) - math.log(patches.size(-2)))).mean(-1)


def train(args, native, patches, output, rank, world):
    # Both branches get identical positive IDs, hard negatives, randomly sampled background and native scores.
    replay = native.replay
    queries = torch.cat((native.base_query, native.location), dim=1)
    gallery = torch.cat((native.base_gallery, native.coords), dim=1)
    if args.train_limit:
        queries = queries[:args.train_limit]
    candidates, fixed = candidate_lists(replace(replay, queries=queries, images=gallery),
                                        args.hard, args.uniform)
    rows = SampledObjective(replay.refs[:len(queries)])
    words = F.normalize(replay.edit, dim=1)
    for mode in ("mean", "local"):
        dest = output / mode
        torch.manual_seed(42)
        model = LocalHead(args.slots).to(patches.device)

        def scores(ids):
            directions = model(words[ids], native.text[ids])
            return fixed[ids] + args.weight * local_score(directions, patches[candidates[ids]], mode, paired=True)

        history = fit_phase(model, scores, rows, args, dest, "view", rank, world)
        if rank == 0:
            plot_loss(history, dest / "loss.png")
            write_json(dest / "history.json", history)
            save_tensor(dest / "head.pt", {k: v.cpu() for k, v in model.state_dict().items()})


def oracle(dataset, native_ranks):
    # A label-aware verifier promotes only targets already inside the native global shortlist.
    result = {}
    for k in (5, 10, 50):
        rows = [dict(row) for row in native_ranks]
        recovered = 0
        for row in rows:
            if 1 < row["global_rank"] <= k:
                row["global_rank"] = 1
                if dataset == "cirr":
                    row["subset_rank"] = 1
                recovered += 1
        result[str(k)] = dict(recoverable_global_top1=recovered, metrics=summarize(dataset, rows)["metrics"])
    return result


def compare_old_winner(native, patch, directions, mode, args, baseline, ranks):
    ids = {name: i for i, name in enumerate(native.replay.names)}
    dev = patch.device
    pairs = torch.tensor([[ids[q.target], ids[old["global_top1"]]]
                          for q, old in zip(native.replay.bench.queries, baseline, strict=True)], device=dev)
    differences = []
    for rows in torch.arange(len(pairs), device=dev).split(128):
        group = pairs[rows]
        base = (native.base_query[rows, None] * native.base_gallery[group]).sum(-1)
        base += (native.location[rows, None] * native.coords[group]).sum(-1)
        score = base + args.weight * local_score(directions[rows], patch[group], mode, paired=True)
        differences.extend((score[:, 0] - score[:, 1]).tolist())
    result = {}
    for lo, hi in ((2, 5), (6, 10), (11, 50), (51, len(patch))):
        rows = [i for i, row in enumerate(baseline) if lo <= row["global_rank"] <= hi]
        result[f"{lo}-{hi}"] = dict(queries=len(rows), beat_original_first=sum(differences[i] > 0 for i in rows),
                                    reached_first=sum(ranks[i]["global_rank"] == 1 for i in rows))
    return result


@torch.no_grad()
def evaluate(args, native, patches, output):
    replay = native.replay
    baseline = []
    measured = score_replay(replay, native.scores, records=baseline)
    write_json(output / "ranks_native.json", baseline)
    result = dict(native=measured, oracle_native_shortlist=oracle(args.dataset, baseline), arms={})
    all_ranks = {}
    words = F.normalize(replay.edit, dim=1)
    for label, trained, readout in (("mean", "mean", "mean"), ("local", "local", "local"),
                                    ("local_collapsed", "local", "mean")):
        head = LocalHead(args.slots).to(patches.device).eval()
        head.load_state_dict(load_tensor(output / trained / "head.pt"))
        directions = head(words, native.text)

        def scores(rows):
            score = native.scores(rows)
            for start in range(0, len(patches), args.gallery_chunk):
                end = min(start + args.gallery_chunk, len(patches))
                score[:, start:end] += args.weight * local_score(directions[rows], patches[start:end], readout, paired=False)
            return score

        ranks = []
        measured = score_replay(replay, scores, records=ranks)
        measured.update(paired=effects(replay.bench, ranks, baseline), changes=paired_cutoffs(args.dataset, baseline, ranks),
                        near_errors=compare_old_winner(native, patches, directions, readout, args, baseline, ranks),
                        parameters=sum(p.numel() for p in head.parameters()))
        sim = directions @ directions.transpose(1, 2)
        measured["mean_between_slot_cosine"] = sim[:, torch.triu(torch.ones(args.slots, args.slots, dtype=torch.bool,
                                                                           device=sim.device), diagonal=1)].mean().item()
        all_ranks[label] = ranks
        result["arms"][label] = measured
        write_json(output / f"ranks_{label}.json", ranks)
        print(args.dataset, label, measured["metrics"], measured["paired"], flush=True)
    result["local_minus_trained_mean"] = effects(replay.bench, all_ranks["local"], all_ranks["mean"])
    result["local_minus_collapsed"] = effects(replay.bench, all_ranks["local"], all_ranks["local_collapsed"])
    return result


def run(args, rank, world):
    output = args.runs / "_checks/platonic_local_match" / args.dataset
    if args.train_limit:
        output = output.parent / "smoke" / f"{args.dataset}-first-{args.train_limit}"
    stage = {}
    if rank == 0:
        stage = {k: v for k, v in vars(args).items() if k not in ("clean", "runs", "data_root", "model_path", "dense_root")}
        stage.update(protocol=PROTOCOL, seed=42, source=digest_file(Path(__file__)),
                     adapter=digest_file(native_stage(args) / "adapter.pt"),
                     local_descriptors={s: digest_file(cache_path(args, s)) for s in ("train", "val")})
    with stage_directory(output, stage, args.clean, rank):
        if (output / "summary.json").is_file():
            return
        native = load_native(args, "train")
        train(args, native, regions(args, native, "train"), output, rank, world)
        del native
        synchronize()
        if rank == 0:
            val = load_native(args, "val")
            write_json(output / "summary.json", evaluate(args, val, regions(args, val, "val"), output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cirr", "fashioniq"), required=True)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--dense-root", type=Path)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--hard", type=int, default=32)
    parser.add_argument("--uniform", type=int, default=16)
    parser.add_argument("--weight", type=float, default=.30)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--global-batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--gallery-chunk", type=int, default=512)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if (args.slots < 2 or min(args.hard, args.uniform, args.epochs, args.global_batch, args.gallery_chunk) <= 0
            or args.train_limit < 0 or not all(math.isfinite(v) and v > 0 for v in (args.weight, args.temperature, args.lr))):
        parser.error("Expected positive training parameters, at least two slots and a nonnegative limit")
    with distributed() as (rank, world, _):
        run(args, rank, world)
