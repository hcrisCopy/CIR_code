"""Read the appearance that matched reference and candidate regions preserve or change."""

import argparse
from dataclasses import replace
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from metrics import PROTOCOL
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.experiments.replay import score_replay
from sr_lka.experiments.token_evidence import candidate_lists
from sr_lka.features import load_tensor
from sr_lka.platonic.full_gallery import complete_query
from sr_lka.platonic.keep_edit import shuffled_references
from sr_lka.platonic.local_match import SampledObjective, cache_path, regions
from sr_lka.platonic.transfer import dino_cache, load_dino, load_native, native_stage
from sr_lka.train import plot_loss
from sr_lka.train_dual_view import fit_phase


class ChangeHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(4096, 128)
        self.readout = nn.Linear(128, 3 * 64)

    def forward(self, words, text, reference):
        x = torch.cat((words, text), dim=1) * math.sqrt(words.size(1))
        keys = F.normalize(self.readout(F.gelu(self.project(x))).unflatten(1, (3, 64)), dim=-1)
        r = reference.float()
        # Two distributions over reference regions, and one requested visual displacement.
        attention = ((keys[:, :2] @ r.transpose(1, 2)) / .15).softmax(-1)
        direction = keys[:, 2]
        source = (r * direction[:, None]).sum(-1)
        return attention[:, 0], attention[:, 1], direction, source


def spatial_cost(device):
    xy = torch.cartesian_prod(torch.arange(4, device=device), torch.arange(4, device=device)).float()
    return (.12 * torch.cdist(xy, xy, p=1) / 6.).to(torch.bfloat16)


@torch.no_grad()
def correspondence(reference, candidate, cost, paired):
    if paired:
        similarity = torch.einsum("bid,bcjd->bcij", reference, candidate)
    else:
        similarity = torch.einsum("bid,cjd->bcij", reference, candidate)
    nearest = (similarity - cost).argmax(-1)
    matched_cosine = similarity.gather(-1, nearest.unsqueeze(-1)).squeeze(-1)
    return nearest.to(torch.uint8), matched_cosine


def read_changes(state, candidate, nearest, same, paired):
    keep, edit, direction, source = state
    d = direction.to(candidate.dtype)
    if paired:
        visual = torch.einsum("bd,bcjd->bcj", d, candidate)
    else:
        visual = (d @ candidate.flatten(0, 1).T).unflatten(-1, (len(candidate), 16))
    target = visual.gather(-1, nearest.long()).float()
    keep_score = (keep[:, None] * same.float()).sum(-1)
    # The displaced target direction is relative to the selected reference cells. Subtracting
    # its source component alone is query-constant; the candidate-specific matching is essential.
    edit_score = (edit[:, None] * (target - source[:, None])).sum(-1)
    return (.5 * keep_score + .25 * edit_score).clamp(-1., 1.)


def frozen_inputs(args, split, basis, ridge):
    native = load_native(args, split)
    query, _ = complete_query(native, basis)
    dq = .25 * ridge["ridge_gain"] * (query @ ridge["ridge"].T)
    dg = load_dino(args, split, native.replay) - ridge["dcenter"]
    replay = replace(native.replay, queries=torch.cat((native.base_query, native.location, dq), 1),
                     images=torch.cat((native.base_gallery, native.coords, dg), 1))
    return native, replay, regions(args, native, split).bfloat16()


def train(args, native, replay, patch, dest, rank, world):
    rows = torch.arange(len(replay.queries), device=patch.device)
    if args.train_limit:
        rows = rows[:args.train_limit]
    candidates, fixed = candidate_lists(replace(replay, queries=replay.queries[rows]), args.hard, args.uniform)
    nearest = torch.empty((*candidates.shape, 16), device=patch.device, dtype=torch.uint8)
    same = torch.empty_like(nearest, dtype=patch.dtype)
    cost = spatial_cost(patch.device)
    for ids in tqdm(rows.split(96), desc="Pair training regions", disable=rank != 0):
        nearest[ids], same[ids] = correspondence(patch[replay.refs[ids]], patch[candidates[ids]], cost, paired=True)
    torch.manual_seed(42)
    head = ChangeHead().to(patch.device)
    words = F.normalize(replay.edit, dim=-1)

    def scores(ids):
        state = head(words[ids], native.text[ids], patch[replay.refs[ids]])
        local = read_changes(state, patch[candidates[ids]], nearest[ids], same[ids], paired=True)
        return fixed[ids] + args.weight * local

    history = fit_phase(head, scores, SampledObjective(replay.refs[rows]), args, dest, "view", rank, world)
    if rank == 0:
        save_tensor(dest / "head.pt", {k: v.cpu() for k, v in head.state_dict().items()})
        write_json(dest / "history.json", history)
        plot_loss(history, dest / "loss.png")


@torch.no_grad()
def evaluate(args, native, replay, patch, dest):
    head = ChangeHead().to(patch.device).eval()
    head.load_state_dict(load_tensor(dest / "head.pt"))
    sources = (replay.refs, shuffled_references(replay))
    states = [head(F.normalize(replay.edit, dim=-1), native.text, patch[refs]) for refs in sources]
    bench = replay.bench
    by_id = {n: i for i, n in enumerate(replay.names)}
    scores = [torch.zeros((len(replay.refs), len(patch)), device=patch.device) for _ in sources]
    cost = spatial_cost(patch.device)
    for category, names in bench.galleries.items():
        rows = torch.tensor([i for i, q in enumerate(bench.queries) if q.category == category], device=patch.device)
        columns = torch.tensor([by_id[n] for n in names], device=patch.device)
        ref_ids = torch.unique(torch.cat([ref[rows] for ref in sources]))
        ref_index = torch.empty(len(patch), device=patch.device, dtype=torch.long)
        ref_index[ref_ids] = torch.arange(len(ref_ids), device=patch.device)
        for cols in tqdm(columns.split(384), desc=f"Match all {category} candidates"):
            gallery = patch[cols]
            # A shuffled reference belongs to the same pool. Its correspondence only needs
            # to be computed once, exactly as for a true reference used by several edits.
            nearest = torch.empty((len(ref_ids), len(cols), 16), device=patch.device, dtype=torch.uint8)
            same = torch.empty_like(nearest, dtype=patch.dtype)
            for ix in torch.arange(len(ref_ids), device=patch.device).split(64):
                nearest[ix], same[ix] = correspondence(patch[ref_ids[ix]], gallery, cost, paired=False)
            for batch in rows.split(96):
                for ref, state, matrix in zip(sources, states, scores, strict=True):
                    ri = ref_index[ref[batch]]
                    values = read_changes(tuple(x[batch] for x in state), gallery, nearest[ri], same[ri], paired=False)
                    matrix[batch[:, None], cols] = values

    def base(rows):
        return replay.queries[rows] @ replay.images.T

    ranks = {}
    summary = dict(protocol=PROTOCOL, base="native + 0.25 * scaled full-gallery DINO ridge", arms={})
    for arm, local in zip(("fixed_ridge", "true_reference", "swapped_reference"), (None, *scores), strict=True):
        measured = []
        score = base if local is None else lambda rows: base(rows) + args.weight * local[rows]
        result = score_replay(replay, score, records=measured)
        ranks[arm] = measured
        result["versus_fixed"] = effects(bench, measured, ranks["fixed_ridge"])
        result["changes"] = paired_cutoffs(args.dataset, ranks["fixed_ridge"], measured)
        summary["arms"][arm] = result
        write_json(dest / f"ranks_{arm}.json", measured)
        print(args.dataset, arm, result["metrics"], result["versus_fixed"], flush=True)
    summary["true_minus_swapped"] = effects(bench, ranks["true_reference"], ranks["swapped_reference"])
    return summary


def run(args, rank, world):
    root = args.runs / "_checks/platonic_full_gallery" / args.dataset
    adapter = native_stage(args) / "adapter.pt"
    dest = args.runs / "_checks/platonic_ref_patch_change" / args.dataset
    if args.train_limit:
        dest = dest.parent / "smoke" / f"{args.dataset}-first-{args.train_limit}"
    config = {}
    if rank == 0:
        hashes = {s: digest_file(dino_cache(args, s)) for s in ("train", "val")}
        origin = read_json(root / "config.json")
        if origin["adapter"] != digest_file(adapter) or origin["dino"] != hashes:
            raise ValueError("Static DINO transfer weights belong to different inputs")
        config = {k: v for k, v in vars(args).items() if k not in (
            "clean", "runs", "data_root", "model_path", "dense_root", "dino_root")}
        config.update(source=digest_file(Path(__file__)), protocol=PROTOCOL, seed=42,
                      ridge=digest_file(root / "maps.pt"), ridge_source=digest_file(root / "config.json"),
                      patches={s: digest_file(cache_path(args, s)) for s in ("train", "val")})
    with stage_directory(dest, config, args.clean, rank):
        if (dest / "summary.json").is_file():
            return
        basis = {k: v.cuda() for k, v in load_tensor(adapter)["weights"]["basis"].items()}
        maps = load_tensor(root / "maps.pt")
        ridge = {k: maps[k].cuda() for k in ("ridge_gain", "ridge", "dcenter")}
        if not (dest / "head.pt").is_file():
            native, replay, patch = frozen_inputs(args, "train", basis, ridge)
            train(args, native, replay, patch, dest, rank, world)
            del native, replay, patch
        synchronize()
        if rank == 0:
            native, replay, patch = frozen_inputs(args, "val", basis, ridge)
            write_json(dest / "summary.json", evaluate(args, native, replay, patch, dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("cirr", "fashioniq"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--dino-root", type=Path)
    parser.add_argument("--dense-root", type=Path)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--global-batch", type=int, default=256)
    parser.add_argument("--hard", type=int, default=32)
    parser.add_argument("--uniform", type=int, default=16)
    parser.add_argument("--weight", type=float, default=.3)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if (min(args.epochs, args.global_batch, args.hard, args.uniform) < 1 or args.train_limit < 0
            or not all(math.isfinite(v) and v > 0 for v in (args.weight, args.temperature, args.lr))):
        parser.error("Expected positive training parameters and a nonnegative limit")
    with distributed() as (rank, world, _):
        run(args, rank, world)
