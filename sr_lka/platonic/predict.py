"""Learn to read target evidence in frozen DINO coordinates on top of the native CIR score."""

import argparse
from dataclasses import replace
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from metrics import PROTOCOL, scope_signature
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import deltas, paired_cutoffs
from sr_lka.experiments.replay import score_replay
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.location import TargetLocation
from sr_lka.platonic.transfer import (dino_cache, load_dino, load_native, native_stage, pair_diagnostic,
                                      rotation, whiten)
from sr_lka.train import plot_loss
from sr_lka.train_dual_view import fit_phase


ARMS = ("qwen_head", "dino_head", "dino_prior_head")


def aligned_coordinates(args, native, split, directory, rank):
    """Use the same train-fitted visual coordinate system in all arms and on all GPUs."""
    dino = load_dino(args, split, native.replay)
    path = directory / "train_alignment.pt"
    if split == "train":
        if rank == 0 and not path.exists():
            center, projection = whiten(dino, native.coords.size(1))
            z = (dino - center) @ projection
            to_native = rotation(z, native.coords)
            save_tensor(path, dict(center=center.cpu(), projection=(projection @ to_native).cpu()))
        synchronize()
    model = load_tensor(path)
    return (dino - model["center"].to(dino)) @ model["projection"].to(dino)


def galleries(native, aligned, arm):
    # The existing location predictor controls all of the fixed prior. Only the third
    # arm replaces half its Qwen evidence by equally scaled, paired DINO evidence.
    if arm == "qwen_head":
        return native.coords, native.coords
    if arm == "dino_head":
        return native.coords, aligned
    if arm == "dino_prior_head":
        return .5 * (native.coords + aligned), aligned
    raise ValueError(f"Unknown readout: {arm}")


def predicted_weights(head, native, words, rows, weight):
    location = head(words[rows], native.text[rows], native.coords[native.replay.refs[rows]])
    return (weight / math.sqrt(native.coords.size(1))) * location


def fit_head(args, native, words, aligned, objective, arm, dest, rank, world):
    torch.manual_seed(42)
    head = TargetLocation(words.size(1), native.coords.size(1)).to(words.device)
    prior, evidence = galleries(native, aligned, arm)

    def scores(rows):
        weights = predicted_weights(head, native, words, rows, args.weight)
        return native.scores(rows, coords=prior) + weights @ evidence.T

    history = fit_phase(head, scores, objective, args, dest, "view", rank, world)
    if rank == 0:
        if not all(math.isfinite(step["loss"]) for step in history):
            raise FloatingPointError(f"Nonfinite training loss for {arm}")
        write_json(dest / "history.json", history)
        plot_loss(history, dest / "loss.png")
        save_tensor(dest / "head.pt", {k: v.detach().cpu() for k, v in head.state_dict().items()})


@torch.no_grad()
def evaluate_head(args, native, aligned, arm, dest, old_ranks):
    words = F.normalize(native.replay.edit, dim=1)
    head = TargetLocation(words.size(1), native.coords.size(1)).to(words.device).eval()
    head.load_state_dict(load_tensor(dest / "head.pt"))
    prior, evidence = galleries(native, aligned, arm)
    rows = torch.arange(len(words), device=words.device)
    weights = torch.cat([predicted_weights(head, native, words, batch, args.weight)
                         for batch in rows.split(args.global_batch)])
    # All gallery-side factors can be precomputed. This factorization is also used
    # for the edit-pair diagnostic, which scores only the two labeled images.
    factors = replace(native, base_query=torch.cat((native.base_query, native.location), dim=1),
                      base_gallery=torch.cat((native.base_gallery, prior), dim=1),
                      coords=evidence, location=weights)
    ranks = []
    result = score_replay(native.replay, factors.scores, records=ranks)
    write_json(dest / "ranks.json", ranks)
    return dict(validation=result, changes=paired_cutoffs(args.dataset, old_ranks, ranks),
                paired_edits=pair_diagnostic(factors, evidence), trainable=sum(p.numel() for p in head.parameters()))


def run(args, rank, world):
    destination = args.runs / "_checks/platonic_predict" / args.dataset
    if args.train_limit:
        destination = destination.parent / "smoke" / f"{args.dataset}-first-{args.train_limit}-queries"
    stage = native_stage(args)
    reference = stage.parents[1] / "eval/sr_lka/val/all/metrics.json"
    config = {}
    if rank == 0:
        config = dict(dataset=args.dataset, weight=args.weight, epochs=args.epochs, global_batch=args.global_batch,
                      train_limit=args.train_limit, lr=args.lr, temperature=args.temperature, seed=42,
                      prior_fraction=.5, arms=list(ARMS), protocol=PROTOCOL,
                      source=digest_file(Path(__file__)), transfer=digest_file(Path(__file__).with_name("transfer.py")),
                      adapter=digest_file(stage / "adapter.pt"), official=digest_file(reference),
                      dino={s: digest_file(dino_cache(args, s)) for s in ("train", "val")})
    with stage_directory(destination, config, args.clean, rank):
        if (destination / "summary.json").is_file():
            if rank == 0:
                print(f"Completed learned readouts: {destination / 'summary.json'}", flush=True)
            return
        train = load_native(args, "train")
        train_scope = scope_signature(train.replay.bench)
        train_dino = aligned_coordinates(args, train, "train", destination, rank)
        words = F.normalize(train.replay.edit, dim=1)
        objective = train.replay.objective
        if args.train_limit:
            bench = train.replay.bench
            objective = GalleryObjective(bench, bench.queries[:args.train_limit], train.replay.names,
                                         train.replay.images)
        count = len(objective.ref)
        for arm in ARMS:
            if rank == 0:
                print(f"Training {args.dataset} {arm} on {count} queries", flush=True)
            fit_head(args, train, words, train_dino, objective, arm, destination / arm, rank, world)
        del train, words, objective, train_dino
        synchronize()
        if rank == 0:
            val = load_native(args, "val")
            val_scope = scope_signature(val.replay.bench)
            official = read_json(reference)
            if (official["partial"] or official["scope_sha256"] != val_scope or official["protocol"] != PROTOCOL
                    or official["queries"] != len(val.replay.bench.queries)):
                raise ValueError("The cached validation split differs from the official native evaluation")
            val_dino = aligned_coordinates(args, val, "val", destination, rank)
            old_ranks = []
            baseline = score_replay(val.replay, val.scores, records=old_ranks)
            write_json(destination / "baseline_ranks.json", old_ranks)
            summary = dict(protocol=PROTOCOL, train_scope=train_scope, train_queries=count, val_scope=val_scope,
                           official=official["metrics"], baseline=baseline, arms={})
            for arm in ARMS:
                result = evaluate_head(args, val, val_dino, arm, destination / arm, old_ranks)
                result["delta_from_native"] = deltas(result["validation"]["metrics"], baseline["metrics"])
                write_json(destination / arm / "results.json", result)
                summary["arms"][arm] = result
                print(arm, result["validation"]["metrics"], flush=True)
            write_json(destination / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cirr", "fashioniq"), required=True)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--dino-root", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--global-batch", type=int, default=256)
    parser.add_argument("--weight", type=float, default=.1)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--train-limit", type=int, default=0, help="First N queries for a smoke fit (0 = full).")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if (args.train_limit < 0 or min(args.epochs, args.global_batch) <= 0
            or not all(math.isfinite(v) and v > 0 for v in (args.weight, args.lr, args.temperature))):
        parser.error("Expected positive training parameters and a nonnegative query limit")
    with distributed() as (rank, world, _):
        run(args, rank, world)


if __name__ == "__main__":
    main()
