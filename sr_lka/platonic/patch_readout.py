"""Compare global content and spatial DINO evidence under a fixed 128-coordinate budget."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn import functional as F

from metrics import PROTOCOL, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.experiments.replay import score_replay
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.location import TargetLocation
from sr_lka.platonic.predict import evaluate_head, fit_head, predicted_weights
from sr_lka.platonic.transfer import dino_cache, load_dino, load_native, native_stage, rotation, whiten


ARMS = ("region_mean", "region_layout")


def image_views(args, split, native):
    cls = load_dino(args, split, native.replay)
    archive = load_tensor(dino_cache(args, split))
    regions = archive["regions"]
    if regions.shape != (len(archive["ids"]), 4, 1024):
        raise ValueError("Expected four pooled DINO quadrants per image")
    lookup = {name: i for i, name in enumerate(archive["ids"])}
    regions = regions[[lookup[n] for n in native.replay.names]].to(cls)
    if not regions.isfinite().all():
        raise ValueError("Nonfinite DINO region features")
    tl, tr, bl, br = regions.unbind(1)
    # Three orthonormal, zero-sum 2x2 Haar contrasts. A constant added to
    # all regions cancels exactly; left-right and up-down edits retain sign.
    spatial = .5 * torch.cat((tl - tr + bl - br, tl + tr - bl - br, tl - tr - bl + br), 1)
    return cls, {"region_mean": regions.mean(1), "region_layout": spatial}


def coordinates(cls, local, maps):
    z_cls = (cls - maps["cls_center"]) @ maps["cls_axes"]
    z_local = (local - maps["local_center"]) @ maps["local_axes"]
    keep = z_cls @ maps["rotation"][:z_cls.size(1)]
    detail = z_local @ maps["rotation"][z_cls.size(1):]
    return keep + detail, keep


def fitted_maps(native, cls, local):
    if native.coords.size(1) != 128:
        raise ValueError("The matched native control requires 128 candidate coordinates")
    cls_center, cls_axes = whiten(cls, 64)
    local_center, local_axes = whiten(local, 64)
    z = torch.cat(((cls - cls_center) @ cls_axes, (local - local_center) @ local_axes), 1)
    return dict(cls_center=cls_center, cls_axes=cls_axes, local_center=local_center, local_axes=local_axes,
                rotation=rotation(z, native.coords))


def read_maps(path, device):
    return {k: v.to(device) for k, v in load_tensor(path).items()}


@torch.no_grad()
def without_regions(args, val, keep, arm_path):
    # Zero the standardized local evidence while retaining the fitted head,
    # the CLS evidence and the complete native score for every candidate.
    words = F.normalize(val.replay.edit, dim=1)
    head = TargetLocation(words.size(1), val.coords.size(1)).to(words.device).eval()
    head.load_state_dict(load_tensor(arm_path / "head.pt"))
    rows = torch.arange(len(words), device=words.device)
    weights = torch.cat([predicted_weights(head, val, words, batch, args.weight)
                         for batch in rows.split(args.global_batch)])
    factors = replace(val, base_query=torch.cat((val.base_query, val.location), dim=1),
                      base_gallery=torch.cat((val.base_gallery, val.coords), dim=1),
                      coords=keep, location=weights)
    records = []
    score_replay(val.replay, factors.scores, records=records)
    write_json(arm_path / "ranks_without_regions.json", records)
    return records


def run(args, rank, world):
    control = args.control_dir or args.runs / "_checks/platonic_predict" / args.dataset
    parent = read_json(control / "config.json")
    if parent["dataset"] != args.dataset or parent["protocol"] != PROTOCOL or parent["seed"] != 42:
        raise ValueError("The CLS comparison belongs to another dataset or training protocol")
    for key in ("lr", "epochs", "global_batch", "weight", "temperature", "train_limit"):
        setattr(args, key, parent[key])
    folder = args.runs / "_checks/platonic_regions" / args.dataset
    if args.train_limit:
        folder = folder.parent / "smoke" / f"{args.dataset}-first-{args.train_limit}-queries"
    config = {}
    if rank == 0:
        expected = dict(source=digest_file(Path(__file__).with_name("predict.py")),
                        transfer=digest_file(Path(__file__).with_name("transfer.py")),
                        adapter=digest_file(native_stage(args) / "adapter.pt"),
                        dino={s: digest_file(dino_cache(args, s)) for s in ("train", "val")})
        if any(parent[key] != value for key, value in expected.items()):
            raise ValueError("The CLS readout sources or image features differ from the regional comparison")
        config = dict(dataset=args.dataset, seed=42, dims=[64, 64], arms=list(ARMS),
                      control=digest_file(control / "config.json"), source=digest_file(Path(__file__)),
                      protocol=PROTOCOL)
    with stage_directory(folder, config, args.clean, rank):
        if (folder / "summary.json").is_file():
            if rank == 0:
                print(f"Completed regional comparison: {folder / 'summary.json'}", flush=True)
            return
        train = load_native(args, "train")
        train_scope = scope_signature(train.replay.bench)
        words = F.normalize(train.replay.edit, dim=1)
        cls, views = image_views(args, "train", train)
        objective = train.replay.objective
        if args.train_limit:
            bench = train.replay.bench
            objective = GalleryObjective(bench, bench.queries[:args.train_limit], train.replay.names, train.replay.images)
        for arm in ARMS:
            dest = folder / arm
            path = dest / "alignment.pt"
            if rank == 0 and not path.is_file():
                print(f"Fit 64 CLS + 64 {arm} coordinates", flush=True)
                maps = fitted_maps(train, cls, views[arm])
                save_tensor(path, {key: value.cpu() for key, value in maps.items()})
            synchronize()
            evidence, _ = coordinates(cls, views[arm], read_maps(path, words.device))
            fit_head(args, train, words, evidence, objective, "dino_head", dest, rank, world)
        del train, cls, views, words, objective, evidence
        synchronize()
        if rank == 0:
            val = load_native(args, "val")
            bench = val.replay.bench
            previous = read_json(control / "summary.json")
            if previous["val_scope"] != scope_signature(bench) or previous["train_scope"] != train_scope:
                raise ValueError("The CLS control used different train or validation queries")
            old = read_json(control / "baseline_ranks.json")
            cls_ranks = read_json(control / "dino_head/ranks.json")
            if summarize(args.dataset, cls_ranks) != previous["arms"]["dino_head"]["validation"]:
                raise ValueError("CLS ranking records and metrics disagree")
            cls, views = image_views(args, "val", val)
            summary = dict(protocol=PROTOCOL, train_scope=train_scope, val_scope=scope_signature(bench),
                           baseline=previous["baseline"], cls_128=previous["arms"]["dino_head"], arms={})
            for arm in ARMS:
                dest = folder / arm
                evidence, keep = coordinates(cls, views[arm], read_maps(dest / "alignment.pt", cls.device))
                result = evaluate_head(args, val, evidence, "dino_head", dest, old)
                ranks = read_json(dest / "ranks.json")
                off = without_regions(args, val, keep, dest)
                result.update(versus_native=effects(bench, ranks, old), versus_cls128=effects(bench, ranks, cls_ranks),
                              gains_losses_cls128=paired_cutoffs(args.dataset, cls_ranks, ranks),
                              versus_disabled=effects(bench, ranks, off),
                              disabled_metrics=summarize(args.dataset, off)["metrics"])
                write_json(dest / "results.json", result)
                summary["arms"][arm] = result
                print(arm, result["validation"]["metrics"], flush=True)
            summary["layout_minus_mean"] = effects(bench, read_json(folder / "region_layout/ranks.json"),
                                                   read_json(folder / "region_mean/ranks.json"))
            write_json(folder / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cirr", "fashioniq"), required=True)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--dino-root", type=Path)
    parser.add_argument("--control-dir", type=Path, help="Completed platonic_predict run, including its CLS control.")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    with distributed() as (rank, world, _):
        run(args, rank, world)


if __name__ == "__main__":
    main()
