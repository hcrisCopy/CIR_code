"""Replace the old query's edit evidence in the deployed scorer using training-gallery covariances."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from evaluate import query_rankings
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.dual_view import TextViewHead
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import load_tensor
from sr_lka.platonic.assignment_inference import QueryShards, assignment_coordinates
from sr_lka.platonic.intent_composer import ComposerQueries, intent
from sr_lka.platonic.intent_contrast import parent_path
from sr_lka.platonic.kernel_target import load_frozen
from sr_lka.platonic.raw_verify import official_gallery
from sr_lka.platonic.target_intent import cache_dir
from sr_lka.platonic.transfer import dino_cache, native_stage


def image_index(raw, dino, axes, ckpt, device):
    raw = F.normalize(raw.to(device), dim=1)
    head = TextViewHead(raw.size(1), ckpt["model_args"]["rank"]).to(device).eval()
    head.load_state_dict(ckpt["weights"]["view_head"])
    view = head.visual(raw)
    pad = (1 - view.square().sum(1, keepdim=True)).clamp_min(0).sqrt()
    assignment = assignment_coordinates((raw, dino), axes, "image", device)
    return torch.cat((raw, view, pad, assignment), 1)


def train_covariance(args, axes, ckpt, device):
    train = load_frozen(args, "train", device)
    raw, dino = train.gallery
    index = image_index(raw, dino, axes, ckpt, device).double()
    index -= index.mean(0)
    # For any two query vectors, this gives the covariance of their scores over training images.
    return (index.T @ index[:, :raw.size(1)] / len(index)).cpu()


def swap_edit_evidence(parent, original, task, reference, cov):
    # Frisch-Waugh-Lovell residualization. Regress both frozen queries on the reference score.
    # Preserve the parent's reference-score covariance and the variance of its projected edit term.
    dim = original.size(1)
    xcov = cov[:dim]
    p, q, t, r = (v.double() for v in (parent, original, task, reference))
    cr = r @ xcov
    ref_var = (cr * r).sum(1, keepdim=True)
    if (ref_var <= 0).any():
        raise ValueError("Reference score variance must be positive on the training gallery")
    old_edit = q - ((q * cr).sum(1, keepdim=True) / ref_var) * r
    new_edit = t - ((t * cr).sum(1, keepdim=True) / ref_var) * r
    old_var = ((old_edit @ xcov) * old_edit).sum(1, keepdim=True)
    new_var = ((new_edit @ xcov) * new_edit).sum(1, keepdim=True)
    if (old_var <= 1e-16).any() or (new_var <= 1e-16).any():
        raise ValueError("Cannot identify an edit direction at the precision of the score covariance")
    slope = ((p @ cov) * old_edit).sum(1, keepdim=True) / old_var
    correction = slope * ((old_var / new_var).sqrt() * new_edit - old_edit)
    change_ref = (correction * cr).sum(1) / ref_var.flatten()
    if not correction.isfinite().all() or change_ref.abs().max() > 1e-7:
        raise ValueError("Prompt substitution changed the component aligned with the reference score")
    corrected = parent.clone()
    corrected[:, :dim] += correction.to(parent)
    return corrected, slope.flatten().cpu()


@torch.inference_mode()
def run(args, rank, world, device):
    stage = native_stage(args)
    ckpt = load_tensor(stage / "adapter.pt")
    axes_dir = args.runs / "_checks/platonic_edit_assignment" / args.dataset
    axes = load_tensor(axes_dir / "axes.pt")
    source = parent_path(args, args.dataset, "raw")
    published = read_json(source / "config.json")
    formal = stage.parents[1] / "eval/sr_lka/val/all"
    official = read_json(formal / "config.json")
    val = load_frozen(args, "val", device)
    bench = val.bench
    if (published["protocol"] != PROTOCOL or published["scope"] != scope_signature(bench)
            or published["query_source"] != "raw images" or published["official"] != digest_file(formal / "config.json")
            or published["axes"] != digest_file(axes_dir / "axes.pt") or published["head"] != digest_file(axes_dir / "head.pt")
            or official["adapter_sha256"] != digest_file(stage / "adapter.pt")):
        raise ValueError("Raw parent, DINO axes, or official retrieval scope changed")
    dest = args.runs / "_checks/platonic_conditional_prompt" / args.dataset
    cfg = dict(dataset=args.dataset, protocol=PROTOCOL, source=digest_file(Path(__file__)),
               official=published, parent=digest_file(source / "complete.json"),
               train=digest_file(dino_cache(args, "train").parent / "complete.json"),
               prompt=digest_file(cache_dir(args, "val") / "complete.json"))
    with stage_directory(dest, cfg, args.clean, rank):
        if (dest / "summary.json").is_file():
            if rank == 0:
                print(read_json(dest / "summary.json"), flush=True)
            return
        covariance = dest / "training_covariance.pt"
        if rank == 0 and not covariance.is_file():
            save_tensor(covariance, train_covariance(args, axes, ckpt, device))
        synchronize()
        cov = load_tensor(covariance).to(device)
        task = intent(args, val, device)
        batch = official["batch_size"]
        gallery = official_gallery(bench, formal.parent / "gallery_cache", official, 2048 + ckpt["model_args"]["rank"] + 1)
        index = torch.cat((gallery, assignment_coordinates((F.normalize(gallery[:, :2048], dim=1), val.gallery[1]),
                                                          axes, "image", device).cpu()), 1)
        by_id = {name: j for j, name in enumerate(val.names)}
        pools = {c: normalized_features(index[[by_id[n] for n in names]]) for c, names in bench.galleries.items()}
        parent_dir = dest / "parent_rankings"
        parent = query_rankings(bench, QueryShards(bench, source / "query_features", parent_dir, batch, rank, world, True),
                                pools, parent_dir, batch, rank, world)
        if rank == 0:
            expected = [r for a,b in shards(len(bench.queries), batch)
                        for r in read_json(shard_file(source / "rankings", a, b, "json"))]
            if parent != expected:
                raise ValueError("Published parent ranks failed exact parity")
        synchronize()
        parts = []
        for a,b in shards(len(bench.queries), batch):
            v = load_tensor(shard_file(source / "query_features", a, b, "pt"))
            if v["ids"] != [q.key for q in bench.queries[a:b]]:
                raise ValueError(f"Wrong query order in parent features at {a}")
            parts.append(torch.cat((v["features"], v["extra"]), 1))
        ref = F.normalize(gallery[:, :2048].to(device), dim=1)[val.refs]
        vectors, slopes = swap_edit_evidence(torch.cat(parts).to(device), val.keys[0], task, ref, cov)
        output = dest / "rankings"
        rows = query_rankings(bench, ComposerQueries(bench, vectors.cpu(), output, batch, rank, world), pools,
                              output, batch, rank, world)
        if rank == 0:
            result = dict(queries=len(rows), protocol=PROTOCOL, scope=published["scope"], parent_parity=True,
                          metrics=summarize(bench.dataset, rows)["metrics"],
                          parent=summarize(bench.dataset, parent)["metrics"], paired=effects(bench, rows, parent),
                          cutoffs=paired_cutoffs(bench.dataset, parent, rows),
                          slope_quantiles=torch.quantile(slopes, slopes.new_tensor([0., .25, .5, .75, 1.])).tolist())
            write_json(dest / "summary.json", result)
            print(args.dataset, result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    cli.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    cli.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    cli.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    cli.add_argument("--clean", action="store_true")
    with distributed() as setup:
        run(cli.parse_args(), *setup)
