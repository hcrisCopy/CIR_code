"""Read DINO visual changes with the frozen SR-LKA target-location predictor."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from gallery_cache import shard_file, shards
from metrics import PROTOCOL, scope_signature, summarize
from runtime import digest_file, inputs_signature, read_json, save_tensor, stage_directory, write_json
from sr_lka.dual_view import TextViewHead
from sr_lka.experiments.complementary_views import base_view
from sr_lka.experiments.conditional_density import image_coordinates
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.experiments.replay import Replay, load_replay, score_replay
from sr_lka.features import load_tensor
from sr_lka.location import TargetLocation


@dataclass
class NativeInputs:
    replay: Replay
    text: torch.Tensor
    coords: torch.Tensor
    base_query: torch.Tensor
    base_gallery: torch.Tensor
    location: torch.Tensor

    def scores(self, rows, coords=None):
        gallery = self.coords if coords is None else coords
        return self.base_query[rows] @ self.base_gallery.T + self.location[rows] @ gallery.T


def native_stage(args):
    return args.runs / args.dataset / "sr_lka_native_location" / "train" / "sr_lka"


def dino_cache(args, split):
    root = getattr(args, "dino_root", None) or args.runs / "../assets/dino/regions"
    return root / args.dataset / split / "features.pt"


def cached_text(args, split, replay, signature):
    # This read-only path lets independent experiments consume the same published shards.
    root = args.runs / "_checks/upgrade_text_view" / args.dataset / "text_cache" / split
    config = read_json(root / "config.json")
    if (config["scope"] != scope_signature(replay.bench) or config["base_model"] != signature
            or config["wrapper"] != digest_file(args.model_path / "scripts/qwen3_vl_embedding.py")
            or config["normalize"] is not True):
        raise ValueError(f"Text archive belongs to another model or benchmark: {root}")
    parts = []
    for start, end in shards(len(replay.bench.queries), config["batch"]):
        part = load_tensor(shard_file(root / "queries", start, end, "pt"))
        vectors = part["vectors"]
        if (part["keys"] != [q.key for q in replay.bench.queries[start:end]]
                or vectors.shape != (end - start, replay.images.size(1))
                or not (vectors.norm(dim=1) - 1).abs().lt(.02).all()):
            raise ValueError(f"Incorrect text archive rows {start}:{end}")
        parts.append(vectors)
    return F.normalize(torch.cat(parts).to(replay.images.device), dim=1)


@torch.no_grad()
def load_native(args, split):
    """Decode the deployable head on the same verified token cache as the previous ablations."""
    device = torch.device("cuda", torch.cuda.current_device())
    stage = native_stage(args)
    ckpt = load_tensor(stage / "adapter.pt")
    params, weights = ckpt["model_args"], ckpt["weights"]
    if (ckpt["dataset"] != args.dataset or params["architecture"] != "target_location"
            or params["variant"] != "native" or params["layer"] != 14):
        raise ValueError(f"Expected the native target-location checkpoint at {stage}")
    replay = load_replay(args.dataset, split, args.runs, args.data_root, device)
    upstream = load_tensor(args.runs / args.dataset / "sr_lka_tokens/train/sr_lka/adapter.pt")
    global_weights = upstream["weights"]["adapter"]
    if (ckpt["base_model"] != upstream["base_model"] or weights["global_head"].keys() != global_weights.keys()
            or not all(torch.equal(global_weights[k], v) for k, v in weights["global_head"].items())):
        raise ValueError("The cached edit-token head differs from the packaged native location head")
    if split == "train" and read_json(stage / "config.json")["train_scope"] != scope_signature(replay.bench):
        raise ValueError("Packaged native head and training archive use different scope")
    text = cached_text(args, split, replay, ckpt["base_model"])
    dual = TextViewHead(replay.images.size(1), params["rank"]).to(device).eval()
    dual.load_state_dict(weights["view_head"])
    query, gallery = base_view(replay, text, dual, params["beta"])
    coords = replay.images @ weights["basis"]["native"].to(device) + weights["basis"]["offset"].to(device)
    head = TargetLocation(replay.images.size(1), params["width"]).to(device).eval()
    head.load_state_dict(weights["location_head"])
    location = head(F.normalize(replay.edit, dim=1), text, coords[replay.refs])
    location *= params["weight"] / math.sqrt(params["width"])
    return NativeInputs(replay, text, coords, query, gallery, location)


def load_dino(args, split, replay, *, trained_config=None):
    """Read normalized CLS vectors by image ID; the archive's row order is immaterial."""
    path = dino_cache(args, split)
    config = read_json(path.parent / "config.json")
    complete = read_json(path.parent / "complete.json")
    if (config["dataset"] != args.dataset or config["split"] != split or config["limit_images"]
            or config["inputs"] != inputs_signature(args, replay.bench)
            or complete != {"rows": len(replay.names), "sha256": digest_file(path)}):
        raise ValueError(f"DINO cache identity differs from the published split: {path}")
    if split == "val":
        train = trained_config if trained_config is not None else read_json(dino_cache(args, "train").parent / "config.json")
        if any(config[k] != train[k] for k in ("model", "source", "precision", "packages")):
            raise ValueError("The DINO extractor or checkpoint differs across train and val")
    data = load_tensor(path)
    names, cls = data["ids"], data["cls"]
    by_name = {name: i for i, name in enumerate(names)}
    if (len(by_name) != len(names) or set(names) != set(replay.names)
            or cls.shape != (len(names), 1024)):
        raise ValueError(f"DINO cache does not cover the same images as the Qwen replay: {path}")
    rows = cls[[by_name[name] for name in replay.names]].to(replay.images.device, dtype=torch.float32)
    if not rows.isfinite().all() or not rows.norm(dim=1).gt(0).all():
        raise ValueError(f"Invalid DINO CLS vectors in {path}")
    return F.normalize(rows, dim=1)


def whiten(train, width):
    if width >= len(train) or width > train.size(1):
        raise ValueError("Too few training images or features for the requested PCA rank")
    return image_coordinates(train, width)


def rotation(source, target):
    """Orthogonal Procrustes for row vectors, from source coordinates to target coordinates."""
    u, _, vh = torch.linalg.svd((source.T @ target).double(), full_matrices=False)
    return (u @ vh).to(source.dtype)


def fit_maps(native, dino):
    qwen = native.coords
    center, proj = whiten(dino, qwen.size(1))
    z = (dino - center) @ proj
    # Whitened paired cross-covariance contains both the rotation and its per-axis agreement.
    u, corr, vh = torch.linalg.svd((z.T @ qwen / len(z)).double(), full_matrices=False)
    true = (u @ vh).float()
    corr = corr.clamp(0., 1.)
    # Interpolate near 50:50 on shared axes, stay near the native evidence on weak axes.
    share = (vh.T @ torch.diag(corr / (1. + corr)) @ vh).float()
    order = torch.randperm(len(z), generator=torch.Generator().manual_seed(42)).to(z.device)
    shuffled = rotation(z[order], qwen[order.roll(1)])
    ref, target = native.replay.refs, native.replay.objective.target
    change = F.normalize(z[target] - z[ref], dim=1)
    q_change = F.normalize(qwen[target] - qwen[ref], dim=1)
    edit = rotation(change, q_change)
    return dict(center=center, proj=proj, same_image=true, shuffled=shuffled, edit=edit,
                shared_weight=share, correlations=corr.float())


def pair_diagnostic(native, coords):
    """Compare the two possible assignments of two same-reference edits to their labeled images."""
    bench = native.replay.bench
    by_ref = defaultdict(list)
    for i, q in enumerate(bench.queries):
        by_ref[(q.category, q.reference)].append(i)
    pairs = [(a, b) for group in by_ref.values() for a, b in combinations(group, 2)
             if bench.queries[a].target != bench.queries[b].target
             and bench.queries[a].caption != bench.queries[b].caption]
    if not pairs:
        return dict(groups=0)
    by_name = {name: i for i, name in enumerate(native.replay.names)}
    dev = coords.device
    targets = torch.tensor([by_name[q.target] for q in bench.queries], device=dev)
    total_both, total_sum = 0, 0
    margin_sum = 0.
    for ab in torch.tensor(pairs, device=dev).split(256):
        a, b = ab.unbind(1)
        ta, tb = targets[a], targets[b]
        gdiff = native.base_gallery[ta] - native.base_gallery[tb]
        zdiff = coords[ta] - coords[tb]
        ma = (native.base_query[a] * gdiff).sum(1) + (native.location[a] * zdiff).sum(1)
        mb = -(native.base_query[b] * gdiff).sum(1) - (native.location[b] * zdiff).sum(1)
        total_both += int(((ma > 0) & (mb > 0)).sum())
        total_sum += int(((ma + mb) > 0).sum())
        margin_sum += (ma + mb).sum().item()
    return dict(groups=len(pairs), both_correct=total_both, sum_correct=total_sum,
                both_pct=100 * total_both / len(pairs), mean_cross_margin=margin_sum / len(pairs))


def validation_geometry(native, z, maps, train_names):
    by_name = {name: i for i, name in enumerate(native.replay.names)}
    dev = z.device
    unseen = torch.tensor([name not in train_names for name in native.replay.names], device=dev)
    r = native.replay.refs
    t = torch.tensor([by_name[q.target] for q in native.replay.bench.queries], device=dev)
    ix = unseen[r] & unseen[t] & (r != t)
    if not ix.any():
        raise ValueError("No unseen labeled edit pairs to assess displacement alignment")
    q = native.coords
    result = dict(unseen_images=int(unseen.sum()), unseen_edits=int(ix.sum()))
    for key in ("same_image", "shuffled", "edit"):
        aligned = z @ maps[key]
        result[key] = dict(point_cosine=F.cosine_similarity(aligned[unseen], q[unseen]).mean().item(),
                           edit_cosine=F.cosine_similarity((aligned[t] - aligned[r])[ix],
                                                          (q[t] - q[r])[ix]).mean().item())
    return result


@torch.no_grad()
def run(args):
    ds = args.dataset
    stage = native_stage(args)
    official_path = stage.parents[1] / "eval/sr_lka/val/all/metrics.json"
    official = read_json(official_path)
    output = args.runs / "_checks/platonic_transfer" / ds
    config = dict(dataset=ds, seed=42, protocol=PROTOCOL, source=digest_file(Path(__file__)),
                  adapter=digest_file(stage / "adapter.pt"), official=digest_file(official_path),
                  dino={s: digest_file(dino_cache(args, s)) for s in ("train", "val")})
    with stage_directory(output, config, args.clean, 0):
        if (output / "summary.json").is_file():
            print(f"Completed comparison: {output / 'summary.json'}", flush=True)
            return
        train = load_native(args, "train")
        maps = fit_maps(train, load_dino(args, "train", train.replay))
        train_names = set(train.replay.names)
        save_tensor(output / "maps.pt", {k: v.cpu() for k, v in maps.items()})
        del train
        val = load_native(args, "val")
        bench = val.replay.bench
        if (official["scope_sha256"] != scope_signature(bench) or official["protocol"] != PROTOCOL
                or official["partial"] or official["queries"] != len(bench.queries)):
            raise ValueError("Stored raw-image evaluation belongs to a different validation protocol")
        dino = load_dino(args, "val", val.replay)
        z = (dino - maps["center"]) @ maps["proj"]
        aligned = z @ maps["same_image"]
        edit = z @ maps["edit"]
        shuffled = z @ maps["shuffled"]
        arms = dict(native=val.coords, paired_replace=aligned, shuffled_replace=shuffled,
                    paired_half=(val.coords + aligned) * .5, shuffled_half=(val.coords + shuffled) * .5,
                    edit_half=(val.coords + edit) * .5,
                    shared_axes=val.coords + (aligned - val.coords) @ maps["shared_weight"])
        summary = dict(official_raw=official["metrics"], protocol=PROTOCOL,
                       geometry=validation_geometry(val, z, maps, train_names), arms={})
        reference = []
        for name, coords in arms.items():
            rank_path = output / f"ranks_{name}.json"
            if rank_path.exists():
                ranks = read_json(rank_path)
                arm = summarize(ds, ranks)
            else:
                ranks = []
                arm = score_replay(val.replay, lambda rows: val.scores(rows, coords), records=ranks)
                write_json(rank_path, ranks)
            if name == "native":
                reference = ranks
            arm["compared_with_native"] = effects(bench, ranks, reference)
            arm["cutoff_changes"] = paired_cutoffs(ds, reference, ranks)
            arm["same_reference_pairs"] = pair_diagnostic(val, coords)
            summary["arms"][name] = arm
            print(ds, name, arm["metrics"], arm["compared_with_native"], flush=True)
        write_json(output / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--dino-root", type=Path, help="Feature root containing dataset/split/features.pt")
    parser.add_argument("--clean", action="store_true")
    run(parser.parse_args())
