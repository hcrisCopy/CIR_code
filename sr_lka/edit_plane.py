"""Fit an edit's angle in the reference/query plane and test what remains outside.

The tangent projection is the unit-sphere projection also used in sphere_transfer.
The compact regression factors follow the reduced-rank ridge objective in probe_readout.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from metrics import PROTOCOL, scope_signature, summarize as official_metrics
from runtime import digest_file, read_json, stage_directory, write_json
from sr_lka.cache import _ranges
from sr_lka.probe_geometry import SEED, read_rows, summarize as bootstrap_means
from sr_lka.probe_readout import RidgeDesign, read_query_states, reference_split, retrieval
from sr_lka.provenance import package_sources
from sr_lka.summarize_experiments import ENDPOINTS, paired_effect


def _scaled_blocks(blocks, nfit):
    center = torch.cat([x[:nfit].mean(0) for x in blocks])
    scales = []
    for x in blocks:
        fit = x[:nfit]
        scale = (fit - fit.mean(0)).norm(dim=1).mean()
        # A constant training feature contributes only to the affine intercept.
        scales.append(torch.where(scale > 0, scale, torch.ones_like(scale)).expand(x.size(1)))
    scale = torch.cat(scales)
    raw = torch.cat(blocks, dim=1)
    return raw, (raw[:nfit] - center) / scale, center, scale


def _ridge_prediction(design, response, raw_eval, center_x, scale_x, rank=None):
    mean_y = response.mean(0)
    if design is None:
        return mean_y.expand(len(raw_eval), -1), mean_y.numel()
    y = response - mean_y
    x = design.x
    if design.dual:
        slope = x.T @ torch.cholesky_solve(y, design.factor)
    else:
        slope = torch.cholesky_solve(x.T @ y, design.factor)
    # Fold centering and scaling into the fitted affine map. The compact head
    # can then score raw blocks without storing feature means or scales.
    offset = center_x + scale_x * design.mean
    if rank is None:
        weight = slope / scale_x[:, None]
        bias = mean_y - offset @ weight
        return raw_eval @ weight + bias, weight.numel() + bias.numel()
    scatter = y.T @ (x @ slope)
    _, axes = torch.linalg.eigh((scatter + scatter.T) * 0.5)
    right = axes[:, -rank:].T.contiguous()
    left = (slope @ right.T) / scale_x[:, None]
    bias = mean_y - (offset @ left) @ right
    return (raw_eval @ left) @ right + bias, left.numel() + right.numel() + bias.numel()


def _plane_part(coefficients, q, v):
    return coefficients[:, :1] * q + coefficients[:, 1:] * v


def _outside(x, q, v):
    return x - (x * q).sum(1, keepdim=True) * q - (x * v).sum(1, keepdim=True) * v


@torch.inference_mode()
def edit_plane_predictions(q0, r, text, target_fit, nfit, rank=32, ridge=1.0):
    """Fit using only training targets. Return held-out query vectors and JSON metadata."""
    if (q0.ndim != 2 or r.shape != q0.shape or text.ndim != 2 or len(text) != len(q0)
            or not 2 <= nfit < len(q0) or target_fit.shape != (nfit, q0.size(1))
            or not 1 <= rank <= min(nfit - 1, q0.size(1)) or not math.isfinite(ridge) or ridge <= 0):
        raise ValueError("Invalid edit-plane features, training count, rank or ridge penalty")
    for x in (q0, r, target_fit):
        if not x.isfinite().all() or x.norm(dim=1).eq(0).any():
            raise ValueError("Expected finite, nonzero native embeddings")
    if not text.isfinite().all():
        raise ValueError("Expected finite edit-token means")
    q, ref, target = (F.normalize(x.float(), dim=1) for x in (q0, r, target_fit))
    cosine = (q * ref).sum(1, keepdim=True).clamp(-1, 1)
    away = cosine * q - ref
    away = away - (away * q).sum(1, keepdim=True) * q
    sine = away.norm(dim=1, keepdim=True)
    has_tangent = sine > 1e-6
    # Collinear q and r span only the q axis; there is no identifiable edit direction.
    v = torch.where(has_tangent, away / sine.clamp_min(1e-6), 0.)
    theta = torch.atan2(sine, cosine)
    qf, vf, qe, ve = q[:nfit], v[:nfit], q[nfit:], v[nfit:]
    coordinates = torch.stack(((target * qf).sum(1), (target * vf).sum(1)), dim=1)
    exterior = target - _plane_part(coordinates, qf, vf)
    constant = coordinates.mean(0, keepdim=True)
    outputs = dict(frozen_base=q0[nfit:], edit_extrapolation=2 * q0[nfit:] - r[nfit:],
                   plane_constant=_plane_part(constant, qe, ve))
    counts = dict(frozen_base=0, edit_extrapolation=0, plane_constant=constant.numel())
    for name, blocks in (("plane_theta", [theta]), ("plane_context", [theta, q, ref, text.float()])):
        raw, fit, center, scale = _scaled_blocks(blocks, nfit)
        design = RidgeDesign(fit, ridge) if (fit - fit.mean(0)).abs().max() > 0 else None
        coeff, counts[name] = _ridge_prediction(design, coordinates, raw[nfit:], center, scale)
        outputs[name] = _plane_part(coeff, qe, ve)
        if name == "plane_context":
            correction, outside_count = _ridge_prediction(design, exterior, raw[nfit:], center, scale, rank)
            outputs["plane_plus_outside"] = outputs[name] + _outside(correction, qe, ve)
            counts["plane_plus_outside"] = counts[name] + outside_count
            residual, counts["direct_residual"] = _ridge_prediction(design, target - qf, raw[nfit:], center, scale, rank)
            outputs["direct_residual"] = qe + residual
    for name in ("plane_constant", "plane_theta", "plane_context", "plane_plus_outside", "direct_residual"):
        if not outputs[name].isfinite().all() or outputs[name].norm(dim=1).le(1e-12).any():
            raise ValueError(f"{name} predicted a nonfinite or undefined query direction")
        outputs[name] = F.normalize(outputs[name], dim=1)
    metadata = dict(rank=rank, ridge=ridge, fit_rows=nfit, eval_rows=len(qe),
                    input_width=raw.size(1), output_width=q.size(1),
                    compact_head_scalars=counts, constant_coefficients=constant.flatten().tolist(),
                    fit_mean_plane_target_energy=float(coordinates.square().sum(1).mean()),
                    fit_collinear=int((~has_tangent[:nfit]).sum()), eval_collinear=int((~has_tangent[nfit:]).sum()),
                    feature_scaling="Each block centered and divided by its fitting mean centered row norm.",
                    coefficient_count="Affine weights and bias; rank-k uses input-by-k and k-by-output factors plus an output bias. Feature normalization is folded into the weights; no train rows are needed to score.")
    return outputs, metadata


def _comparisons(names):
    pairs = [(name, "frozen_base") for name in names if name != "frozen_base"]
    pairs += [("plane_context", other) for other in ("plane_constant", "plane_theta", "edit_extrapolation")]
    pairs += [("plane_plus_outside", other) for other in ("plane_context", "direct_residual")]
    return pairs


def _holdout_scores(bench, rows, outputs, names, images, target, dest):
    path = dest / "scores/train-holdout.json"
    if not path.is_file():
        scores, gallery = retrieval(bench, names, images, rows, outputs, target)
        arms = {name: {k: values.tolist() for k, values in arm.items()} for name, arm in scores.items()}
        write_json(path, dict(ids=[q.key for q in rows], gallery=gallery, arms=arms))
    saved = read_json(path)
    if saved["ids"] != [q.key for q in rows] or set(saved["arms"]) != set(outputs):
        raise ValueError("Saved holdout rankings disagree with this experiment")
    scores = {name: {k: np.array(v) for k, v in arm.items()} for name, arm in saved["arms"].items()}
    metrics = {name: bootstrap_means([arm])["metrics"] for name, arm in scores.items()}
    effects = {}
    for a, b in _comparisons(scores):
        paired = {k: v - scores[b][k] for k, v in scores[a].items()}
        effects[f"{a}_minus_{b}"] = bootstrap_means([paired])["metrics"]
    return metrics, effects, saved["gallery"]


def _val_scores(bench, outputs, images, dest):
    from sr_lka.math_val_cache import rank_vectors

    endpoints = ENDPOINTS[bench.dataset]
    labels = [key for key, _, _ in endpoints]
    labels.append(f"mean({','.join(labels)})")
    keys = [(q.key, q.category) for q in bench.queries]
    metrics, hits, effects = {}, {}, {}
    for name, query in tqdm(outputs.items(), desc="Rank full val edit-plane arms"):
        path = dest / "rankings" / f"{name}.json"
        if not path.is_file():
            write_json(path, rank_vectors(bench, query, images))
        rows = read_json(path)
        if [(r["key"], r["category"]) for r in rows] != keys:
            raise ValueError(f"Saved validation rankings differ for {name}")
        metrics[name] = official_metrics(bench.dataset, rows)
        hits[name] = np.array([[row[field] <= k for _, field, k in endpoints] for row in rows], dtype=np.int8)
    for a, b in tqdm(_comparisons(outputs), desc="Bootstrap edit-plane differences"):
        diff = paired_effect(bench.queries, hits[a] - hits[b], 2000, labels)
        for k in labels:
            expected = metrics[a]["metrics"][k] - metrics[b]["metrics"][k]
            if not np.isclose(diff[k]["delta_pp"], expected, atol=1e-8):
                raise ValueError(f"Paired difference disagrees with official {k} for {a}, {b}")
        effects[f"{a}_minus_{b}"] = diff
    return metrics, effects, {key: len(ids) for key, ids in bench.galleries.items()}


@torch.inference_mode()
def run(args):
    base = args.output_root / args.dataset / "main"
    cache = base / "cache/sr_lka/layer-28/all"
    identity = read_json(cache / "config.json")
    if identity["kind"] != "sr_lka_raw" or identity["layer"] != 28:
        raise ValueError("Expected the native layer-28 training cache")
    train = load_split(args.data_root, args.dataset, "train")
    if args.fit_all:
        selected = list(range(len(train.queries)))
        nfit = len(selected)
    else:
        selected, nfit, _ = reference_split(train.queries, args.fit, args.heldout)
    fit = [train.queries[i] for i in selected[:nfit]]
    if args.scope == "val":
        selected = selected[:nfit]
        eval_bench = load_split(args.data_root, args.dataset, "val")
        evaluation = eval_bench.queries
    else:
        evaluation = [train.queries[i] for i in selected[nfit:]]
        if {q.reference for q in fit} & {q.reference for q in evaluation}:
            raise ValueError("Training holdout shares fitting references")
    config = dict(dataset=args.dataset, scope=args.scope, seed=SEED, rank=args.rank, ridge=args.ridge,
                  fit_all=args.fit_all, fit_ids=[q.key for q in fit], evaluation_ids=[q.key for q in evaluation],
                  train_cache=digest_file(cache / "config.json"), device=args.device,
                  source=package_sources("edit_plane.py", "probe_readout.py", "probe_geometry.py", "summarize_experiments.py"))
    label = f"{args.scope}-fit{'all' if args.fit_all else args.fit}"
    if args.scope == "train-holdout" and args.heldout != 1024:
        label += f"-held{args.heldout}"
    if args.rank != 32 or args.ridge != 1:
        label += f"-rank{args.rank}-ridge{args.ridge:g}"
    if args.scope == "val":
        config.update(protocol=PROTOCOL, scope_sha256=scope_signature(eval_bench),
                      val_cache=digest_file(base / "analysis/sr_lka/math-val-features/config.json"))
        config["source"].update(package_sources("math_val_cache.py"))
    dest = base / "analysis/sr_lka/edit-plane" / label
    with stage_directory(dest, config, args.clean, 0):
        if (dest / "summary.json").is_file():
            print(f"Completed: {dest}", flush=True)
            return
        names = list(dict.fromkeys(name for q in train.queries for name in (q.reference, q.target)))
        lookup = {name: i for i, name in enumerate(names)}
        width, hidden = identity["batch_size"], identity["hidden_size"]
        images = read_rows(cache / "image_summaries", "embedding", names, list(range(len(names))),
                           _ranges(len(names), width), (hidden,))
        images = F.normalize(images.to(args.device), dim=1)
        q0, text, empty = read_query_states(cache / "raw/queries", train.queries, selected, width, hidden)
        refs = images[[lookup[train.queries[i].reference] for i in selected]]
        if args.scope == "val":
            from sr_lka.math_val_cache import load_val_features
            raw_val, val_text, val_images, replay = load_val_features(args.output_root, args.dataset, eval_bench)
            q0, text = torch.cat((q0, raw_val)), torch.cat((text, val_text))
            val_refs = torch.stack([val_images[row.reference] for row in evaluation]).to(args.device)
            refs = torch.cat((refs, F.normalize(val_refs, dim=1)))
        targets = images[[lookup[q.target] for q in fit]]
        outputs, metadata = edit_plane_predictions(F.normalize(q0.to(args.device), dim=1), refs, text.to(args.device),
                                                    targets, nfit, args.rank, args.ridge)
        if args.scope == "val":
            outputs["frozen_base"] = raw_val
            metrics, effects, gallery = _val_scores(eval_bench, outputs, val_images, dest)
            if metrics["frozen_base"] != replay["result"]:
                raise ValueError("Full validation Base differs from the verified native replay")
            metadata["val_cache_parity"] = replay["parity"]
        else:
            held_targets = images[[lookup[q.target] for q in evaluation]]
            metrics, effects, gallery = _holdout_scores(train, evaluation, outputs, names, images, held_targets, dest)
        metadata["empty_training_text_query_ids"] = empty
        write_json(dest / "summary.json", dict(dataset=args.dataset, scope=args.scope, nfit=nfit, evaluated=len(evaluation),
                                               metrics=metrics, comparisons=effects, gallery=gallery, metadata=metadata))
        print(f"Wrote {dest / 'summary.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["cirr", "fashioniq"], required=True)
    parser.add_argument("--scope", choices=["val", "train-holdout"], required=True)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--fit", type=int, default=4096)
    parser.add_argument("--heldout", type=int, default=1024)
    parser.add_argument("--fit-all", action="store_true")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--ridge", type=float, default=1.)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if (args.fit_all and args.scope != "val") or args.fit < 2 or args.heldout < 1:
        parser.error("Use --fit-all only with --scope val. Require at least two fit rows and one holdout row.")
    run(args)
