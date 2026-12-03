"""Measure the held-out contribution of layer-14 edits and terminals to a fixed layer-28 train-gallery readout."""

import argparse
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from metrics import scope_signature
from runtime import digest_file, inputs_signature, read_json, save_tensor, stage_directory, write_json
from sr_lka.cache import _ranges
from sr_lka.cache_layer_edits import cache_directory, load_layer_edits
from sr_lka.edit_plane import _scaled_blocks
from sr_lka.probe_geometry import SEED, candidate_panels, read_rows, summarize
from sr_lka.probe_readout import RidgeDesign, read_query_states, reference_split, retrieval, shuffle_by_category
from sr_lka.provenance import package_sources


def held_cka(middle, final, held):
    """Centered linear CKA (Kornblith et al., ICML 2019), with within-category permutation controls."""
    def gram(value):
        centered = value - value.mean(0)
        matrix = (centered @ centered.T).double()
        scale = matrix.norm()
        if not torch.isfinite(scale) or scale <= 0:
            raise ValueError("CKA requires nonconstant held-out features")
        return matrix / scale

    left, right = gram(middle), gram(final)
    rng = random.Random(SEED)
    null = []
    for _ in range(32):
        order = torch.tensor(shuffle_by_category(held, rng), device=right.device)
        null.append(float((left * right[order[:, None], order[None, :]]).sum()))
    return dict(centered_linear_cka=float((left * right).sum()), permuted_mean=float(np.mean(null)),
                permuted_values=null, permutations=len(null), samples=len(held))


def make_predictions(q0, reference, text28, terminal28, layer14, fit_target, fit, held, rank, ridge):
    # Scale each input block using fit rows so native edit-HS magnitudes cannot swamp unit embeddings.
    n = len(fit)
    raw, fit_context, center, scale = _scaled_blocks((q0, reference, text28), n)
    held_context = (raw[n:] - center) / scale
    design = RidgeDesign(fit_context, ridge)
    response = fit_target - q0[:n]
    fitted, predicted = design.predict(response, held_context, rank)
    baseline, residual = q0[n:] + predicted, response - fitted
    predictions = {"frozen_base": q0[n:].cpu(), "layer28": baseline.cpu()}
    geometry = {}
    rng = random.Random(SEED)
    for kind, final in tqdm([("edit", text28), ("terminal", terminal28)], desc="Fit conditional layer-14 readouts"):
        middle = layer14[kind]
        expected_fit, expected_held = design.predict(middle[:n], held_context)
        xfit, xheld = middle[:n] - expected_fit, middle[n:] - expected_held
        # Held labels never enter the conditional fit. Aggregate R² compares to the fit-mean predictor.
        error = xheld.double().square().sum()
        denominator = (middle[n:].double() - middle[:n].mean(0).double()).square().sum()
        if denominator <= 0 or not torch.isfinite(error):
            raise ValueError(f"Undefined held-out R-squared for {kind}")
        fit_order = shuffle_by_category(fit, rng)
        held_order = shuffle_by_category(held, rng)
        name = f"layer14_{kind}"
        for arm, x, new_x in [(name, xfit, xheld), (name + "_shuffled", xfit[fit_order], xheld[held_order])]:
            _, correction = RidgeDesign(x, ridge).predict(residual, new_x, rank)
            predictions[arm] = (baseline + correction).cpu()
        geometry[kind] = dict(r2_vs_fit_mean=float(1-error/denominator),
                              r2_condition="layer28 query, reference, and layer28 edit mean",
                              same_position_cka=held_cka(middle[n:], final[n:], held),
                              fit_residual_donor_positions=fit_order, held_residual_donor_positions=held_order)
    return predictions, geometry


def fit_readouts(args, cache, identity, bench, rows, nfit, images, lookup, dest):
    width, hidden = identity["batch_size"], identity["hidden_size"]
    keys = [q.key for q in bench.queries]
    q0, text, empty = read_query_states(cache / "raw/queries", bench.queries, rows, width, hidden)
    terminal = read_rows(cache / "raw/queries", "terminal", keys, rows,
                         _ranges(len(keys), width), (hidden,))
    ids, mid_terminal, mid_text, metadata = load_layer_edits(args.output_root, args.dataset, "train", 14, bench)
    if ids != keys or metadata["native_source_sha256"] != digest_file(cache / "config.json"):
        raise ValueError("The intermediate states and layer-28 training cache do not share an input population")
    selected = [bench.queries[i] for i in rows]
    fit, held = selected[:nfit], selected[nfit:]
    mid = dict(edit=mid_text[rows].to(args.device), terminal=mid_terminal[rows].to(args.device, torch.float32))
    preds, geometry = make_predictions(
        F.normalize(q0.to(args.device), dim=1), images[[lookup[q.reference] for q in selected]],
        text.to(args.device), terminal.to(args.device), mid, images[[lookup[q.target] for q in fit]],
        fit, held, args.rank, args.ridge)
    save_tensor(dest, dict(ids=[q.key for q in held], predictions=preds, geometry=geometry,
                           empty_layer28_edits=empty))


def score(args, bench, names, images, lookup, rows, nfit, packed, dest):
    held = [bench.queries[i] for i in rows[nfit:]]
    keys = [q.key for q in held]
    if keys != packed["ids"]:
        raise ValueError("Saved readouts do not match held-out query IDs")
    predictions = {key: v.to(args.device) for key, v in packed["predictions"].items()}
    target = images[[lookup[q.target] for q in held]]
    scores, gallery = retrieval(bench, names, images, held, predictions, target)
    # Use each reference's native nearest image, excluding itself and all its known targets.
    nearest = candidate_panels(bench, names, images, rows[nfit:], lookup, 1)["reference_nearest"].flatten()
    differences = target - images[nearest.to(images.device)]
    for arm, pred in predictions.items():
        margin = (F.normalize(pred, dim=1) * differences).sum(1).cpu().numpy()
        scores[arm].update(nearest_margin=margin, nearest_win=(margin > 0).astype(float))
    stats = {arm: summarize([values])["metrics"] for arm, values in scores.items()}
    pairs = [("layer28", "frozen_base")]
    for kind in ("edit", "terminal"):
        real = f"layer14_{kind}"
        pairs.extend([(real, "layer28"), (real + "_shuffled", "layer28"), (real, real + "_shuffled")])
    effects = {}
    for a, b in tqdm(pairs, desc="Bootstrap paired references"):
        delta = {k: scores[a][k] - scores[b][k] for k in scores[a]}
        effects[f"{a}_minus_{b}"] = summarize([delta])["metrics"]
    records = [dict(key=q.key, reference=q.reference, category=q.category, target=q.target,
                    nearest_eligible=names[j]) for q, j in zip(held, nearest.tolist(), strict=True)]
    for i, row in enumerate(records):
        row["scores"] = {arm: dict(rank=int(v["rank"][i]), nearest_margin=float(v["nearest_margin"][i]))
                         for arm, v in scores.items()}
    write_json(dest / "heldout.json", records)
    fit_targets = {bench.queries[i].target for i in rows[:nfit]}
    write_json(dest / "summary.json", dict(
        dataset=args.dataset, split="train-reference-holdout", fit=nfit, heldout=len(held), gallery=gallery,
        held_targets_seen_as_fit_targets=sum(q.target in fit_targets for q in held),
        geometry=packed["geometry"], empty_edits=packed["empty_layer28_edits"], metrics=stats, comparisons=effects,
        bootstrap=dict(seed=SEED, draws=1000, unit="one query per independent held-out reference"),
        interpretation="Point estimates and intervals condition on this single fit and shuffle. Rank changes are "
                       "arm minus control (negative improves rank); MRR, recall fractions and cosine margins "
                       "improve when positive. Ranks use the cached training endpoints in each original category "
                       "and exclude other known targets for that reference. CKA uses centered Gram matrices on "
                       "unaltered held-out features, not similarity to the target. This is not official validation."))
    for label in ("layer14_edit_minus_layer28", "layer14_terminal_minus_layer28"):
        print(f"{label}: ΔMRR {effects[label]['mrr']}, Δmargin {effects[label]['nearest_margin']}", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["fashioniq", "cirr"], required=True)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--fit", type=int, default=4096)
    parser.add_argument("--heldout", type=int, default=1024)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if args.heldout < 2 or not 1 <= args.rank < args.fit or not math.isfinite(args.ridge) or args.ridge <= 0:
        parser.error("Require heldout >= 2, 1 <= rank < fit, and a positive finite ridge penalty")
    bench = load_split(args.data_root, args.dataset, "train", show_progress=True)
    rows, nfit, _ = reference_split(bench.queries, args.fit, args.heldout)
    if (nfit != args.fit or len(rows)-nfit != args.heldout
            or len({bench.queries[i].reference for i in rows}) != len(rows)):
        raise ValueError("The requested independent reference groups are unavailable")
    cache = args.output_root / args.dataset / "main/cache/sr_lka/layer-28/all"
    identity = read_json(cache / "config.json")
    if (identity["kind"] != "sr_lka_raw" or identity["layer"] != 28 or args.rank > identity["hidden_size"]
            or identity["inputs"] != inputs_signature(args, bench)):
        raise ValueError("Unexpected native training cache, scope, rank or layer")
    mid_cache = cache_directory(args.output_root, args.dataset, "train", 14)
    config = dict(dataset=args.dataset, split="train", seed=SEED, rank=args.rank, ridge=args.ridge,
                  fit_query_ids=[bench.queries[i].key for i in rows[:nfit]],
                  heldout_query_ids=[bench.queries[i].key for i in rows[nfit:]],
                  device=args.device, full_scope=scope_signature(bench), layer28=digest_file(cache / "config.json"),
                  layer14_verified=digest_file(mid_cache / "verified.json"),
                  source=package_sources("probe_two_layer_geometry.py", "probe_readout.py", "probe_geometry.py",
                                         "cache_layer_edits.py", "edit_plane.py", "cache.py", "mining.py"))
    dest = args.output_root / "two_layers_14_28/geometry" / args.dataset
    with stage_directory(dest, config, args.clean, 0):
        if (dest / "summary.json").is_file():
            print(f"Completed: {dest}", flush=True)
            return
        names = list(dict.fromkeys(name for q in bench.queries for name in (q.reference, q.target)))
        lookup = {name: i for i, name in enumerate(names)}
        images = read_rows(cache / "image_summaries", "embedding", names, list(range(len(names))),
                           _ranges(len(names), identity["batch_size"]), (identity["hidden_size"],))
        images = F.normalize(images.to(args.device), dim=1)
        path = dest / "heldout_predictions.pt"
        if not path.is_file():
            fit_readouts(args, cache, identity, bench, rows, nfit, images, lookup, path)
        packed = torch.load(path, map_location="cpu", weights_only=True)
        score(args, bench, names, images, lookup, rows, nfit, packed, dest)
        print(f"Wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
