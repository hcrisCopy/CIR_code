"""Can a linear readout of frozen CIR features predict the old head's ranking gradient?"""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm

from metrics import PROTOCOL, scope_signature
from runtime import digest_file, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.gallery_metric import deltas, paired_cutoffs
from sr_lka.experiments.replay import load_replay, score_replay
from sr_lka.features import load_tensor


STEPS = (0., .0625, .125, .25, .5, 1., 2.)
VARIANTS = ("target", "shuffled_gradient", "gradient")


def split_references(train, fraction):
    refs = sorted({q.reference for q in train.bench.queries})
    perm = torch.randperm(len(refs), generator=torch.Generator().manual_seed(42)).tolist()
    count = max(1, round(fraction * len(refs)))
    if count >= len(refs):
        raise ValueError("The fit partition must retain at least one reference image")
    heldout = {refs[i] for i in perm[:count]}
    calibration = torch.tensor([q.reference in heldout for q in train.bench.queries], device=train.refs.device)
    return torch.where(~calibration)[0], torch.where(calibration)[0]


def within_reference_shuffle(train, fit):
    groups = defaultdict(list)
    fit_ids = fit.tolist()
    for i, row in enumerate(fit_ids):
        query = train.bench.queries[row]
        groups[(query.category, query.reference)].append(i)
    permutation = torch.arange(len(fit))
    rng = torch.Generator().manual_seed(42)
    for indices in groups.values():
        group = torch.tensor(indices)
        if len(group) > 1:
            permuted = group[torch.randperm(len(group), generator=rng)]
            permutation[permuted] = permuted.roll(1)
    return permutation.to(fit.device)


def inputs(replay):
    return torch.cat((F.normalize(replay.edit.float(), dim=1), replay.images[replay.refs]), dim=1)


def gradient_labels(train, fit, temperature):
    # Up to the constant 1 / temperature, this is the negative CE gradient w.r.t. the query.
    objective = train.objective
    labels = []
    for rows in tqdm(fit.split(128), desc="Compute fit-gallery gradients"):
        allowed = objective.allowed[objective.category[rows]]
        blocked = objective.blocked[rows]
        row, slot = torch.where(blocked >= 0)
        allowed[row, blocked[row, slot]] = False
        scores = (train.queries[rows] @ train.images.T) / temperature
        probabilities = scores.masked_fill(~allowed, -torch.inf).softmax(1)
        labels.append(train.images[objective.target[rows]] - probabilities @ train.images)
    return torch.cat(labels)


def fit_geometry(design, strength):
    mean = design.mean(0)
    x = (design - mean).double()
    gram = x.T @ x
    ridge = strength * gram.diagonal().mean()
    gram.diagonal().add_(ridge)
    return mean, x, torch.linalg.cholesky(gram), float(ridge)


def reduced_rank_ridge(x_mean, centered, chol, y, rank):
    # Minimize ||Y-XW||^2 + ridge*||W||^2 subject to rank(W)<=rank, with a free intercept.
    y_mean = y.mean(0)
    white = torch.linalg.solve_triangular(chol, centered.T @ (y - y_mean).double(), upper=False)
    if rank > min(white.shape):
        raise ValueError("Requested prediction rank exceeds the training feature dimensions")
    eigenvalues, right = torch.linalg.eigh(white.T @ white)
    right = right[:, -rank:].contiguous()
    left = torch.linalg.solve_triangular(chol.T, white @ right, upper=True)
    return dict(x_mean=x_mean.float(), y_mean=y_mean.float(), left=left.float(), right=right.T.contiguous().float(),
                retained_energy=float(eigenvalues[-rank:].sum() / eigenvalues.sum().clamp_min(1e-15)))


def predicted_tangent(state, design, old):
    predicted = ((design - state["x_mean"]) @ state["left"]) @ state["right"] + state["y_mean"]
    return predicted - (predicted * old).sum(1, keepdim=True) * old


def training_step(train, rows, correction, temperature):
    totals = train.queries.new_zeros(len(STEPS), dtype=torch.float64)
    for batch in tqdm(torch.arange(len(rows), device=rows.device).split(128), desc="Calibrate step"):
        selected = rows[batch]
        native, direction = train.queries[selected], correction[batch]
        scores, changes = native @ train.images.T, direction @ train.images.T
        for i, step in enumerate(STEPS):
            scaled = scores
            if step:
                norm = (native + step * direction).norm(dim=1, keepdim=True)
                scaled = (scores + step * changes) / norm
            totals[i] += train.objective.loss_from_scores(scaled, selected, temperature).double()
    values = (totals / len(rows)).tolist()
    if not torch.isfinite(totals).all():
        raise FloatingPointError("Nonfinite calibration loss")
    # STEPS is sorted, so exact ties select the smaller correction.
    return STEPS[values.index(min(values))], list(zip(STEPS, values))


def run(args):
    root = args.runs / args.dataset / "sr_lka_tokens"
    reference = root / "eval/sr_lka/val/all/metrics.json"
    src = Path(__file__)
    config = dict(dataset=args.dataset, seed=42, rank=args.rank, ridge=args.ridge,
                  calibration=args.calibration, steps=list(STEPS), temperature=args.temperature,
                  protocol=PROTOCOL, source=digest_file(src), replay=digest_file(src.with_name("replay.py")),
                  old_head=digest_file(root / "train/sr_lka/adapter.pt"), official=digest_file(reference))
    dest = args.runs / "_checks/upgrade_errors" / args.dataset
    device = torch.device("cuda:0")
    with stage_directory(dest, config, args.clean, 0):
        if (dest / "summary.json").is_file():
            print(read_json(dest / "summary.json"), flush=True)
            return
        train = load_replay(args.dataset, "train", args.runs, args.data_root, device)
        fit, calibration = split_references(train, args.calibration)
        shuffled = within_reference_shuffle(train, fit)
        gradients = gradient_labels(train, fit, args.temperature)
        features = inputs(train)
        xmean, xfit, chol, ridge = fit_geometry(features[fit], args.ridge)
        summary = dict(train_scope=scope_signature(train.bench), fit_queries=len(fit),
                       calibration_queries=len(calibration), fit_references=train.refs[fit].unique().numel(),
                       calibration_references=train.refs[calibration].unique().numel(),
                       shuffled_queries=int(shuffled.ne(torch.arange(len(fit), device=device)).sum()),
                       ridge_raw_gram=ridge, variants={})
        write_json(dest / "split.json", dict(fit=[train.bench.queries[i].key for i in fit.tolist()],
                                             calibration=[train.bench.queries[i].key for i in calibration.tolist()]))
        labels = {"gradient": gradients, "shuffled_gradient": gradients[shuffled],
                  "target": train.images[train.objective.target[fit]]}
        for name in VARIANTS:
            path = dest / name
            if (path / "model.pt").is_file():
                continue
            projection = reduced_rank_ridge(xmean, xfit, chol, labels[name], args.rank)
            direction = predicted_tangent(projection, features[calibration], train.queries[calibration])
            step, losses = training_step(train, calibration, direction, args.temperature)
            print(name, "training calibration", step, losses, flush=True)
            save_tensor(path / "model.pt", dict(projection=projection, step=step, calibration_losses=losses))
        del train, features, gradients, labels, xfit, chol
        val = load_replay(args.dataset, "val", args.runs, args.data_root, device)
        official = read_json(reference)
        if (official["scope_sha256"] != scope_signature(val.bench) or official["partial"]
                or official["queries"] != len(val.queries) or official["protocol"] != PROTOCOL):
            raise ValueError("Official validation benchmark differs from the replay scope")
        ranks = []
        baseline = score_replay(val, lambda rows: val.queries[rows] @ val.images.T, records=ranks)
        summary.update(val_scope=scope_signature(val.bench), replay=baseline, official=official["metrics"],
                       replay_minus_official=deltas(baseline["metrics"], official["metrics"]))
        write_json(dest / "baseline_ranks.json", ranks)
        vfeatures = inputs(val)
        for name in VARIANTS:
            path = dest / name
            if not (path / "results.json").exists():
                model = load_tensor(path / "model.pt")
                state = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in model["projection"].items()}
                step = model["step"]
                direction = predicted_tangent(state, vfeatures, val.queries)
                vectors = F.normalize(val.queries + step * direction, dim=1) if step else val.queries
                new_ranks = []
                result = score_replay(val, lambda rows: vectors[rows] @ val.images.T, records=new_ranks)
                write_json(path / "ranks.json", new_ranks)
                write_json(path / "results.json", dict(validation=result, delta=deltas(result["metrics"], baseline["metrics"]),
                                                       changes=paired_cutoffs(args.dataset, ranks, new_ranks), step=step,
                                                       calibration_losses=model["calibration_losses"],
                                                       retained_energy=state["retained_energy"]))
            summary["variants"][name] = read_json(path / "results.json")
            print(name, summary["variants"][name]["validation"]["metrics"], flush=True)
        write_json(dest / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["fashioniq", "cirr"], required=True)
    parser.add_argument("--rank", type=int, default=96)
    parser.add_argument("--ridge", type=float, default=1.)
    parser.add_argument("--calibration", type=float, default=.15)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if not 0 < args.calibration < 1 or min(args.rank, args.ridge, args.temperature) <= 0:
        parser.error("Invalid calibration fraction, dimensions, regularization, or temperature")
    with torch.no_grad():
        run(args)
