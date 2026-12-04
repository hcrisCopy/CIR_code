"""Read-only audit of query-independent target popularity using only the original training split."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize
import torch
from torch.nn import functional as F

from data import load_split
from metrics import scope_signature
from runtime import digest_file
from sr_lka.features import image_names, load_tensor
from sr_lka.platonic.transfer import load_dino


def counts(ref, target, rows, n):
    return np.bincount(ref[rows], minlength=n), np.bincount(target[rows], minlength=n)


def describe(r, t, subset):
    r, t = r[subset], t[subset]
    return dict(reference=int((r > 0).sum()), target=int((t > 0).sum()), both=int(((r > 0) & (t > 0)).sum()),
                reference_only=int(((r > 0) & (t == 0)).sum()), target_only=int(((r == 0) & (t > 0)).sum()),
                union=int(((r + t) > 0).sum()), target_frequency=dict(sorted(Counter(t[t > 0].tolist()).items())),
                reference_frequency=dict(sorted(Counter(r[r > 0].tolist()).items())))


def folds_for_ids(names):
    # Use identical folds across feature sources. A shared FashionIQ product ID has one fold.
    return np.array([int.from_bytes(hashlib.sha256(("42:" + name).encode()).digest()[:8], "big") % 5
                     for name in names])


def crossfit_images(x, r, t, folds):
    # Class-balanced ridge regression. No image's own labels or features participate in its fit.
    device = x.device
    only_r, only_t = (r > 0) & (t == 0), (r == 0) & (t > 0)
    out = np.empty(len(x), dtype=np.float64)
    for fold in range(5):
        fit = np.flatnonzero((folds != fold) & (only_r | only_t))
        test = np.flatnonzero(folds == fold)
        pos = torch.as_tensor(only_t[fit], device=device)
        if not pos.any() or pos.all():
            raise ValueError("Insufficient images of both roles for disjoint fitting")
        w = .5 * torch.where(pos, 1 / pos.sum().float(), 1 / (~pos).sum().float())
        train = x[torch.as_tensor(fit, device=device)]
        mean = w @ train
        train = train - mean
        y = pos.float() * 2 - 1
        # Use the smaller primal or dual system. Both solve the same weighted objective.
        root = w.sqrt()
        z = root[:, None] * train
        penalty = .1 * z.square().sum() / z.size(1)
        if len(z) < z.size(1):
            gram = z @ z.T
            gram.diagonal().add_(penalty)
            beta = z.T @ torch.linalg.solve(gram, root * y)
        else:
            gram = z.T @ z
            gram.diagonal().add_(penalty)
            beta = torch.linalg.solve(gram, z.T @ (root * y))
        out[test] = ((x[torch.as_tensor(test, device=device)] - mean) @ beta).double().cpu().numpy()
    return out


def auc_report(score, r, t, pools):
    # Stratify the estimate by benchmark category. Bootstrap by unique image ID with
    # shared multiplicities across categories and features, preserving duplicate memberships.
    positive, negative = (t > 0) & (r == 0), (t == 0) & (r > 0)
    groups = dict(pooled=np.flatnonzero(positive | negative))
    groups.update({c: ix[(positive | negative)[ix]] for c, ix in pools.items()})
    prep = {}
    for k, ix in groups.items():
        ordered = ix[np.argsort(score[ix], kind="stable")]
        starts = np.r_[0, np.flatnonzero(np.diff(score[ordered])) + 1]
        if not len(ix) or not positive[ix].any() or not negative[ix].any():
            raise ValueError(f"No role contrast in {k}")
        prep[k] = (ordered, starts)
    def estimates(weights):
        vals = {}
        for k, (ix, starts) in prep.items():
            a = np.add.reduceat(weights[ix] * positive[ix], starts)
            b = np.add.reduceat(weights[ix] * negative[ix], starts)
            vals[k] = float(np.sum(a * (np.cumsum(b) - .5 * b)) / (a.sum() * b.sum()))
        vals["category_macro"] = float(np.mean([vals[c] for c in pools]))
        return vals
    values = estimates(np.ones(len(r)))
    rng = np.random.default_rng(42)
    draws = {k: [] for k in values}
    for _ in range(1200):
        # Multinomial bootstrap over distinct binary-role image IDs, sampling with replacement.
        ix = groups["pooled"]
        w = np.bincount(ix[rng.integers(len(ix), size=len(ix))], minlength=len(r))
        for k, v in estimates(w).items():
            draws[k].append(v)
    return {k: dict(auc=v, low=float(np.quantile(draws[k], .025)), high=float(np.quantile(draws[k], .975)))
            for k, v in values.items()}


def retrieval_ce(score, ref, target, categories, pools, mask, coefficient):
    # Each query sees its complete category pool, with only its reference removed.
    # For the dominant image evaluate the partition without that row explicitly.
    loss, slope = 0., 0.
    for c, ix in pools.items():
        select = np.flatnonzero(mask & (categories == c))
        if not len(select):
            continue
        scores = score[ix]
        winner = int(scores.argmax())
        reduced = np.delete(scores, winner)
        for greatest in (False, True):
            ids = select[(ref[select] == ix[winner]) == greatest]
            if not len(ids):
                continue
            s = reduced if greatest else scores
            offset = coefficient * s.max()
            ex = np.exp(coefficient * s - offset)
            norm, moment = ex.sum(), np.sum(ex * s)
            if not greatest:
                rs = score[ref[ids]]
                excluded = np.exp(coefficient * rs - offset)
                norm, moment = norm - excluded, moment - excluded * rs
            y = score[target[ids]]
            loss += (offset + np.log(norm) - coefficient * y).sum()
            slope += (moment / norm - y).sum()
    return float(loss / mask.sum()), float(slope / mask.sum())


def audit(args):
    bench = load_split(args.data_root, args.dataset, "train")
    names = image_names(bench.queries)
    pos = {n: i for i, n in enumerate(names)}
    ref = np.array([pos[q.reference] for q in bench.queries])
    target = np.array([pos[q.target] for q in bench.queries])
    category = np.array([q.category for q in bench.queries])
    pools = {c: np.array([pos[n] for n in ids if n in pos]) for c, ids in bench.galleries.items()}
    all_rows = np.ones(len(ref), dtype=bool)
    r, t = counts(ref, target, all_rows, len(names))
    roles = describe(r, t, np.arange(len(names)))
    roles["listed_unique"] = len(set().union(*bench.galleries.values()))
    roles["unannotated"] = roles["listed_unique"] - roles["union"]
    role_by_category = {}
    for c in pools:
        rc, tc = counts(ref, target, category == c, len(names))
        role_by_category[c] = describe(rc, tc, pools[c])
    rng = np.random.default_rng(42)
    chosen = np.sort(rng.choice(np.unique(ref), size=round(.22 * len(np.unique(ref))), replace=False))
    held = np.isin(ref, chosen)
    rf, tf = counts(ref, target, ~held, len(names))
    root = args.runs / args.dataset / "main/cache"
    stored = load_tensor(root / "math-head/layer28-train-means.pt")
    if (stored["identity"]["scope"] != scope_signature(bench)
            or stored["identity"]["raw_config"] != digest_file(root / "sr_lka/layer-28/all/config.json")
            or stored["images"].shape != (len(names), 2048)):
        raise ValueError("The frozen image feature cache and train split differ")
    # The packed image rows follow the verified source image-key order.
    groups = SimpleNamespace(bench=bench, names=names, images=stored["images"])
    device = torch.device(args.device)
    qwen = F.normalize(stored["images"].to(device).float(), dim=1)
    dino = load_dino(args, "train", groups).to(device)
    folds = folds_for_ids(names)
    auc, proxies = {}, {"uniform": np.zeros(len(names)), "train_target_frequency": np.log1p(tf.astype(float))}
    for key, x in (("qwen", qwen), ("dino", dino), ("qwen_dino", F.normalize(torch.cat((qwen, dino), 1), dim=1))):
        full = crossfit_images(x, r, t, folds)
        auc[key] = auc_report(full, r, t, pools)
        # In the query holdout, even the image-role training labels come exclusively from retained query groups.
        proxies[key] = crossfit_images(x, rf, tf, folds)
    losses = {}
    for key, s in proxies.items():
        def fit(x):
            return retrieval_ce(s, ref, target, category, pools, ~held, float(x[0]))
        scale = 0. if key == "uniform" else 1.
        if key not in ("uniform", "train_target_frequency"):
            opt = minimize(fit, [0.], jac=True, method="L-BFGS-B", bounds=[(0, None)])
            if not opt.success:
                raise ValueError(f"Image-role calibration failed for {key}: {opt.message}")
            scale = float(opt.x[0])
        loss, _ = retrieval_ce(s, ref, target, category, pools, ~held, scale)
        validation, _ = retrieval_ce(s, ref, target, category, pools, held, scale)
        by = {group: retrieval_ce(s, ref, target, category, pools, mask, scale)[0] if mask.any() else None
              for group, mask in (("seen_fit_target", held & (tf[target] > 0)),
                                  ("unseen_fit_target", held & (tf[target] == 0)))}
        losses[key] = dict(scale=scale, train_ce=loss, reference_holdout_ce=validation, by_target=by)
    print(json.dumps(dict(dataset=bench.dataset, split="train", queries=len(ref), scope=scope_signature(bench),
          roles=roles, by_category=role_by_category, role_probe_auc=auc,
          bootstrap="1200 image-ID draws on fixed out-of-fold scores; overlaps across categories preserved",
          reference_split=dict(fit_queries=int((~held).sum()), held_queries=int(held.sum()), held_references=len(chosen),
                               held_target_seen_in_fit=float((tf[target[held]] > 0).mean())),
          query_independent_ce=losses), ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=("cirr", "fashioniq"))
    p.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    with torch.inference_mode():
        audit(args)
