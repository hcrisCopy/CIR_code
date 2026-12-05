"""Predict target coordinates from frozen query kernels with reference-grouped cross-fitting."""

import argparse
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, rank_query, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import image_names, load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.raw_verify import official_gallery
from sr_lka.platonic.transfer import cached_text, dino_cache, load_dino, native_stage
from sr_lka.train import plot_loss


@dataclass
class Frozen:
    bench: object
    names: list
    keys: tuple
    gallery: tuple
    refs: torch.Tensor


def load_frozen(args, split, device):
    if getattr(args, "dual_inputs", None) is not None:
        return args.dual_inputs.load(split, device)
    bench = load_split(args.data_root, args.dataset, split, show_progress=False)
    main = args.runs / args.dataset / "main"
    stamp = read_json(args.runs / args.dataset / "sr_lka_tokens/train/sr_lka/config.json")
    if split == "train":
        path = main / "cache/sr_lka/layer-28/all/config.json"
        cfg = read_json(path)
        pooled = load_tensor(main / "cache/math-head/layer28-train-means.pt")
        check = read_json(main / "cache/layer-edits/layer-14/train/all/config.json")
        names, q0, images = image_names(bench.queries), pooled["q"], pooled["images"]
        if (stamp["train_scope"] != scope_signature(bench) or cfg["base_model"] != stamp["base_model"]
                or cfg["inputs"] != stamp["inputs"] or pooled["identity"]["scope"] != scope_signature(bench)
                or pooled["identity"]["raw_config"] != digest_file(path)
                or hashlib.sha256(q0.contiguous().numpy()).hexdigest() != check["native_q0_sha256"]):
            raise ValueError("Frozen training q0 archive differs from its certified source")
    else:
        base = main / "analysis/sr_lka/math-val-features"
        cfg = read_json(base / "config.json")
        index = load_tensor(base / "gallery.pt")
        names, images = index["ids"], index["vectors"]
        if (names != list(bench.image_paths) or cfg["scope_sha256"] != scope_signature(bench)
                or cfg["gallery"]["base_model"] != stamp["base_model"] or cfg["protocol"] != PROTOCOL):
            raise ValueError("Frozen validation inputs differ from the official split")
        parts = []
        for a, b in shards(len(bench.queries), cfg["batch_size"]):
            part = load_tensor(shard_file(base / "queries", a, b, "pt"))
            if part["ids"] != [q.key for q in bench.queries[a:b]]:
                raise ValueError(f"Incorrect q0 shard order at {a}")
            parts.append(part["q0"])
        q0 = torch.cat(parts)
    norms = (q0.norm(dim=1), images.norm(dim=1))
    if (q0.shape != (len(bench.queries), 2048) or images.shape != (len(names), 2048)
            or not all((v.isfinite() & (v > 0)).all() for v in norms)):
        raise ValueError(f"Invalid frozen query or gallery vectors: {split}")
    q0, images = F.normalize(q0.to(device), dim=1), F.normalize(images.to(device), dim=1)
    view = SimpleNamespace(bench=bench, images=images, names=names)
    text = cached_text(args, split, view, stamp["base_model"])
    visual = load_dino(args, split, view)
    by_id = {n: i for i, n in enumerate(names)}
    refs = torch.tensor([by_id[q.reference] for q in bench.queries], device=device)
    return Frozen(bench, names, (q0, text, images[refs], visual[refs]), (images, visual), refs)


def group_folds(refs):
    unique, inverse = refs.unique(return_inverse=True)
    if len(unique) < 3:
        raise ValueError("Three-fold calibration needs at least three distinct reference images")
    assignment = torch.randperm(len(unique), generator=torch.Generator().manual_seed(42)).to(refs.device) % 3
    return assignment[inverse]


def center_rows(values, centers):
    return tuple(F.normalize(v - c.to(v), dim=1) for v, c in zip(values, centers, strict=True))


def affinities(keys, landmarks, gamma, rows):
    # A sum and a product of positive-semidefinite Gaussian kernels remain PSD.
    q, t, r, d = (keys[i][rows] @ landmarks[i].T for i in range(4))
    query = torch.exp(gamma * (q - 1))
    text = torch.exp(gamma * (t - 1))
    image = torch.exp(gamma * (.5 * (r + d) - 1))
    return .4 * query + .15 * text + .1 * image + .35 * text * image


def basis_matrix(keys, landmarks, gamma, rows, batch):
    return torch.cat([affinities(keys, landmarks, gamma, ix) for ix in rows.split(batch)], dim=0)


def predict(args, keys, model, rows):
    centered = center_rows(keys, model["key_center"])
    landmarks = tuple(x.to(rows.device) for x in model["landmarks"])
    coef, intercept = model["coef"].to(rows.device), model["intercept"].to(rows.device)
    estimates = basis_matrix(centered, landmarks, args.gamma, rows, args.batch) @ coef + intercept
    return tuple(F.normalize(x, dim=1) for x in estimates.split((2048, 1024), dim=1))


def fit(args, data, target, fit_rows):
    # scikit-learn Nystroem and KernelRidge: K(X,L) K(L,L)^(-1/2), followed by multi-output ridge.
    # https://scikit-learn.org/stable/modules/generated/sklearn.kernel_approximation.Nystroem.html
    # https://scikit-learn.org/stable/modules/generated/sklearn.kernel_ridge.KernelRidge.html
    # A Cholesky factor represents the same whitened inner products as a symmetric inverse square root.
    key_center = [v[fit_rows].mean(0) for v in data.keys]
    keys = center_rows(data.keys, key_center)
    available = torch.cat((data.refs[fit_rows], target[fit_rows])).unique()
    centers = [v[available].mean(0) for v in data.gallery]
    gallery = center_rows(data.gallery, centers)
    y = torch.cat([v[target[fit_rows]] for v in gallery], dim=1)
    count = min(args.landmarks, len(fit_rows))
    rand = torch.randperm(len(fit_rows), generator=torch.Generator().manual_seed(42))[:count]
    selected = fit_rows[rand.to(fit_rows.device)]
    landmarks = tuple(v[selected] for v in keys)
    kll = basis_matrix(keys, landmarks, args.gamma, selected, args.batch)
    kll = (.5 * (kll + kll.T)).double()
    kll.diagonal().add_(1e-4)
    lower = torch.linalg.cholesky(kll)
    kxl = basis_matrix(keys, landmarks, args.gamma, fit_rows, args.batch)
    phi = torch.linalg.solve_triangular(lower, kxl.T.double(), upper=False).T.float()
    xmean, ymean = phi.mean(0), y.mean(0)
    phi -= xmean
    gram = (phi.T @ phi).double()
    gram.diagonal().add_(args.alpha)
    weights = torch.linalg.solve(gram, (phi.T @ (y - ymean)).double())
    coef = torch.linalg.solve_triangular(lower.T, weights, upper=True).float()
    return dict(key_center=[x.cpu() for x in key_center], gallery_center=[x.cpu() for x in centers],
                landmarks=[x.cpu() for x in landmarks], landmark_rows=selected.cpu(), coef=coef.cpu(),
                intercept=(ymean - xmean @ weights.float()).cpu(), fit_rows=len(fit_rows))


def dual_score(prediction, gallery, rows):
    return .5 * sum(v[rows] @ g.T for v, g in zip(prediction, gallery, strict=True))


def cross_fit(args, data, objective, folder, rank, world):
    count = min(args.train_limit or len(data.refs), len(data.refs))
    all_rows = torch.arange(count, device=data.refs.device)
    folds = group_folds(data.refs[:count])
    for fold in range(rank, 4, world):
        full = fold == 3
        path = folder / ("head.pt" if full else f"heldout_{fold}.pt")
        if path.exists():
            continue
        training = all_rows if full else all_rows[folds != fold]
        print("Fit Nyström target model", "full" if full else f"fold {fold+1}/3", len(training), flush=True)
        model = fit(args, data, objective.target, training)
        if full:
            save_tensor(path, model)
        else:
            held = all_rows[folds == fold]
            if torch.isin(data.refs[held].unique(), data.refs[training].unique()).any():
                raise ValueError("A reference occurred in both fit and held-out queries")
            pred = predict(args, data.keys, model, held)
            save_tensor(path, dict(rows=held.cpu(), predictions=[v.cpu() for v in pred], fit_rows=len(training),
                                   gallery_center=model["gallery_center"], landmarks=model["landmark_rows"]))
    synchronize()
    return all_rows, folds


def calibration(args, data, objective, rows, folds, folder, rank, world):
    q0, qgallery = data.keys[0], data.gallery[0]
    owned = rows[rank::world]
    # Only compact fold predictions are persisted. The full legal gallery logits live on the assigned GPU.
    base = q0.new_empty((len(owned), len(qgallery)))
    delta = torch.empty_like(base)
    labels = objective.target[owned]
    for fold in range(3):
        state = load_tensor(folder / f"heldout_{fold}.pt")
        held = state["rows"].to(rows.device)
        if not torch.equal(held, rows[folds == fold]) or state["fit_rows"] != len(rows)-len(held):
            raise ValueError("Cached cross-fit rows disagree with the reference-grouped split")
        local = torch.where(folds[owned] == fold)[0]
        pred = tuple(v.to(rows.device) for v in state["predictions"])
        gallery = center_rows(data.gallery, state["gallery_center"])
        for ix in local.split(args.batch):
            select = owned[ix]
            frozen = q0[select] @ qgallery.T
            correction = dual_score(pred, gallery, torch.searchsorted(held, select)) - frozen
            allowed = objective.allowed[objective.category[select]]
            bad = objective.blocked[select]
            r, c = torch.where(bad >= 0)
            allowed[r, bad[r, c]] = False
            base[ix] = (frozen / args.temperature).masked_fill(~allowed, -torch.inf)
            delta[ix] = correction / args.temperature

    def read(alpha):
        pair = q0.new_zeros(2, dtype=torch.float64)
        for i in range(0, len(owned), args.batch):
            sl = slice(i, i + args.batch)
            s = base[sl] + alpha * delta[sl]
            p = s.softmax(dim=1)
            change = (p * delta[sl]).sum(1) - delta[sl].gather(1, labels[sl, None]).flatten()
            pair[0] += F.cross_entropy(s, labels[sl], reduction="sum").double()
            pair[1] += change.double().sum()
        if world > 1:
            dist.all_reduce(pair)
        return (pair / len(rows)).tolist()

    lo, hi = .05, 1.
    base_loss, _ = read(0.)
    trace = []
    for _ in range(9):
        mid = .5 * (lo + hi)
        loss, grad = read(mid)
        trace.append(dict(epoch=len(trace)+1, loss=loss, alpha=mid, derivative=grad))
        if grad < 0:
            lo = mid
        else:
            hi = mid
    alpha = .5 * (lo + hi)
    loss, _ = read(alpha)
    if rank == 0:
        value = dict(alpha=alpha, deployment_weight=alpha * args.blend, frozen_q0_ce=base_loss,
                     calibrated_oof_ce=loss, rows=len(rows), distinct_refs=data.refs[rows].unique().numel(),
                     fold_queries=folds.bincount(minlength=3).tolist(), base="frozen_q0", search=trace)
        write_json(folder / "calibration.json", value)
        plot_loss(trace, folder / "calibration_loss.png")
        print("OOF calibration", alpha, base_loss, loss, flush=True)
    synchronize()


def evaluate(args, val, folder, rank, world):
    bench, ds = val.bench, args.dataset
    stage = native_stage(args)
    formal = stage.parents[1] / "eval/sr_lka/val/all"
    config, published = read_json(formal / "config.json"), read_json(formal / "metrics.json")
    query_dir = args.runs / "../assets/qwen/native_queries" / ds / "queries"
    query_cfg = read_json(query_dir / "config.json")
    if (published["partial"] or published["protocol"] != PROTOCOL or published["scope_sha256"] != scope_signature(bench)
            or published["queries"] != len(bench.queries) or query_cfg["inputs"] != config["inputs"]
            or query_cfg["base_model"] != config["base_model"] or query_cfg["batch_size"] != config["batch_size"]
            or not (config["adapter_sha256"] == query_cfg["adapter"] == digest_file(stage / "adapter.pt"))):
        raise ValueError("The formal SR-LKA query, gallery, or benchmark identity differs")
    model = load_tensor(folder / "head.pt")
    scale = read_json(folder / "calibration.json")["deployment_weight"]
    gallery = center_rows(val.gallery, model["gallery_center"])
    ordered = torch.arange(len(bench.queries), device=val.refs.device)
    estimated = predict(args, val.keys, model, ordered)
    sample = load_tensor(shard_file(query_dir, 0, min(config["batch_size"], len(ordered)), "pt"))
    formal_gallery = normalized_features(official_gallery(bench, formal.parent / "gallery_cache", config,
                                                          sample["features"].shape[1]))
    by_name = {s: i for i, s in enumerate(val.names)}
    columns = {c: [by_name[n] for n in names] for c, names in bench.galleries.items()}
    frozen = {c: formal_gallery[indices] for c, indices in columns.items()}
    order = {c: {n: i for i, n in enumerate(names)} for c, names in bench.galleries.items()}
    for a, b in tqdm(list(shards(len(ordered), config["batch_size"], rank, world)), desc="Rank formal full gallery",
                     disable=rank != 0):
        path = shard_file(folder / "ranks", a, b, "json")
        if path.exists():
            continue
        part = load_tensor(shard_file(query_dir, a, b, "pt"))
        items = bench.queries[a:b]
        if part["ids"] != [q.key for q in items]:
            raise ValueError(f"Formal validation query IDs disagree at {a}")
        query = normalized_features(part["features"])
        ix = ordered[a:b]
        correction = (dual_score(estimated, gallery, ix) - val.keys[0][ix] @ val.gallery[0].T).cpu().numpy()
        raw, ranking = [None]*len(items), [None]*len(items)
        for cat in dict.fromkeys(q.category for q in items):
            which = [i for i, q in enumerate(items) if q.category == cat]
            old = query[which] @ frozen[cat].T
            new = old + scale * correction[which][:, columns[cat]]
            for local, i in enumerate(which):
                raw[i] = rank_query(items[i], bench.galleries[cat], old[local], order[cat])
                ranking[i] = rank_query(items[i], bench.galleries[cat], new[local], order[cat])
        if raw != read_json(shard_file(formal / "rankings", a, b, "json")):
            raise ValueError(f"Formal native score parity failed at query block {a}")
        write_json(path, ranking)
    synchronize()
    if rank == 0:
        originals, corrected = [], []
        for a, b in shards(len(ordered), config["batch_size"]):
            originals.extend(read_json(shard_file(formal / "rankings", a, b, "json")))
            corrected.extend(read_json(shard_file(folder / "ranks", a, b, "json")))
        if summarize(ds, originals)["metrics"] != published["metrics"]:
            raise ValueError("Published native rankings do not reproduce the official metrics")
        result = summarize(ds, corrected)
        result.update(native=published["metrics"], protocol=PROTOCOL, formal_baseline_parity=len(originals),
                      paired=effects(bench, corrected, originals), cutoffs=paired_cutoffs(ds, originals, corrected),
                      deployment_weight=scale, fit_queries=model["fit_rows"])
        write_json(folder / "summary.json", result)
        print(ds, result["metrics"], result["paired"], flush=True)


@torch.no_grad()
def run(args, rank, world, device):
    folder = args.runs / "_checks/platonic_kernel_target" / args.dataset
    if args.train_limit:
        folder = folder / f"first-{args.train_limit}"
    cfg = {}
    if rank == 0:
        main = args.runs / args.dataset / "main"
        cfg = {k: v for k, v in vars(args).items() if k not in ("runs", "clean", "model_path", "dino_root", "data_root")}
        cfg.update(seed=42, folds=3, protocol=PROTOCOL, source=digest_file(Path(__file__)),
                   raw=digest_file(main / "cache/math-head/layer28-train-means.pt"),
                   val_cache=digest_file(main / "analysis/sr_lka/math-val-features/config.json"),
                   formal=digest_file(native_stage(args) / "adapter.pt"),
                   official_metrics=digest_file(native_stage(args).parents[1] / "eval/sr_lka/val/all/metrics.json"),
                   formal_queries=digest_file(args.runs / "../assets/qwen/native_queries" / args.dataset / "queries/config.json"),
                   text={s: digest_file(args.runs / "_checks/upgrade_text_view" / args.dataset /
                                        "text_cache" / s / "config.json") for s in ("train","val")},
                   dino={s: digest_file(dino_cache(args, s)) for s in ("train","val")})
    with stage_directory(folder, cfg, args.clean, rank):
        if (folder / "summary.json").exists():
            return
        if not (folder / "calibration.json").exists():
            data = load_frozen(args, "train", device)
            objective = GalleryObjective(data.bench, data.bench.queries, data.names, data.gallery[0])
            rows, folds = cross_fit(args, data, objective, folder, rank, world)
            calibration(args, data, objective, rows, folds, folder, rank, world)
            del data, objective
        synchronize()
        evaluate(args, load_frozen(args, "val", device), folder, rank, world)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    p.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    p.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--dino-root", type=Path)
    p.add_argument("--landmarks", type=int, default=1536)
    p.add_argument("--gamma", type=float, default=2.)
    p.add_argument("--alpha", type=float, default=.5, help="Nyström ridge penalty")
    p.add_argument("--temperature", type=float, default=.05)
    p.add_argument("--blend", type=float, default=.25, help="Fixed shrinkage of the cross-fitted correction")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--clean", action="store_true")
    args = p.parse_args()
    if (min(args.landmarks, args.batch) <= 0 or args.train_limit < 0 or not 0 < args.blend <= 1 or
            not all(math.isfinite(v) and v > 0 for v in (args.gamma, args.alpha, args.temperature))):
        p.error("Expected positive kernel and likelihood parameters, a valid blend, and a nonnegative limit")
    with distributed() as (rank, world, device):
        run(args, rank, world, device)
