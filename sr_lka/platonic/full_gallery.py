"""Transfer the complete frozen SR-LKA retrieval score to an offline DINO gallery."""

import argparse
from pathlib import Path

import torch

from metrics import PROTOCOL, summarize
from runtime import digest_file, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.experiments.replay import score_replay
from sr_lka.features import load_tensor
from sr_lka.platonic.transfer import dino_cache, load_dino, load_native, native_stage, rotation


def complete_query(native, basis):
    """Fold the location term into the native-image channels; only a query constant is omitted."""
    q = native.base_query.clone()
    h = native.replay.images.shape[1]
    q[:, :h] += native.location @ basis["native"].T
    rows = torch.arange(min(8, len(q)), device=q.device)
    g = native.base_gallery[:64]
    original = native.base_query[rows] @ g.T + native.location[rows] @ native.coords[:len(g)].T
    difference = original - q[rows] @ g.T - (native.location[rows] @ basis["offset"])[:, None]
    error = difference.abs().max().item()
    if error > 1.e-5:
        raise ValueError(f"Folded SR-LKA score disagrees with the complete native score: {error}")
    return q, error


def pca(x, width):
    values, axes = torch.linalg.eigh((x.T @ x / len(x)).double())
    return axes[:, -width:].float(), values[-width:].clamp_min(1.e-12).sqrt().float()


def fit_maps(train, dino, rank, penalty, basis):
    q, _ = complete_query(train, basis)
    x = train.base_gallery
    qcenter, dcenter = x.mean(0), dino.mean(0)
    x, d = x - qcenter, dino - dcenter
    if not (0 < rank <= d.size(1) <= min(x.shape)) or rank >= len(d):
        raise ValueError("Requested rank exceeds the available gallery dimensions")
    # A matched-budget Qwen PCA control is available for both the reduced orthogonal
    # map (rank coordinates) and the full linear map (DINO's native 1024 coordinates).
    xaxes, xstd = pca(x, d.size(1))
    daxes, dstd = pca(d, rank)
    qaxes, qstd = xaxes[:, -rank:], xstd[-rank:]
    dwhite, xwhite = (d @ daxes) / dstd, (x @ qaxes) / qstd
    ortho = rotation(dwhite, xwhite)
    # Centered multivariate ridge, with its penalty in units of mean feature variance.
    # Ridge uses every DINO dimension and directly predicts all official candidate channels.
    cov = (d.T @ d).double()
    cov.diagonal().add_(penalty * cov.diagonal().mean())
    cross = (d.T @ x).double()
    weight = torch.linalg.solve(cov, cross).float()
    order = torch.randperm(len(d), generator=torch.Generator().manual_seed(42)).to(d.device)
    shuffled = torch.linalg.solve(cov, (d[order].T @ x[order.roll(1)]).double()).float()
    # A single train-only gain makes the two score units comparable for the fixed fusion.
    # It uses a deterministic sample of queries/unique images and no target labels.
    gen = torch.Generator().manual_seed(42)
    qi = torch.randperm(len(q), generator=gen)[:1024].to(d.device)
    gi = torch.randperm(len(x), generator=gen)[:2048].to(d.device)
    true_scores = q[qi] @ x[gi].T
    ridge_scores = (q[qi] @ weight.T) @ d[gi].T
    ortho_scores = (q[qi] @ qaxes * qstd) @ (dwhite[gi] @ ortho).T
    rms = true_scores.square().mean().sqrt()
    return dict(qcenter=qcenter, dcenter=dcenter, xaxes=xaxes, qaxes=qaxes, qstd=qstd,
                dproj=daxes / dstd, rotation=ortho, ridge=weight, shuffled=shuffled,
                ridge_gain=rms / ridge_scores.square().mean().sqrt(),
                ortho_gain=rms / ortho_scores.square().mean().sqrt())


@torch.no_grad()
def run(args):
    ds = args.dataset
    adapter = native_stage(args) / "adapter.pt"
    dest = args.runs / "_checks/platonic_full_gallery" / ds
    config = dict(dataset=ds, seed=42, source=digest_file(Path(__file__)), protocol=PROTOCOL,
                  adapter=digest_file(adapter), rank=args.rank, ridge_penalty=.1, dino_weight=.25,
                  dino={s: digest_file(dino_cache(args, s)) for s in ("train", "val")})
    with stage_directory(dest, config, args.clean, 0):
        if (dest / "summary.json").exists():
            print(f"Already scored {dest}", flush=True)
            return
        basis = {k: v.cuda() for k, v in load_tensor(adapter)["weights"]["basis"].items()}
        weights_file = dest / "maps.pt"
        if not weights_file.exists():
            train = load_native(args, "train")
            weights = fit_maps(train, load_dino(args, "train", train.replay), args.rank, .1, basis)
            save_tensor(weights_file, {k: v.cpu() for k, v in weights.items()})
            del weights, train
        w = {k: v.cuda() for k, v in load_tensor(weights_file).items()}
        val = load_native(args, "val")
        q, error = complete_query(val, basis)
        d = load_dino(args, "val", val.replay) - w["dcenter"]
        x = val.base_gallery - w["qcenter"]
        ortho_q = q @ w["qaxes"] * w["qstd"]
        ortho_g = d @ w["dproj"] @ w["rotation"]
        ridge_q = q @ w["ridge"].T
        shuffled_q = q @ w["shuffled"].T
        qwen_k, qwen_full = x @ w["qaxes"], x @ w["xaxes"]
        results = dict(fold_max_error=error, ridge_train_gain=w["ridge_gain"].item(),
                       ortho_train_gain=w["ortho_gain"].item(), arms={})
        # A standalone DINO score touches only its own image features at retrieval time.
        # The fixed fusions use the complete native score and 25% of a matched-scale DINO score.
        arms = {
            "native": val.scores,
            "qwen_rank_k": lambda rows: (q[rows] @ w["qaxes"]) @ qwen_k.T,
            "qwen_rank_1024": lambda rows: (q[rows] @ w["xaxes"]) @ qwen_full.T,
            "dino_orthogonal": lambda rows: ortho_q[rows] @ ortho_g.T,
            "dino_ridge": lambda rows: ridge_q[rows] @ d.T,
            "dino_shuffled": lambda rows: shuffled_q[rows] @ d.T,
            "native_plus_dino_orthogonal": lambda rows: val.scores(rows) + .25 * w["ortho_gain"] * (ortho_q[rows] @ ortho_g.T),
            "native_plus_dino_ridge": lambda rows: val.scores(rows) + .25 * w["ridge_gain"] * (ridge_q[rows] @ d.T),
        }
        reference = []
        for name, score in arms.items():
            path = dest / f"ranks_{name}.json"
            if path.exists():
                ranks = read_json(path)
                measured = summarize(ds, ranks)
            else:
                ranks = []
                measured = score_replay(val.replay, score, records=ranks)
                write_json(path, ranks)
            if name == "native":
                reference = ranks
            measured["paired"] = effects(val.replay.bench, ranks, reference)
            measured["changes"] = paired_cutoffs(ds, reference, ranks)
            results["arms"][name] = measured
            print(ds, name, measured["metrics"], measured["paired"], flush=True)
        write_json(dest / "summary.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--dino-root", type=Path)
    parser.add_argument("--rank", type=int, default=512)
    parser.add_argument("--clean", action="store_true")
    run(parser.parse_args())
