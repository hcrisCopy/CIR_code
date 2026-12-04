"""Test whether two encoders' agreement on the same candidate improves fixed 4:1 fusion."""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from metrics import PROTOCOL, scope_signature
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.experiments.replay import score_replay
from sr_lka.features import load_tensor
from sr_lka.platonic.full_gallery import complete_query
from sr_lka.platonic.transfer import dino_cache, load_dino, load_native, native_stage, pair_diagnostic
from sr_lka.train import plot_loss
from sr_lka.train_dual_view import fit_phase


ARMS = ("linear", "permuted_axes", "aligned_axes")
WIDTH = 128
CAP = .12
NEGATIVES = 32


@dataclass
class Views:
    native: object
    aligned: torch.Tensor
    ridge_query: torch.Tensor
    dino_images: torch.Tensor
    complete: torch.Tensor

    def base_score(self, rows):
        return .8 * self.native.scores(rows) + .2 * (self.ridge_query[rows] @ self.dino_images.T)


def load_views(args, split, mapping, device):
    native = load_native(args, split)
    images = load_dino(args, split, native.replay)
    adapter = load_tensor(native_stage(args) / "adapter.pt")["weights"]["basis"]
    query, _ = complete_query(native, {k: v.to(device) for k, v in adapter.items()})
    aligned = (images - mapping["center"]) @ mapping["proj"] @ mapping["same_image"]
    ridge_query = (query @ mapping["ridge"].T) * mapping["ridge_gain"]
    if aligned.size(1) != WIDTH or native.coords.shape != aligned.shape:
        raise ValueError("Expected paired 128-dimensional image coordinates")
    return Views(native, aligned, ridge_query, images - mapping["dcenter"], query)


def common_axes(views):
    # After Procrustes, Q.T @ aligned-D is symmetric positive semidefinite up to roundoff.
    # Its eigenvectors recover the paired canonical directions inside the whitened spaces.
    cov = (views.native.coords.T @ views.aligned / len(views.aligned)).double()
    values, axes = torch.linalg.eigh(.5 * (cov + cov.T))
    order = torch.randperm(WIDTH, generator=torch.Generator().manual_seed(42))
    perm = torch.empty_like(order)
    perm[order] = order.roll(1)
    return dict(axes=axes.float(), correlation=values.float(), perm=perm.to(axes.device))


def inputs(views, state):
    # Keep the sign and limit the influence of isolated extreme training PCA coordinates.
    left = (views.native.coords @ state["axes"]).clamp(-3., 3.)
    right = (views.aligned @ state["axes"]).clamp(-3., 3.)
    location = views.native.location @ state["axes"]
    direction = F.normalize(location, dim=1) * WIDTH ** .5
    reference = .5 * (left + right)[views.native.replay.refs]
    design = torch.cat((direction, direction.square(), reference), dim=1)
    return left, right, design


def evidence(left, right, perm, arm):
    if arm == "linear":
        return torch.cat((left, right), 1)
    if arm == "permuted_axes":
        right = right[:, perm]
    elif arm != "aligned_axes":
        raise ValueError(f"Unknown candidate evidence: {arm}")
    # Both statistics are invariant to a simultaneous sign flip of a canonical axis.
    return torch.cat((left * right, .5 * (left - right).square()), 1)


def fit_projection(data):
    center = data.mean(0)
    centered = data - center
    variance = centered.square().mean(0)
    scale = (variance + .05 * variance.mean()).sqrt()
    standardized = centered / scale
    cov = standardized.T @ standardized / len(standardized)
    values, axes = torch.linalg.eigh(cov.double())
    # Equal width, the same variance floor and the same norm bound in every arm.
    projection = (axes[:, -WIDTH:] * (values[-WIDTH:] + .1 * values.mean()).rsqrt()).float()
    return dict(center=center, projection=projection / scale[:, None])


def project(data, params):
    return F.normalize((data - params["center"]) @ params["projection"], dim=1)


@torch.no_grad()
def mine(views, query_count):
    objective = views.native.replay.objective
    cols, scores = [], []
    device = views.aligned.device
    for rows in tqdm(torch.arange(query_count, device=device).split(128), desc="Mine fixed training neighbors"):
        full = views.base_score(rows)
        allowed = objective.allowed[objective.category[rows]]
        blocked = objective.blocked[rows]
        r, c = (blocked >= 0).nonzero(as_tuple=True)
        allowed[r, blocked[r, c]] = False
        target = objective.target[rows, None]
        allowed.scatter_(1, target, False)
        hard_scores, hard = full.masked_fill(~allowed, -torch.inf).topk(NEGATIVES, dim=1)
        if not hard_scores.isfinite().all():
            raise ValueError("The training retrieval pool provides fewer than 32 admissible negatives")
        columns = torch.cat((target, hard), 1)
        cols.append(columns.cpu())
        scores.append(full.gather(1, columns).cpu())
    return dict(columns=torch.cat(cols), scores=torch.cat(scores))


class ShortlistObjective:
    def __init__(self, columns):
        self.ref = columns[:, 0]

    def loss_from_scores(self, scores, rows, temperature):
        target = torch.zeros(len(rows), dtype=torch.long, device=rows.device)
        return F.cross_entropy(scores / temperature, target, reduction="sum")


def readout(head, design):
    raw = head(design)
    return CAP * raw / (1. + raw.square().sum(1, keepdim=True)).sqrt()


def new_head(design):
    head = nn.Linear(design.size(1), WIDTH).to(design.device)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return head


def tensors_on(path, device):
    return {k: v.to(device) for k, v in load_tensor(path).items()}


def run(args, rank, world, device):
    checks = args.runs / "_checks"
    dest = checks / "platonic_cross_gallery" / args.dataset
    if args.train_limit:
        dest = dest.parent / "smoke" / f"{args.dataset}-first-{args.train_limit}-queries"
    folders = {key: checks / key / args.dataset for key in ("platonic_transfer", "platonic_full_gallery")}
    config = {}
    if rank == 0:
        identity = dict(dataset=args.dataset, protocol=PROTOCOL, seed=42,
                        adapter=digest_file(native_stage(args) / "adapter.pt"),
                        dino={s: digest_file(dino_cache(args, s)) for s in ("train", "val")})
        for folder in folders.values():
            prior = read_json(folder / "config.json")
            if any(prior[k] != v for k, v in identity.items()):
                raise ValueError(f"Predecessor is from a different dataset or model: {folder}")
        config = dict(**identity, source=digest_file(Path(__file__)), fixed_dino_weight=.2, correction_bound=CAP,
                      dimensions=WIDTH, negative_count=NEGATIVES, arms=list(ARMS), epochs=args.epochs,
                      lr=args.lr, temperature=args.temperature, global_batch=args.global_batch, train_limit=args.train_limit,
                      maps={name: digest_file(folder / "maps.pt") for name, folder in folders.items()})
    with stage_directory(dest, config, args.clean, rank):
        if (dest / "summary.json").is_file():
            return
        small = load_tensor(folders["platonic_transfer"] / "maps.pt")
        large = load_tensor(folders["platonic_full_gallery"] / "maps.pt")
        mapping = {**{k: small[k].to(device) for k in ("center", "proj", "same_image")},
                   **{k: large[k].to(device) for k in ("dcenter", "ridge", "ridge_gain")}}
        train = load_views(args, "train", mapping, device)
        train_scope = scope_signature(train.native.replay.bench)
        count = min(args.train_limit, len(train.native.replay.refs)) if args.train_limit else len(train.native.replay.refs)
        axis_path, hard_path = dest / "common_axes.pt", dest / "train_hard.pt"
        if rank == 0:
            if not axis_path.exists():
                state = common_axes(train)
                *_, x = inputs(train, state)
                mean, std = x[:count].mean(0), x[:count].std(0, unbiased=False)
                state.update(design_mean=mean, design_std=std.clamp_min(.1))
                save_tensor(axis_path, {k: v.cpu() for k, v in state.items()})
            if not hard_path.exists():
                save_tensor(hard_path, mine(train, count))
        synchronize()
        state = tensors_on(axis_path, device)
        hard = tensors_on(hard_path, device)
        left, right, x = inputs(train, state)
        design = ((x - state["design_mean"]) / state["design_std"]).clamp(-4., 4.)
        obj = ShortlistObjective(hard["columns"])
        for arm in ARMS:
            folder = dest / arm
            raw = evidence(left, right, state["perm"], arm)
            path = folder / "pca.pt"
            if rank == 0 and not path.exists():
                proj = fit_projection(raw)
                save_tensor(path, {k: v.cpu() for k, v in proj.items()})
            synchronize()
            feature = project(raw, tensors_on(path, device))
            head = new_head(design)
            def train_scores(rows):
                q = readout(head, design[rows])
                delta = (q[:, None] * feature[hard["columns"][rows]]).sum(2)
                return hard["scores"][rows] + delta
            history = fit_phase(head, train_scores, obj, args, folder, "view", rank, world)
            if rank == 0:
                write_json(folder / "history.json", history)
                plot_loss(history, folder / "loss.png")
                save_tensor(folder / "head.pt", {k: v.cpu() for k, v in head.state_dict().items()})
        del train, hard, design, feature
        synchronize()
        if rank == 0:
            val = load_views(args, "val", mapping, device)
            bench = val.native.replay.bench
            official = read_json(native_stage(args).parents[1] / "eval/sr_lka/val/all/metrics.json")
            if (official["partial"] or official["protocol"] != PROTOCOL or scope_signature(bench) != official["scope_sha256"]
                    or len(bench.queries) != official["queries"]):
                raise ValueError("The validation scope differs from the full published evaluation")
            left, right, x = inputs(val, state)
            design = ((x - state["design_mean"]) / state["design_std"]).clamp(-4., 4.)
            old, fixed = [], []
            baseline = score_replay(val.native.replay, val.native.scores, records=old)
            fused = score_replay(val.native.replay, val.base_score, records=fixed)
            write_json(dest / "ranks_native.json", old)
            write_json(dest / "ranks_fixed_fusion.json", fixed)
            summary = dict(train_scope=train_scope, val_scope=scope_signature(bench), train_queries=count,
                           native=baseline, fixed_fusion=fused, arms={})
            ranks = {}
            for arm in ARMS:
                folder = dest / arm
                raw = evidence(left, right, state["perm"], arm)
                feature = project(raw, tensors_on(folder / "pca.pt", device))
                head = new_head(design)
                head.load_state_dict(load_tensor(folder / "head.pt"))
                with torch.no_grad():
                    query = readout(head, design)
                rows = []
                stats = score_replay(val.native.replay,
                                     lambda ids: val.base_score(ids) + query[ids] @ feature.T, records=rows)
                factors = replace(val.native,
                                  base_query=torch.cat((.8 * val.complete, .2 * val.ridge_query), 1),
                                  base_gallery=torch.cat((val.native.base_gallery, val.dino_images), 1),
                                  coords=feature, location=query)
                stats.update(versus_native=effects(bench, rows, old), versus_fixed=effects(bench, rows, fixed),
                             changes_vs_fixed=paired_cutoffs(args.dataset, fixed, rows),
                             paired_edits=pair_diagnostic(factors, feature),
                             query_weight_max_norm=query.norm(dim=1).max().item(),
                             parameters=sum(p.numel() for p in head.parameters()))
                write_json(folder / "ranks.json", rows)
                write_json(folder / "results.json", stats)
                summary["arms"][arm] = stats
                ranks[arm] = rows
                print(arm, stats["metrics"], stats["versus_fixed"], flush=True)
            summary["aligned_minus_controls"] = {name: effects(bench, ranks["aligned_axes"], ranks[name])
                                                  for name in ("linear", "permuted_axes")}
            write_json(dest / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--dino-root", type=Path)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--clean", action="store_true")
    parser.set_defaults(epochs=6, global_batch=256, lr=.001, temperature=.05)
    args = parser.parse_args()
    if args.train_limit < 0:
        parser.error("Expected a nonnegative training query limit")
    with distributed() as (rank, world, device):
        run(args, rank, world, device)
