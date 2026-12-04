"""Learn the target image's first- and second-order visual coordinates by full-gallery likelihood."""

import argparse
import math
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F
from tqdm import tqdm

from metrics import PROTOCOL, rank_query, scope_signature, summarize
from runtime import digest_file, distributed, inputs_signature, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import load_tensor
from sr_lka.platonic.native_patches import load_native_patches
from sr_lka.platonic.transfer import dino_cache, load_dino, load_native, native_stage, whiten
from sr_lka.train import plot_loss


def image_moments(args, native, split, device):
    folder = args.patch_root / args.dataset / split
    config = read_json(folder / "config.json")
    replay = native.replay
    if (config["dataset"] != args.dataset or config["split"] != split or config["limit_images"]
            or config["inputs"] != inputs_signature(args, replay.bench) or config["rows"] != len(replay.names)):
        raise ValueError(f"Patch and SR-LKA image scopes disagree: {folder}")
    patches, basis = load_native_patches(folder, replay.names)
    if patches.size(1) != 196 or patches.size(2) < args.channels:
        raise ValueError(f"Expected 196 native DINO patches with at least {args.channels} training PCA axes")
    # Fast MPN-COV (Li et al., CVPR 2018): trace normalization, Newton-Schulz, trace compensation.
    # The native archive's PCA axes are ordered by decreasing training-set variance.
    eye = torch.eye(args.channels, device=device)
    r, c = torch.triu_indices(args.channels, args.channels, device=device)
    metric = torch.where(r == c, 1., math.sqrt(2.))
    means, covariances = [], []
    for part in tqdm(patches.split(256), desc=f"Pool native {split} patches"):
        p = part[:, :, :args.channels].to(device, dtype=torch.float32)
        mean = p.mean(1)
        centered = p - mean[:, None]
        cov = centered.transpose(1, 2) @ centered / p.size(1)
        trace = cov.diagonal(dim1=1, dim2=2).sum(1)[:, None, None]
        if not trace.isfinite().all() or not trace.gt(0).all():
            raise ValueError("Non-finite or constant patch descriptors in the native cache")
        y, z = cov / trace, eye
        for _ in range(7):
            update = .5 * (3 * eye - z @ y)
            y, z = y @ update, update @ z
        root = .5 * (y + y.transpose(1, 2)) * trace.sqrt()
        means.append(mean)
        # Scaling off-diagonal entries preserves the Frobenius inner product exactly.
        covariances.append(root[:, r, c] * metric)
    return torch.cat(means), torch.cat(covariances), basis


def encode(args, native, split, maps=None):
    device = native.base_gallery.device
    replay = native.replay
    mean, cov, basis = image_moments(args, native, split, device)
    source = dict(qwen=replay.images, dino=load_dino(args, split, replay), covariance=cov,
                  query=replay.queries, words=native.text, edit=F.normalize(replay.edit, dim=1))
    if maps is None:
        if split != "train":
            raise ValueError("Projection bases must be fitted on training observations")
        n = min(args.train_limit or len(replay.refs), len(replay.refs))
        seen = torch.cat((replay.refs[:n], replay.objective.target[:n])).unique()
        maps = {k: tuple(x.cpu() for x in whiten(v[seen] if k in ("qwen", "dino", "covariance") else v[:n],
                                                  args.width)) for k, v in source.items()}
        maps.update(mean_center=mean[seen].mean(0).cpu(), patch_basis=basis)
        # Fixed low-dimensional bilinear edit x reference features, following compact bilinear pooling.
        rng = torch.Generator().manual_seed(42)
        maps["edit_axes"] = torch.randn(2 * args.width, args.cross_width, generator=rng)
        maps["ref_axes"] = torch.randn(3 * args.width + args.channels, args.cross_width, generator=rng)
    if basis != maps["patch_basis"]:
        raise ValueError("Validation patches do not use the training PCA coordinate system")
    values = {}
    for name, v in source.items():
        center, axes = maps[name]
        values[name] = F.normalize((v - center.to(device)) @ axes.to(device), dim=1)
    first = F.normalize(mean - maps["mean_center"].to(device), dim=1)
    gallery = torch.cat((values["qwen"], values["dino"], first, values["covariance"]), dim=1) * .5
    reference = gallery[replay.refs]
    editing = torch.cat((values["words"], values["edit"]), dim=1)
    left = F.normalize(editing @ maps["edit_axes"].to(device), dim=1)
    right = F.normalize(reference @ maps["ref_axes"].to(device), dim=1)
    interaction = (left[:, :, None] * right[:, None, :]).flatten(1)
    x = torch.cat((values["query"], editing, reference, interaction, torch.ones_like(left[:, :1])), dim=1)
    return x, gallery, maps


def global_sum(tensor):
    if dist.is_initialized():
        dist.all_reduce(tensor)
    return tensor


def setup_training(args, native, rows, gallery, rank):
    objective = native.replay.objective
    base = torch.empty((len(rows), len(gallery)), device=gallery.device)
    for start in tqdm(range(0, len(rows), args.batch), desc="Cache training gallery logits", disable=rank != 0):
        batch = rows[start:start + args.batch]
        allowed = objective.allowed[objective.category[batch]]
        blocked = objective.blocked[batch]
        ri, ci = torch.where(blocked >= 0)
        allowed[ri, blocked[ri, ci]] = False
        if not allowed.gather(1, objective.target[batch, None]).all():
            raise ValueError("The official training mask excluded the labeled target")
        base[start:start + len(batch)] = (native.scores(batch) / args.temperature).masked_fill(~allowed, -torch.inf)
    return base, objective.target[rows]


def ridge_metric(x, damping):
    metric = x.T @ x / len(x)
    metric.diagonal().add_(damping * metric.diagonal().mean())
    return metric


def fit(args, native, x, gallery, folder, rank, world):
    n = min(args.train_limit or len(x), len(x))
    x = x[:n]
    rows = torch.arange(rank, n, world, device=x.device)
    base, target = setup_training(args, native, rows, gallery, rank)
    left = ridge_metric(x, args.damping)
    right = ridge_metric(gallery, args.damping)
    local_x, truth = x[rows], gallery[target]
    w = x.new_zeros((x.size(1), gallery.size(1)))
    history = []
    checkpoint = folder / "fit_checkpoint.pt"
    if checkpoint.exists():
        state = load_tensor(checkpoint)
        w, history = state["weight"].to(x.device), state["history"]

    def penalize(wt):
        return .5 * args.penalty * ((left @ wt @ right) * wt).sum()

    def statistics(wt, gradient):
        loss = x.new_zeros(())
        if gradient:
            residual = torch.zeros_like(truth)
            mass = x.new_zeros(len(gallery))
            mean_gram = torch.zeros_like(right)
        for start in range(0, len(rows), args.batch):
            sl = slice(start, start + args.batch)
            logits = base[sl] + (local_x[sl] @ wt) @ gallery.T
            loss += F.cross_entropy(logits, target[sl], reduction="sum") / n
            if gradient:
                p = logits.softmax(1)
                mean = p @ gallery
                residual[sl] = truth[sl] - mean
                mass += p.sum(0)
                mean_gram += mean.T @ mean
        objective = global_sum(loss) + penalize(wt)
        if not gradient:
            return objective
        # The score derivative is observed target minus the candidate expectation.
        g = global_sum(local_x.T @ residual) / n - args.penalty * (left @ wt @ right)
        covariance = (gallery.T @ (global_sum(mass)[:, None] * gallery) - global_sum(mean_gram)) / n
        curvature = .5 * (covariance + covariance.T) + args.penalty * right
        direction = torch.linalg.solve(left.double(), g.double())
        direction = torch.linalg.solve(curvature.double(), direction.T).T.float()
        return objective, direction

    for epoch in tqdm(range(len(history), args.steps), desc="Fit conditional image moments", disable=rank != 0):
        value, direction = statistics(w, True)
        if not direction.isfinite().all() or not value.isfinite():
            raise FloatingPointError("Non-finite full-gallery likelihood or preconditioned update")
        step = 1.
        # The Kronecker curvature is approximate; enforce a decrease in actual regularized likelihood.
        while step >= 1 / 256:
            trial = w + step * direction
            next_value = statistics(trial, False)
            accept = (next_value <= value).to(torch.int32)
            if world > 1:
                dist.broadcast(accept, src=0)
            if accept:
                w, value = trial, next_value
                break
            step *= .5
        else:
            step = 0.
        history.append(dict(epoch=epoch + 1, loss=float(value - penalize(w)), objective=float(value), step=step))
        if rank == 0:
            print("moment_readout", history[-1], flush=True)
            save_tensor(checkpoint, dict(weight=w.cpu(), history=history))
        synchronize()
    if rank == 0:
        save_tensor(folder / "head.pt", dict(weight=w.cpu(), temperature=args.temperature,
                                              scope=scope_signature(native.replay.bench), train_queries=n))
        write_json(folder / "history.json", history)
        plot_loss(history, folder / "loss.png")


def evaluate(args, folder, native, maps):
    x, gallery, _ = encode(args, native, "val", maps)
    state = load_tensor(folder / "head.pt")
    delta = state["temperature"] * (x @ state["weight"].to(x.device))
    replay, bench = native.replay, native.replay.bench
    image_ids = {name: i for i, name in enumerate(replay.names)}
    groups = {c: [image_ids[name] for name in names] for c, names in bench.galleries.items()}
    indices = {c: {name: i for i, name in enumerate(names)} for c, names in bench.galleries.items()}
    baseline, result = [], []
    for a in tqdm(range(0, len(x), args.batch), desc="Rank full validation galleries"):
        b = min(a + args.batch, len(x))
        path = folder / "rank_shards" / f"{a:06d}-{b:06d}.json"
        queries = bench.queries[a:b]
        if not path.exists():
            rows = torch.arange(a, b, device=x.device)
            raw = native.scores(rows)
            changed = raw + delta[rows] @ gallery.T
            pair = {}
            for key, table in (("native", raw), ("moments", changed)):
                pair[key] = [rank_query(q, bench.galleries[q.category], s[groups[q.category]], indices[q.category])
                             for q, s in zip(queries, table.cpu().numpy(), strict=True)]
            write_json(path, pair)
        pair = read_json(path)
        for key, ranks in (("native", baseline), ("moments", result)):
            if [row["key"] for row in pair[key]] != [q.key for q in queries]:
                raise ValueError(f"Ranking shard differs from validation scope: {path}")
            ranks.extend(pair[key])
    measured = summarize(args.dataset, result)
    measured.update(native=summarize(args.dataset, baseline)["metrics"], protocol=PROTOCOL, val_scope=scope_signature(bench),
                    train_queries=state["train_queries"], trainable=state["weight"].numel(),
                    paired=effects(bench, result, baseline), cutoffs=paired_cutoffs(args.dataset, baseline, result))
    write_json(folder / "ranks_moments.json", result)
    write_json(folder / "summary.json", measured)
    print(args.dataset, measured["metrics"], measured["paired"], flush=True)


@torch.no_grad()
def run(args, rank, world):
    folder = args.runs / "_checks/platonic_moment_readout" / args.dataset
    if args.train_limit:
        folder = folder / f"first-{args.train_limit}"
    args.patch_root = args.patch_root or args.runs / "_checks/platonic_native_patches"
    config = {}
    if rank == 0:
        config = {k: v for k, v in vars(args).items() if k not in ("clean", "runs", "model_path", "data_root", "patch_root", "dino_root")}
        config.update(source=digest_file(Path(__file__)), adapter=digest_file(native_stage(args) / "adapter.pt"),
                      seed=42, protocol=PROTOCOL, dino={s: digest_file(dino_cache(args, s)) for s in ("train", "val")},
                      patches={s: {p: digest_file(args.patch_root / args.dataset / s / p) for p in
                                   ("config.json", "complete.json")} for s in ("train", "val")})
    with stage_directory(folder, config, args.clean, rank):
        if (folder / "summary.json").exists():
            return
        if not (folder / "head.pt").exists():
            native = load_native(args, "train")
            if rank == 0 and not (folder / "fit_features.pt").exists():
                x, gallery, maps = encode(args, native, "train")
                save_tensor(folder / "bases.pt", maps)
                save_tensor(folder / "fit_features.pt", dict(x=x.cpu(), gallery=gallery.cpu()))
            synchronize()
            training = load_tensor(folder / "fit_features.pt")
            device = native.coords.device
            fit(args, native, training["x"].to(device), training["gallery"].to(device), folder, rank, world)
            del native, training
        synchronize()
        if rank == 0:
            evaluate(args, folder, load_native(args, "val"), load_tensor(folder / "bases.pt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    p.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    p.add_argument("--patch-root", type=Path)
    p.add_argument("--dino-root", type=Path)
    p.add_argument("--channels", type=int, default=48)
    p.add_argument("--width", type=int, default=96)
    p.add_argument("--cross-width", type=int, default=16)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--temperature", type=float, default=.05)
    p.add_argument("--penalty", type=float, default=.5)
    p.add_argument("--damping", type=float, default=.25)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--clean", action="store_true")
    args = p.parse_args()
    if (min(args.channels, args.width, args.cross_width, args.steps, args.batch) <= 0 or args.train_limit < 0
            or not all(math.isfinite(v) and v > 0 for v in (args.temperature, args.penalty, args.damping))):
        p.error("Expected positive dimensions, likelihood options and a nonnegative training limit")
    with distributed() as (rank, world, _):
        run(args, rank, world)
