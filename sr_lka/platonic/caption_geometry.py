"""Distill absolute training-image captions into an edit-specific retrieval score.

Frozen target-caption supervision follows Byun et al., ICCV 2025, section 3.
Unlike their text-encoder update, both encoders stay frozen here. Only the two
ridge readouts and their training-only calibration are fitted.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from tqdm import tqdm

from evaluate import query_rankings
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, scope_signature, summarize
from runtime import atomic_file, digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.assignment_inference import QueryShards, assignment_coordinates
from sr_lka.platonic.caption_targets import load_caption_targets, snapshot_path
from sr_lka.platonic.kernel_target import group_folds, load_frozen
from sr_lka.platonic.local_assignment import LocalQueryShards
from sr_lka.platonic.raw_verify import official_gallery
from sr_lka.platonic.transfer import load_dino, native_stage


def basis(values, width):
    # Partial whitening tempers generic caption directions without amplifying tiny eigenvalues.
    mean = values.mean(0)
    x = values - mean
    vals, axes = torch.linalg.eigh((x.T @ x) / len(x))
    vals, axes = vals[-width:].clamp_min(0), axes[:, -width:]
    if len(x) <= width or vals[0] <= 0:
        raise ValueError(f"Insufficient variance for {width} semantic axes")
    return mean.cpu(), (axes * (vals + .1 * vals.mean()).rsqrt().sqrt()).cpu()


def coords(values, frame):
    mean, axes = frame
    return F.normalize((values - mean.to(values)) @ axes.to(values), dim=1)


def ridge(x, y, penalty, refs=None):
    # Average within-reference squared contrasts equal a centered regression in each group.
    # This gives edits of the same source extra supervision while keeping all ordinary triples.
    mx, my = x.mean(0), y.mean(0)
    x, y = x - mx, y - my
    gram, rhs = x.T @ x, x.T @ y
    if refs is not None:
        unique, group, counts = refs.unique(return_inverse=True, return_counts=True)
        def within(v):
            means = v.new_zeros((len(unique), v.size(1))).index_add_(0, group, v) / counts[:, None]
            return v - means[group]
        dx, dy = within(x), within(y)
        gram.add_(dx.T @ dx)
        rhs.add_(dx.T @ dy)
    reg = penalty * gram.diagonal().mean()
    gram.diagonal().add_(reg)
    return mx.cpu(), my.cpu(), torch.linalg.solve(gram, rhs).cpu()


def apply_ridge(x, fitted):
    mx, my, weight = fitted
    return (x - mx.to(x)) @ weight.to(x) + my.to(x)


def feature_blocks(data, frame, rows):
    image = torch.cat([coords(x, f) for x, f in zip(data.gallery, frame["image"], strict=True)], 1)
    text = coords(data.keys[1][rows], frame["text"])
    query = coords(data.keys[0][rows], frame["query"])
    ref = image[data.refs[rows]]
    # Ground language in the reference using matching axes of the frozen Qwen image/text space.
    text_visual = coords(data.keys[1][rows], frame["image"][0])
    binding = F.normalize(text_visual * ref[:, :text_visual.size(1)], dim=1)
    return image, ref, torch.cat((query, text, ref, binding), 1)


def fit(data, labels, captions, rows, args):
    targets = labels[rows].unique()
    frame = dict(image=[basis(x[targets], args.width) for x in data.gallery],
                 text=basis(data.keys[1][rows], args.width), query=basis(data.keys[0][rows], args.width),
                 semantic=basis(captions[targets], args.width))
    image, ref, query = feature_blocks(data, frame, rows)
    y = coords(captions[targets], frame["semantic"])
    frame["gallery_map"] = ridge(image[targets], y, args.ridge)
    target = coords(captions[labels[rows]], frame["semantic"])
    frame["query_map"] = ridge(query, target, args.ridge, refs=data.refs[rows])
    frame["ref_map"] = ridge(ref, target, args.ridge)
    return frame


def predict(data, frame, rows):
    image, ref, queries = feature_blocks(data, frame, rows)
    # The parent already scores reference resemblance. Retain what the desired target
    # description gains after the user's edit becomes known.
    update = apply_ridge(queries, frame["query_map"]) - apply_ridge(ref, frame["ref_map"])
    return F.normalize(update, dim=1), F.normalize(apply_ridge(image, frame["gallery_map"]), dim=1)


def train(args, dest, caption_dir, rank, world, device):
    train = load_frozen(args, "train", device)
    info = read_json(caption_dir / "config.json")
    ids, _, vectors = load_caption_targets(caption_dir, 0)
    if (info["dataset"] != args.dataset or info["scope"] != scope_signature(train.bench)
            or info["source"] != args.caption_source or set(ids) != {q.target for q in train.bench.queries}
            or info["model"] != read_json(native_stage(args) / "config.json")["base_model"]
            or info["wrapper"] != digest_file(args.model_path / "scripts/qwen3_vl_embedding.py")):
        raise ValueError("Absolute captions must cover exactly the published training targets")
    positions = {n: i for i, n in enumerate(train.names)}
    captions = vectors.new_zeros((len(train.names), vectors.size(1)), device=device)
    captions[[positions[n] for n in ids]] = vectors.to(device)
    objective = GalleryObjective(train.bench, train.bench.queries, train.names, train.gallery[0])
    labels, folds = objective.target, group_folds(train.refs)
    grid = [0., .05, .10, .15, .20, .25, .30, .35, .40]
    all_rows = torch.arange(len(labels), device=device)
    # Separate fits run independently across GPUs. No parameters or labels cross folds.
    for k in range(rank, 4, world):
        if k == 3:
            if not (dest / "head.pt").is_file():
                save_tensor(dest / "head.pt", fit(train, labels, captions, all_rows, args))
            continue
        path = dest / f"fold-{k}.json"
        if path.is_file():
            continue
        held = all_rows[folds == k]
        held_images = torch.zeros(len(train.names), dtype=torch.bool, device=device)
        held_images[labels[held]] = True
        keep = all_rows[(folds != k) & ~held_images[labels]]
        head = fit(train, labels, captions, keep, args)
        h, g = predict(train, head, held)
        losses = torch.zeros(len(grid), dtype=torch.float64, device=device)
        for a, b in tqdm(shards(len(held), args.batch), desc=f"Caption calibration fold {k}", disable=rank != 0):
            rows = held[a:b]
            original = train.keys[0][rows] @ train.gallery[0].T
            delta = h[a:b] @ g.T
            # GalleryObjective returns the sum over this batch, including its final short batch.
            for i, weight in enumerate(grid):
                losses[i] += objective.loss_from_scores(original + weight * delta, rows, args.temperature).double()
        write_json(path, dict(grid=grid, summed_ce=losses.tolist(), fit=len(keep), held=len(held),
                              fit_images=labels[keep].unique().numel(), held_images=labels[held].unique().numel()))
    synchronize()
    if rank == 0:
        parts = [read_json(dest / f"fold-{k}.json") for k in range(3)]
        if any(p["grid"] != grid for p in parts) or sum(p["held"] for p in parts) != len(labels):
            raise ValueError("Incomplete training-only calibration folds")
        curve = torch.tensor([p["summed_ce"] for p in parts], dtype=torch.float64).sum(0) / len(labels)
        best = grid[int(curve.argmin())]
        result = dict(grid=grid, heldout_ce=curve.tolist(), frozen_weight=best, weight=best * .5,
                      queries=len(labels), target_captions=len(ids), fit="reference- and target-disjoint calibration")
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
        ax.plot(grid, curve.tolist(), "o-")
        ax.set(xlabel="Caption score weight", ylabel="Grouped held-out retrieval loss")
        with atomic_file(dest / "calibration.png", "wb") as f:
            fig.savefig(f, format="png", dpi=150)
        plt.close(fig)
        write_json(dest / "training.json", result)
        print(args.dataset, result, flush=True)
    synchronize()


def validate(args, dest, parent, deployed, rank, world, device):
    val = load_frozen(args, "val", device)
    bench, names = val.bench, val.names
    formal = native_stage(args).parents[1] / "eval/sr_lka/val/all"
    published, official = read_json(deployed / "config.json"), read_json(formal / "config.json")
    if (published["scope"] != scope_signature(bench) or published["protocol"] != PROTOCOL
            or published["query_source"] != "cached pooled edits" or published["official"] != digest_file(formal/"config.json")
            or published["axes"] != digest_file(parent / "axes.pt") or published["head"] != digest_file(parent / "head.pt")):
        raise ValueError("Formal edit-assignment baseline differs in scope, source or weights")
    axes = load_tensor(parent / "axes.pt")
    width = axes["image_pca"][0][0].numel()
    cfg = load_tensor(native_stage(args) / "adapter.pt")["model_args"]
    gallery = official_gallery(bench, formal.parent / "gallery_cache", official, width + cfg["rank"] + 1)
    dino = load_dino(args, "val", SimpleNamespace(bench=bench, images=gallery, names=names))
    raw = F.normalize(gallery[:, :width], dim=1)
    parent_g = assignment_coordinates((raw, dino), axes, "image", device)
    gallery = torch.cat((gallery, parent_g.cpu()), 1)
    val.gallery = (raw.to(device), dino.to(device))
    pred, visual = predict(val, load_tensor(dest / "head.pt"), torch.arange(len(bench.queries), device=device))
    alpha = read_json(dest / "training.json")["weight"]
    extra = (alpha * pred).cpu()
    if not ((visual.norm(dim=1) - 1).abs() < 2e-5).all():
        raise ValueError("Caption surrogate gallery has nonunit rows")
    pos = {name: i for i, name in enumerate(names)}
    cols = {c: [pos[n] for n in ids] for c, ids in bench.galleries.items()}
    batch, files = official["batch_size"], deployed / "query_features"

    def rank_with(matrix, queries, path):
        return query_rankings(bench, queries, {c: normalized_features(matrix[ix]) for c, ix in cols.items()},
                              path, batch, rank, world)

    ref_dir = dest / "parent_rankings"
    baseline = rank_with(gallery, QueryShards(bench, files, ref_dir, batch, rank, world, True), ref_dir)
    if rank == 0:
        archive = [r for a, b in shards(len(bench.queries), batch)
                   for r in read_json(shard_file(deployed / "rankings", a, b, "json"))]
        if archive != baseline:
            raise ValueError("Edit-assignment scores did not reproduce published query rankings")
    synchronize()
    new_dir = dest / "rankings"
    if alpha:
        result = rank_with(torch.cat((gallery, visual.cpu()), 1),
                           LocalQueryShards(bench, files, new_dir, batch, rank, world, extra), new_dir)
    else:
        result = rank_with(gallery, QueryShards(bench, files, new_dir, batch, rank, world, True), new_dir)
    if rank == 0:
        summary = dict(protocol=PROTOCOL, scope=published["scope"], queries=len(result), parent_parity=True,
                       metrics=summarize(bench.dataset, result)["metrics"], parent=summarize(bench.dataset, baseline)["metrics"],
                       weight=alpha, paired=effects(bench, result, baseline), cutoffs=paired_cutoffs(bench.dataset, baseline, result))
        write_json(dest / "summary.json", summary)
        print(args.dataset, summary, flush=True)


@torch.inference_mode()
def run(args, rank, world, device):
    checks = args.runs / "_checks"
    parent = checks / "platonic_edit_assignment" / args.dataset
    deployed = args.runs / args.dataset / "sr_lka_edit_assignment_cached/eval/sr_lka/val/all"
    caption_dir = checks / "platonic_caption_targets" / args.caption_source / args.dataset / "train"
    dest = checks / "platonic_caption_geometry" / args.caption_source / args.dataset
    config = {}
    if rank == 0:
        n = read_json(caption_dir / "config.json")["total_targets"]
        config = dict(dataset=args.dataset, protocol=PROTOCOL, seed=42, width=args.width, ridge=args.ridge,
                      temperature=args.temperature, batch=args.batch, code=digest_file(Path(__file__)),
                      caption_receipt=digest_file(snapshot_path(caption_dir, n).with_suffix(".json")),
                      parent_axes=digest_file(parent / "axes.pt"), parent_head=digest_file(parent / "head.pt"),
                      parent_eval=digest_file(deployed / "complete.json"),
                      cache={s: digest_file(checks / "platonic_dino" / args.dataset / s / "complete.json")
                             for s in ("train", "val")})
    with stage_directory(dest, config, args.clean, rank):
        if (dest / "summary.json").is_file():
            if rank == 0:
                print(read_json(dest / "summary.json"), flush=True)
            return
        if not (dest / "training.json").is_file():
            train(args, dest, caption_dir, rank, world, device)
        validate(args, dest, parent, deployed, rank, world, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--caption-source", choices=("dqu",), default="dqu")
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--ridge", type=float, default=.35)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if min(args.width, args.batch, args.ridge, args.temperature) <= 0:
        parser.error("Expected positive representation width, batch size, ridge and temperature")
    with distributed() as runtime:
        run(args, *runtime)
