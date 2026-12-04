"""Read residual local appearance from pairs of distinct edits to the same reference."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from evaluate import query_rankings
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, scope_signature, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import load_tensor
from sr_lka.platonic.assignment_inference import QueryShards, assignment_coordinates
from sr_lka.platonic.edit_assignment import AssignmentObjective, alternatives, encode, inverse_sqrt, project
from sr_lka.platonic.native_patches import load_native_patches
from sr_lka.platonic.raw_verify import official_gallery
from sr_lka.platonic.transfer import load_dino, load_native, native_stage
from sr_lka.train_dual_view import fit_phase


def patch_index(root, split, names):
    directory = root / split
    ids = read_json(directory / "complete.json")["ids"]
    if len(ids) != len(names) or set(ids) != set(names):
        raise ValueError(f"Native patches must cover the exact {split} image index")
    table, basis = load_native_patches(directory, ids)
    by_id = {v: i for i, v in enumerate(ids)}
    return table, torch.tensor([by_id[v] for v in names]), basis


def visual_words(table, device):
    # Spherical k-means and intra-normalized residual aggregation follow AnyLoc:
    # https://github.com/AnyLoc/AnyLoc/blob/main/utilities.py
    rng = torch.Generator().manual_seed(42)
    rows = torch.randperm(len(table), generator=rng)[:2048]
    cols = torch.stack([torch.randperm(table.size(1), generator=rng)[:32] for _ in rows])
    samples = F.normalize(table[rows[:, None], cols].flatten(0, 1).to(device).float(), dim=1)
    centers = samples[torch.randperm(len(samples), generator=rng)[:16].to(device)]
    for _ in range(20):
        assignment = (samples @ centers.T).argmax(1)
        membership = F.one_hot(assignment, len(centers)).float()
        updated = membership.T @ samples
        centers = torch.where(updated.norm(dim=1, keepdim=True) > 0, F.normalize(updated, dim=1), centers)
    return centers


def describe(table, order, centers):
    # The histogram records how often a visual word occurs. Its VLAD block records
    # how the observed patches differ from that word. Both have unit total norm.
    rows = []
    for chunk in order.split(96):
        patches = F.normalize(table[chunk].to(centers).float(), dim=2)
        membership = F.one_hot((patches @ centers.T).argmax(2), len(centers)).to(patches)
        counts = membership.sum(1)
        residual = membership.transpose(1, 2) @ patches - counts[:, :, None] * centers
        vlad = F.normalize(F.normalize(residual, dim=2).flatten(1), dim=1)
        histogram = F.normalize(counts.sqrt(), dim=1)
        rows.append(torch.cat((vlad, histogram), 1))
    return torch.cat(rows)


def word_features(native, parent):
    return project((native.text, native.replay.edit), parent["word_pca"])


def image_features(vlad, global_coords, frame):
    residual = (vlad - frame["vlad_mean"].to(vlad)) @ frame["pca"].to(vlad)
    residual -= (global_coords - frame["global_mean"].to(vlad)) @ frame["prediction"].to(vlad)
    return F.normalize(residual @ frame["visual_axes"].to(vlad), dim=1)


def fit_frame(vlad, global_coords, words, targets, pairs, weights, centers, basis):
    mean = vlad.mean(0)
    centered = vlad - mean
    # Randomized PCA with modest oversampling avoids a very large full SVD.
    with torch.random.fork_rng(devices=[vlad.device]):
        torch.manual_seed(42)
        _, _, pca = torch.pca_lowrank(centered, q=112, center=False, niter=3)
    pca = pca[:, :96].contiguous()
    visual = centered @ pca
    a, b = pairs
    left, right = targets[a], targets[b]
    weight = (weights / weights.sum()).double().sqrt()[:, None]
    dg = (global_coords[left] - global_coords[right]).double() * weight
    dv = (visual[left] - visual[right]).double() * weight
    dw = (words[a] - words[b]).double() * weight
    cov = dg.T @ dg
    damp = .10 * cov.diagonal().mean().clamp_min(1.e-12)
    prediction = torch.linalg.solve(cov + damp * torch.eye(len(cov), device=cov.device, dtype=cov.dtype), dg.T @ dv)
    remaining = dv - dg @ prediction
    lmat, rmat = inverse_sqrt(dw), inverse_sqrt(remaining)
    u, corr, vh = torch.linalg.svd(lmat @ (dw.T @ remaining) @ rmat, full_matrices=False)
    gain = corr[:48].clamp(0, 1).sqrt()
    params = dict(centers=centers, vlad_mean=mean, pca=pca, global_mean=global_coords.mean(0),
                  prediction=prediction, word_axes=(lmat @ u[:, :len(gain)]) * gain,
                  visual_axes=(rmat @ vh.T[:, :len(gain)]) * gain)
    frame = {key: value.float().cpu() for key, value in params.items()}
    frame.update(patch_basis=basis, num_pairs=len(a), residual_fraction=float(remaining.square().sum() /
                 dv.square().sum().clamp_min(1.e-12)), correlations=corr[:len(gain)].float().cpu())
    return frame


class ResidualWeights(nn.Module):
    """Only the local coefficients are optimized; zero exactly recovers the fitted parent score."""

    def __init__(self, parent_weights, local_width):
        super().__init__()
        self.register_buffer("fixed", .32 * parent_weights["log_scales"].sigmoid())
        self.local = nn.Parameter(torch.zeros(local_width))

    def local_query(self, coords):
        return coords * (.10 * self.local.tanh())

    def forward(self, coords):
        return torch.cat((coords[:, :len(self.fixed)] * self.fixed,
                          self.local_query(coords[:, len(self.fixed):])), 1)


def publish_index(path, names, vectors, basis):
    if not (vectors.norm(dim=1) - 1).abs().lt(2.e-5).all():
        raise ValueError("Local gallery rows must have unit norm for the official cosine ranking")
    save_tensor(path, dict(ids=list(names), vectors=vectors.cpu(), patch_basis=basis))


def read_index(path, names, basis, device):
    archive = load_tensor(path)
    if archive["patch_basis"] != basis or archive["ids"] != list(names):
        raise ValueError(f"Gallery order or patch PCA changed in {path}")
    return archive["vectors"].to(device)


def local_queries(words, frame):
    return F.normalize(words @ frame["word_axes"].to(words), dim=1)


def train_head(args, folder, patch_root, parent, weights, rank, world, device):
    native = load_native(args, "train")
    names = native.replay.names
    old_h, old_g = encode(native, load_dino(args, "train", native.replay), parent)
    words = word_features(native, parent)
    pairs, w, partners = alternatives(native.replay)
    frame_file, idx = folder / "frame.pt", folder / "train_images.pt"
    if rank == 0 and (not frame_file.exists() or not idx.exists()):
        table, order, basis = patch_index(patch_root, "train", names)
        centers = load_tensor(frame_file)["centers"].to(device) if frame_file.exists() else visual_words(table, device)
        vlad = describe(table, order, centers)
        if not frame_file.exists():
            frame = fit_frame(vlad, old_g, words, native.replay.objective.target, pairs, w, centers, basis)
            save_tensor(frame_file, frame)
        frame = load_tensor(frame_file)
        if frame["patch_basis"] != basis:
            raise ValueError("Training patch projection changed")
        publish_index(idx, names, image_features(vlad, old_g, frame), basis)
        del table, vlad
    synchronize()
    frame = load_tensor(frame_file)
    local_h = local_queries(words, frame)
    h = torch.cat((old_h, local_h), 1)
    g = torch.cat((old_g, read_index(idx, names, frame["patch_basis"], device)), 1)
    head = ResidualWeights(weights, local_h.size(1)).to(device)
    objective = AssignmentObjective(native, h, g, partners)

    def scores(rows):
        return native.scores(rows) + head(h[rows]) @ g.T, head

    history = fit_phase(head, scores, objective, args, folder, "view", rank, world)
    if rank == 0:
        save_tensor(folder / "head.pt", dict(local=head.local.detach().cpu()))
        write_json(folder / "training.json", dict(history=history, training_pairs=frame["num_pairs"],
                   residual_fraction=frame["residual_fraction"], local_parameters=head.local.numel()))


class LocalQueryShards(QueryShards):
    def __init__(self, bench, cache, output, batch, rank, world, local):
        super().__init__(bench, cache, output, batch, rank, world, True)
        self.local = local
        self.intervals = iter([(a, b) for a, b in shards(len(bench.queries), batch, rank, world)
                               if not shard_file(output, a, b, "json").is_file()])

    def encode_query(self, paths, edits):
        a, b = next(self.intervals)
        return torch.cat((super().encode_query(paths, edits), self.local[a:b]), 1)


@torch.inference_mode()
def validate(args, folder, patch_root, parent_dir, deployed, parent, weights, rank, world, device):
    val = load_native(args, "val")
    bench = val.replay.bench
    names = list(bench.image_paths)
    official_dir = native_stage(args).parents[1] / "eval/sr_lka/val/all"
    official = read_json(official_dir / "config.json")
    signature = read_json(deployed / "config.json")
    if (signature["scope"] != scope_signature(bench) or signature["protocol"] != PROTOCOL
            or signature["official"] != digest_file(official_dir / "config.json")
            or signature["head"] != digest_file(parent_dir / "head.pt")
            or signature["axes"] != digest_file(parent_dir / "axes.pt")
            or signature["query_source"] != "cached pooled edits"):
        raise ValueError("Published parent result differs in data, query source, protocol, or learned head")
    model = load_tensor(native_stage(args) / "adapter.pt")["model_args"]
    width = parent["image_pca"][0][0].numel()
    gallery = official_gallery(bench, official_dir.parent / "gallery_cache", official, width + model["rank"] + 1)
    dino = load_dino(args, "val", SimpleNamespace(bench=bench, names=names, images=gallery))
    old_g = assignment_coordinates((F.normalize(gallery[:, :width], dim=1), dino), parent, "image", device)
    frame = load_tensor(folder / "frame.pt")
    cache = folder / "val_images.pt"
    if rank == 0 and not cache.exists():
        table, order, basis = patch_index(patch_root, "val", names)
        if basis != frame["patch_basis"]:
            raise ValueError("Validation patches use a different training PCA")
        vlad = describe(table, order, frame["centers"].to(device))
        publish_index(cache, names, image_features(vlad, old_g, frame), basis)
        del table, vlad
    synchronize()
    local_g = read_index(cache, names, frame["patch_basis"], "cpu")
    head = ResidualWeights(weights, local_g.size(1)).to(device)
    head.local.copy_(load_tensor(folder / "head.pt")["local"])
    local_h = head.local_query(local_queries(word_features(val, parent), frame)).cpu()
    gallery = torch.cat((gallery, old_g.cpu()), 1)
    pos = {name: i for i, name in enumerate(names)}
    cols = {c: [pos[n] for n in ids] for c, ids in bench.galleries.items()}
    batch = official["batch_size"]
    files = deployed / "query_features"

    def rank_with(matrix, query, output):
        return query_rankings(bench, query, {c: normalized_features(matrix[ix]) for c, ix in cols.items()},
                              output, batch, rank, world)

    old_dir, new_dir = folder / "parent_rankings", folder / "rankings"
    old = rank_with(gallery, QueryShards(bench, files, old_dir, batch, rank, world, True), old_dir)
    if rank == 0:
        published = [row for a, b in shards(len(bench.queries), batch)
                     for row in read_json(shard_file(deployed / "rankings", a, b, "json"))]
        if old != published:
            diff = [q.key for q, x, y in zip(bench.queries, old, published, strict=True) if x != y]
            write_json(folder / "parity_differences.json", diff)
            raise ValueError(f"Parent rankings differ for {len(diff)} queries")
    synchronize()
    enhanced = torch.cat((gallery, local_g), 1)
    new = rank_with(enhanced, LocalQueryShards(bench, files, new_dir, batch, rank, world, local_h), new_dir)
    if rank == 0:
        summary = dict(protocol=PROTOCOL, scope=signature["scope"], queries=len(new), parent_parity=True,
                       metrics=summarize(bench.dataset, new)["metrics"], parent=summarize(bench.dataset, old)["metrics"],
                       paired=effects(bench, new, old), cutoffs=paired_cutoffs(bench.dataset, old, new))
        write_json(folder / "summary.json", summary)
        print(args.dataset, summary, flush=True)


def run(args, rank, world, device):
    checks = args.runs / "_checks"
    root = checks / "platonic_native_patches" / args.dataset
    parent_dir = checks / "platonic_edit_assignment" / args.dataset
    deployed = args.runs / args.dataset / "sr_lka_edit_assignment_cached/eval/sr_lka/val/all"
    dest = checks / "platonic_local_assignment" / args.dataset
    cfg = {}
    if rank == 0:
        cfg = dict(dataset=args.dataset, seed=42, protocol=PROTOCOL, code=digest_file(Path(__file__)),
                   parent_head=digest_file(parent_dir / "head.pt"), parent_axes=digest_file(parent_dir / "axes.pt"),
                   parent_evaluation=digest_file(deployed / "complete.json"), epochs=args.epochs, lr=args.lr,
                   global_batch=args.global_batch, temperature=args.temperature,
                   patches={s: digest_file(root / s / "complete.json") for s in ("train", "val")})
    with stage_directory(dest, cfg, args.clean, rank):
        if (dest / "summary.json").is_file():
            if rank == 0:
                print(args.dataset, read_json(dest / "summary.json"), flush=True)
            return
        parent = load_tensor(parent_dir / "axes.pt")
        weights = load_tensor(parent_dir / "head.pt")["scales"]
        if not (dest / "head.pt").is_file():
            train_head(args, dest, root, parent, weights, rank, world, device)
        synchronize()
        validate(args, dest, root, parent_dir, deployed, parent, weights, rank, world, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--global-batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=.003)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.global_batch, args.lr, args.temperature) <= 0:
        parser.error("Expected positive optimization parameters")
    with distributed() as runtime:
        run(args, *runtime)
