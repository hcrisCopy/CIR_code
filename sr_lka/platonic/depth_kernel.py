"""Measure what each depth of the frozen backbone knows, in kernel geometry.

The three-depth local score is not monotone in depth: the mid block wins Rs@1, the
early block wins R@50 and the last block loses both. If depth were only "more
computation" the profile would be flat or monotone, so the depths must be carrying
different information. This module measures the difference without a retrieval run
and without a learned weight, so every number below is a property of the frozen
representation rather than of a calibration.

Five measurements, from coarse to specific:

1. Spatial budget. Within-image token variance over between-image token variance.
   This is the share of the representation that encodes *where* something is rather
   than *what* it is, and it is exactly the share a non-pooled score spends.
2. Intrinsic dimension. Participation ratio of the token spectrum and of the
   image-mean spectrum.
3. Converged kernel. Linear CKA between the depths, and between each depth and
   DINOv3. The Platonic representation hypothesis predicts that a more capable
   representation has a kernel closer to the shared one; on the depth axis that
   becomes a monotonicity test against an encoder from a different family.
4. Shared latent. Ridge CCA between depths, with directions fitted on one half of
   the images and scored on the other, against a permutation null. Canonical
   correlations near one mean the two depths are re-parameterisations of one latent
   variable, and the directions that fall under the null are the only place where
   aggregation could add information.
5. Edit direction. Cosine between the per-query visual displacement at two depths.
   A large cosine means one displacement operator serves all depths; a small one
   means the edit is re-expressed at each depth and cannot be pooled as one vector.

Nothing here is trained, and nothing depends on the retrieval metric, so the same
code path measures both datasets.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from data import load_split
from runtime import distributed, write_json
from sr_lka.features import load_tensor
from sr_lka.platonic.patch_store import patch_directory


LAYERS = ("7", "14", "final")
CCA_RANK = 512
CCA_RIDGE = 2e-2
TOP = 8
SUBSPACE = 32
TRANSFER_RANK = 256
PEERS = 8
TOKEN_SAMPLE = 120000
PERMUTATIONS = 3
SEED = 42


def cache_file(directory, layer):
    return directory / ("final.pt" if layer == "final" else f"layer-{layer}.pt")


def read_cache(directory):
    """Gallery order and per-image token counts, shared by every depth."""
    config = json.load(open(directory / "config.json", encoding="utf-8"))
    lengths = load_tensor(directory / "lengths.pt")
    if len(lengths) != len(config["images"]):
        raise ValueError(f"{len(lengths)} token counts for {len(config['images'])} images")
    if int(lengths.sum()) <= 0:
        raise ValueError("Empty patch cache")
    return config["images"], lengths


@torch.no_grad()
def moments(directory, layer, lengths):
    """Image-mean token vector and mean within-image token energy, one pass per depth."""
    tiles = load_tensor(cache_file(directory, layer))
    if tiles.dim() != 2:
        raise ValueError(f"Expected a flat patch table, found {tuple(tiles.shape)}")
    means = torch.empty(len(lengths), tiles.size(1), dtype=torch.float32)
    within = torch.empty(len(lengths), dtype=torch.float32)
    start = 0
    for i in range(len(lengths)):
        end = start + int(lengths[i])
        if end <= start:
            raise ValueError(f"Image {i} has no visual token")
        span = tiles[start:end].float()
        centre = span.mean(0)
        means[i] = centre
        within[i] = ((span - centre) ** 2).sum(1).mean()
        start = end
    if start != tiles.size(0):
        raise ValueError(f"Patch table has {tiles.size(0)} rows but the counts sum to {start}")
    return means, within, tiles


def participation(x, sample=TOKEN_SAMPLE):
    """Participation ratio and the rank that holds 90% of the energy."""
    if x.size(0) > sample:
        step = x.size(0) / sample
        x = x[(torch.arange(sample) * step).long()]
    centred = x.float() - x.float().mean(0, keepdim=True)
    values = torch.linalg.svdvals(centred) ** 2
    values = values[values > 0]
    return float(values.sum() ** 2 / (values ** 2).sum()), int((values.cumsum(0) < .9 * values.sum()).sum()) + 1


def linear_cka(x, y):
    """Feature-space CKA from the Gram matrices, which is exact and order invariant."""
    if x.size(0) != y.size(0):
        raise ValueError("CKA needs one row per image on both sides")
    xc = x - x.mean(0, keepdim=True)
    yc = y - y.mean(0, keepdim=True)
    gx, gy = xc @ xc.T, yc @ yc.T
    denominator = float(gx.norm() * gy.norm())
    if denominator <= 0:
        raise ValueError("Degenerate kernel")
    return float((gx * gy).sum()) / denominator


def whitener(x, rank, ridge):
    """Ridge-regularised whitening of a centred design matrix."""
    centred = x - x.mean(0, keepdim=True)
    _, s, vt = torch.linalg.svd(centred, full_matrices=False)
    keep = min(rank, s.numel())
    variance = (s[:keep] ** 2) / max(centred.size(0) - 1, 1)
    penalty = ridge * variance.mean()
    return centred, vt[:keep].T / torch.sqrt(variance + penalty)


def fit_canonical(x, y, rank=CCA_RANK, ridge=CCA_RIDGE):
    """Canonical directions of two blocks, as bases held-out rows are projected on."""
    xc, wx = whitener(x, rank, ridge)
    yc, wy = whitener(y, rank, ridge)
    cross = (xc @ wx).T @ (yc @ wy) / max(x.size(0) - 1, 1)
    u, _, vt = torch.linalg.svd(cross, full_matrices=False)
    return wx @ u, wy @ vt.T


def projected_correlation(a, b, top=TOP):
    """Canonical correlations after stand ardising each projected direction."""
    a = a - a.mean(0, keepdim=True)
    b = b - b.mean(0, keepdim=True)
    a = a / a.norm(dim=0, keepdim=True).clamp_min(1e-8)
    b = b / b.norm(dim=0, keepdim=True).clamp_min(1e-8)
    return (a * b).sum(0)[:min(top, a.size(1), b.size(1))]


def held_out_canonical(x, y, rows_fit, rows_test):
    """Canonical correlations of directions fitted on one block of images, scored on another.

    The permutation arm repeats the whole protocol against a shuffled target, so the
    numbers it reports are what this rank and this many rows produce by chance. Using
    grouped halves keeps a reference group out of both sides at once.
    """
    dx, dy = fit_canonical(x[rows_fit], y[rows_fit])
    real = projected_correlation(x[rows_test] @ dx, y[rows_test] @ dy)
    generator = torch.Generator().manual_seed(SEED)
    null = []
    for _ in range(PERMUTATIONS):
        shuffled = y[rows_fit][torch.randperm(len(rows_fit), generator=generator)]
        test = y[rows_test][torch.randperm(len(rows_test), generator=generator)]
        ex, ey = fit_canonical(x[rows_fit], shuffled)
        null.append(projected_correlation(x[rows_test] @ ex, test @ ey))
    return real, torch.stack(null).mean(0)


def transfer_r2(source, target, rows_fit, rows_test, rank=TRANSFER_RANK, ridge=1e-3):
    """Held-out share of the target's leading directions a linear map from the source explains.

    The target is reduced to its own top directions before the fit, and the fit itself is
    ridge regularised with a penalty relative to the mean direction variance. Without the
    reduction the statistic would report the ratio of fit rows to feature count, because a
    CIRR half holds fewer images than the block has dimensions.
    """
    centre = target[rows_fit].mean(0, keepdim=True)
    _, _, vt = torch.linalg.svd(target[rows_fit] - centre, full_matrices=False)
    basis = vt[:min(rank, vt.size(0))].T
    reduced = (target - centre) @ basis
    source_centre = source[rows_fit].mean(0, keepdim=True)
    x = source[rows_fit] - source_centre
    y = reduced[rows_fit] - reduced[rows_fit].mean(0, keepdim=True)
    gram = x.T @ x
    gram += torch.eye(gram.size(0)) * (ridge * gram.diagonal().mean())
    weight = torch.linalg.solve(gram, x.T @ y)
    residual = reduced[rows_test] - (source[rows_test] - source_centre) @ weight
    energy = float(reduced[rows_test].pow(2).sum())
    explained = float(1 - residual.pow(2).sum() / energy)
    return explained, energy / float((target[rows_test] - centre).pow(2).sum())


def blocks(bench, names):
    """Images that must not straddle the halves, keyed by a stable label.

    CIRR candidates share a reference and are near duplicates of each other, so the
    reference is the blocking unit. FashionIQ images have no such structure and each
    image is its own block.
    """
    label = {}
    by_reference = {}
    for query in bench.queries:
        for member in (query.group or (query.reference,)):
            by_reference.setdefault(query.reference, set()).add(member)
    if bench.dataset == "cirr":
        for key, members in by_reference.items():
            for member in members:
                label[member] = key
    else:
        for name in names:
            label[name] = name
    return label


def group_halves(names, label):
    rows = [[], []]
    for i, name in enumerate(names):
        if name not in label:
            raise KeyError(f"{name} has no blocking label")
        rows[hashlib.sha256(label[name].encode()).digest()[0] % 2].append(i)
    if min(len(rows[0]), len(rows[1])) < 100:
        raise ValueError(f"Unbalanced halves: {len(rows[0])} vs {len(rows[1])}")
    return torch.tensor(rows[0]), torch.tensor(rows[1])


def reference_groups(bench):
    """Images sharing a reference, which is the population a subset rank is over."""
    groups = {}
    for query in bench.queries:
        if query.group:
            groups.setdefault(query.reference, set()).update(query.group)
    return {key: sorted(v) for key, v in groups.items()}


def peer_groups(dino, names, peers=PEERS):
    """Dictionary-free peer sets: the nearest neighbours of an image in the anchor encoder.

    FashionIQ has no reference group, so the depth comparison needs a population that
    both datasets have. The nearest neighbours in DINOv3 are independent of every Qwen
    depth, which makes the resulting ratio comparable across depths.
    """
    unit = torch.nn.functional.normalize(dino.float(), dim=-1)
    groups = {}
    for start in range(0, len(names), 1024):
        block = unit[start:start + 1024] @ unit.T
        block[torch.arange(block.size(0)), torch.arange(start, start + block.size(0))] = -1
        for offset, row in enumerate(block.topk(peers, dim=1).indices.tolist()):
            groups[f"peer:{names[start + offset]}"] = [names[start + offset]] + [names[i] for i in row]
    return groups


def within_over_total(means, index, groups, minimum=3):
    """Energy inside a group over total energy: how much of an item stays its own."""
    centre = means.mean(0, keepdim=True)
    total = float((means - centre).pow(2).sum(1).mean())
    ratios, sizes = [], []
    for members in groups.values():
        rows = [index[name] for name in members if name in index]
        if len(rows) < minimum:
            continue
        block = means[rows]
        ratios.append(float((block - block.mean(0, keepdim=True)).pow(2).sum(1).mean()) / total)
        sizes.append(len(rows))
    if not ratios:
        raise ValueError("No group is large enough to measure residual energy")
    return (float(torch.tensor(ratios).mean()), float(torch.tensor(sizes).float().mean()),
            len(ratios))


def principal_angles(first, second, rank=SUBSPACE):
    """Cosines of the principal angles between the leading subspaces of two blocks."""
    def basis(x):
        _, _, vt = torch.linalg.svd(x - x.mean(0, keepdim=True), full_matrices=False)
        q, _ = torch.linalg.qr(vt[:min(rank, vt.size(0))].T)
        return q
    return torch.linalg.svdvals(basis(first).T @ basis(second))


def displacements(means, index, pairs):
    """Per-query visual displacement at one depth, unit normalised."""
    delta = (means[[index[b] for _, b in pairs]] - means[[index[a] for a, _ in pairs]])
    return torch.nn.functional.normalize(delta, dim=-1)


def run(args):
    directory = patch_directory(args.runs, args.dataset, args.split)
    if not (directory / "config.json").exists():
        raise FileNotFoundError(f"No patch cache under {directory}; run val_patches first")
    names, lengths = read_cache(directory)
    bench = load_split(args.data_root, args.dataset, args.split)
    index = {name: i for i, name in enumerate(names)}
    # The patch cache holds the gallery, which for FashionIQ is a subset of the images the
    # split knows about; only the gallery has to be covered.
    gallery_names = {name for values in bench.galleries.values() for name in values}
    missing = [name for name in gallery_names if name not in index]
    if missing:
        raise KeyError(f"{len(missing)} gallery images are outside the patch cache, "
                       f"first: {missing[0]}")

    layers = [str(layer) for layer in args.layers]
    report = {"dataset": args.dataset, "split": args.split, "images": len(names),
              "tokens": int(lengths.sum()), "tokens_per_image": float(lengths.float().mean()),
              "layers": layers, "measurements": {layer: {} for layer in layers}}

    means = {}
    loaded = _load_dino(args, index, len(names))
    dino_rows, dino = loaded if loaded is not None else (None, None)
    for layer in layers:
        centre, within, tiles = moments(directory, layer, lengths)
        means[layer] = centre
        between = float((centre - centre.mean(0, keepdim=True)).pow(2).sum(1).mean())
        if between <= 0:
            raise ValueError("All images share one token mean")
        token_ratio, token_rank = participation(tiles)
        image_ratio, image_rank = participation(centre)
        del tiles
        report["measurements"][layer].update(
            spatial_over_between=float(within.mean()) / between, within_energy=float(within.mean()),
            token_participation=token_ratio, token_rank90=token_rank,
            image_participation=image_ratio, image_rank90=image_rank)
        print(f"{args.dataset} depth {layer}: spatial/between={float(within.mean()) / between:.4f} "
              f"token PR={token_ratio:.1f} rank90={token_rank} "
              f"image PR={image_ratio:.1f} rank90={image_rank}", flush=True)

    if dino is not None:
        for layer in layers:
            value = linear_cka(means[layer][dino_rows], dino)
            report["measurements"][layer]["cka_dino"] = value
            print(f"{args.dataset} CKA(depth {layer}, DINOv3)={value:.4f}", flush=True)

    reference = reference_groups(bench)
    peer = peer_groups(dino, [names[i] for i in dino_rows.tolist()]) if dino is not None else None
    for layer in layers:
        if reference:
            ratio, members, count = within_over_total(means[layer], index, reference)
            report["measurements"][layer].update(reference_over_total=ratio,
                                                 reference_members=members, reference_count=count)
            print(f"{args.dataset} depth {layer}: within-reference/total={ratio:.4f} "
                  f"({count} groups, {members:.1f} images each)", flush=True)
        if peer is not None:
            ratio, members, count = within_over_total(means[layer], index, peer)
            report["measurements"][layer].update(peer_over_total=ratio,
                                                 peer_members=members, peer_count=count)
            print(f"{args.dataset} depth {layer}: within-peer/total={ratio:.4f} "
                  f"({count} groups, {members:.1f} images each)", flush=True)

    rows_a, rows_b = group_halves(names, blocks(bench, names))
    pairs = list(zip(layers, layers[1:])) + [(layers[0], layers[-1])]
    report["pairs"] = {}
    for first, second in pairs:
        real, null = held_out_canonical(means[first], means[second], rows_a, rows_b)
        angles = principal_angles(means[first], means[second])
        forward, energy = transfer_r2(means[first], means[second], rows_a, rows_b)
        backward, _ = transfer_r2(means[second], means[first], rows_a, rows_b)
        overlap = linear_cka(means[first][dino_rows], means[second][dino_rows]) if dino is not None else None
        entry = dict(cka=overlap,
                     canonical=[round(float(v), 4) for v in real],
                     canonical_null=[round(float(v), 4) for v in null],
                     transfer_r2_forward=forward, transfer_r2_target_energy=energy,
                     transfer_r2_backward=backward,
                     subspace_top=float(angles[:TOP].mean()))
        report["pairs"][f"{first}-{second}"] = entry
        print(f"{args.dataset} {first}->{second}: CKA={overlap if overlap is None else round(overlap, 4)} "
              f"canonical={entry['canonical']} null={entry['canonical_null']} "
              f"R2={entry['transfer_r2_forward']:.3f} reverse={entry['transfer_r2_backward']:.3f} "
              f"top{TOP} subspace={entry['subspace_top']:.3f}", flush=True)

    edits = [(q.reference, q.target) for q in bench.queries
             if q.target in index and q.reference in index]
    if edits:
        delta = {layer: displacements(means[layer], index, edits) for layer in layers}
        report["edit"] = {}
        for first, second in pairs:
            cosine = (delta[first] * delta[second]).sum(1)
            angles = principal_angles(delta[first], delta[second])
            report["edit"][f"{first}-{second}"] = dict(
                mean_cosine=float(cosine.mean()), median_cosine=float(cosine.median()),
                subspace_top=float(angles[:TOP].mean()), queries=len(edits))
            print(f"{args.dataset} edit {first}->{second}: cosine mean={float(cosine.mean()):.3f} "
                  f"median={float(cosine.median()):.3f} "
                  f"top{TOP} subspace={float(angles[:TOP].mean()):.3f}", flush=True)

    destination = args.runs / "_checks" / "platonic_depth_kernel" / args.dataset
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "summary.json", report)
    print("written", destination / "summary.json", flush=True)


def _load_dino(args, index, count):
    """DINOv3 CLS of the same gallery, the independent encoder in the convergence test."""
    path = args.runs / "../assets/dino/regions" / args.dataset / args.split / "features.pt"
    if not path.exists():
        if args.allow_missing_dino:
            return None
        raise FileNotFoundError(f"No DINO cache at {path}; pass --allow-missing-dino to skip")
    data = load_tensor(path)
    by_name = {name: i for i, name in enumerate(data["ids"])}
    rows = [position for name, position in index.items() if name in by_name]
    if len(rows) < count:
        print(f"{args.dataset} DINO cache covers {len(rows)} of {count} gallery images; "
              f"kernel tests use the intersection", flush=True)
    order = torch.tensor([by_name[name] for name in index if name in by_name], dtype=torch.long)
    if order.numel() != len(rows):
        raise ValueError("DINO row order does not match the intersection")
    return torch.tensor(rows, dtype=torch.long), data["cls"][order].float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--layers", default=list(LAYERS))
    parser.add_argument("--allow-missing-dino", action="store_true")
    args = parser.parse_args()
    with distributed() as (rank, world, device):
        if rank == 0 and world == 1:
            run(args)


if __name__ == "__main__":
    main()
