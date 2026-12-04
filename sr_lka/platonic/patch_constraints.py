"""Predict target patch statistics and update a retrieval distribution by moment matching."""

import torch
from torch.nn import functional as F
from tqdm import tqdm


def ridge(x, y, penalty):
    """Centered multivariate ridge, in units of average eigenvalue (see patch_alignment.ridge)."""
    mx, my = x.mean(0), y.mean(0)
    x = x - mx
    gram = x.T @ x
    gram.diagonal().add_(penalty * gram.diagonal().mean())
    return mx, my, torch.linalg.solve(gram, x.T @ (y - my))


def linear(x, model):
    mx, my, w = model
    return (x - mx) @ w + my


def dictionary(patches, image_ids, device):
    # Spherical k-means on training patches; soft assignments follow the NetVLAD formulation.
    # https://www.di.ens.fr/willow/research/netvlad/
    rng = torch.Generator().manual_seed(42)
    ids = image_ids.cpu()[torch.randperm(len(image_ids), generator=rng)[:1024]]
    sample = patches[ids].flatten(0, 1)
    x = sample[torch.randperm(len(sample), generator=rng)[:32768]].to(device).float()
    centers = F.normalize(x[:48], dim=1)
    for _ in range(12):
        group = (x @ centers.T).argmax(1)
        sums = torch.zeros_like(centers).index_add_(0, group, x)
        if sums.norm(dim=1).min() == 0:
            raise ValueError("Empty visual word in the training dictionary")
        centers = F.normalize(sums, dim=1)
    return centers


def histograms(patches, centers):
    rows = []
    for block in tqdm(patches.split(256), desc="Measure visual words across 196 DINO patches"):
        logits = block.to(centers).matmul(centers.T) / .07
        rows.append(logits.softmax(-1).mean(1))
    return torch.cat(rows)


def coordinates(images, hist, model, mode):
    shared = linear(images, model["bridge"])
    if mode == "dense":
        values = hist
    elif mode == "shared":
        values = shared
    elif mode == "private":
        values = hist - shared
    else:
        raise ValueError(mode)
    center, scale = model["scale"]
    return (values - center) / scale


def design(task, images, refs, z):
    # An observed reference and the displacement requested in Qwen space jointly predict a target.
    source = images[refs]
    return torch.cat((task, task - source, z[refs] / z.shape[1] ** .5), dim=1)


def fit(task, images, refs, targets, hist, rows, mode):
    seen = torch.cat((refs[rows], targets[rows])).unique()
    model = {"bridge": ridge(images[seen], hist[seen], .1),
             "scale": (hist.new_zeros(hist.size(1)), hist.new_ones(hist.size(1)))}
    raw = coordinates(images, hist, model, mode)
    var = raw[seen].var(0)
    model["scale"] = raw[seen].mean(0), (var + .1 * var.mean()).sqrt()
    z = coordinates(images, hist, model, mode)
    x = design(task[rows], images, refs[rows], z)
    model["predictor"] = ridge(x, z[targets[rows]], 1.)
    return model


def direction(scores, legal, z, prediction):
    """One damped Newton step in the dual of a quadratic-penalized KL projection.

    The gradient at the original distribution is E[z] - predicted_z. Its Hessian
    is Cov[z] + I. A constant shift of all candidate scores has no effect.
    """
    prob = (scores / .05).masked_fill(~legal, -torch.inf).softmax(1)
    mean = prob @ z
    covariance = (prob[:, None, :] * z.T[None]) @ z - mean[:, :, None] * mean[:, None, :]
    covariance.diagonal(dim1=1, dim2=2).add_(1.)
    step = torch.linalg.solve(covariance, (prediction - mean).unsqueeze(2)).squeeze(2)
    return .05 * (step @ z.T), mean
