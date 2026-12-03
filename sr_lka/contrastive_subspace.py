"""Compare edit PCA and distance-matched cPCA using only fitting references.

The covariance difference follows Abid et al. (arXiv:1709.06716). Here its
background is chosen to match the reference-to-target cosine for each edit.
"""

from collections import defaultdict

import torch
from torch.nn import functional as F
from tqdm import tqdm

from gallery_cache import shards
from sr_lka.mining import known_targets_by_reference
from sr_lka.probe_readout import RidgeDesign


def matched_background(bench, rows, images, names, neighbors):
    lookup = {name: i for i, name in enumerate(names)}
    fit_refs = {q.reference for q in rows}
    known = known_targets_by_reference((q for q in bench.queries if q.reference in fit_refs), rows, names)
    categories = defaultdict(list)
    for i, q in enumerate(rows):
        categories[q.category].append(i)
    refs = images[[lookup[q.reference] for q in rows]]
    targets = images[[lookup[q.target] for q in rows]]
    target_cos = (refs * targets).sum(-1)
    selected_ids = torch.empty((len(rows), neighbors), device=images.device, dtype=torch.long)
    mismatch_before = torch.empty_like(target_cos)
    mismatch_after = torch.empty_like(target_cos)
    pool_sizes = {}
    for category, indices in categories.items():
        # Only images occurring as endpoints of fitting annotations enter a background pool.
        endpoints = {name for i in indices for name in (rows[i].reference, rows[i].target)}
        pool = [name for name in bench.galleries[category] if name in endpoints]
        if len(pool) != len(endpoints):
            raise ValueError(f"A fitting image is absent from the {category} training gallery")
        pool_sizes[category] = len(pool)
        col = {name: j for j, name in enumerate(pool)}
        ids = torch.tensor([lookup[name] for name in pool], device=images.device)
        vectors = images[ids]
        for a, b in tqdm(list(shards(len(indices), 64)), desc=f"Match fitting distractors ({category})"):
            idx = indices[a:b]
            differences = (refs[idx] @ vectors.T - target_cos[idx, None]).abs()
            blocked = [(j, col[name]) for j, i in enumerate(idx)
                       for name in known[rows[i].reference] | {rows[i].reference} if name in col]
            block_rows, block_cols = zip(*blocked)
            differences[list(block_rows), list(block_cols)] = torch.inf
            valid = differences.isfinite()
            counts = valid.sum(1)
            if (counts < neighbors).any():
                raise ValueError(f"Fewer than {neighbors} eligible fitting candidates in category {category}")
            # Reference-weighted expected absolute mismatch for a uniform draw, without sampling noise.
            mismatch_before[idx] = differences.masked_fill(~valid, 0).sum(1) / counts
            # Keep the training gallery order as a deterministic tie-breaker.
            best = torch.argsort(differences, dim=1, stable=True)[:, :neighbors]
            selected_ids[idx] = ids[best]
            mismatch_after[idx] = differences.gather(1, best).mean(1)
    background = (images[selected_ids] - refs[:, None]).reshape(-1, images.shape[1])
    stats = dict(fit_pool_per_category=pool_sizes, candidates_per_reference=neighbors,
                 background_pairs=background.shape[0], unique_background_images=selected_ids.unique().numel(),
                 uniform_mean_abs_cosine_mismatch=mismatch_before.mean().item(),
                 matched_mean_abs_cosine_mismatch=mismatch_after.mean().item(),
                 mean_positive_cosine=target_cos.mean().item())
    return targets - refs, background, stats


def centered_covariance(values):
    centered = values - values.mean(0)
    return centered.T @ centered / (len(centered) - 1)


@torch.inference_mode()
def contrastive_predictions(bench, fit_rows, images, image_names, fit_features, held_features,
                            fit_residual, held_baseline, *, rank=32, ridge=1.0, neighbors=4):
    """Return two held-out query vectors per edit and fitting-only diagnostics.

    Feature rows and response rows follow fit_rows. fit_residual is the labeled
    target minus the shared baseline prediction; held targets are never inputs.
    """
    if bench.split != "train" or len(fit_rows) < 2 or min(rank, neighbors, ridge) <= 0:
        raise ValueError("Expected training annotations, two fitting samples and positive hyperparameters")
    if (len(image_names) != len(images) or len(set(image_names)) != len(images)
            or len(fit_features) != len(fit_rows) or len(held_features) != len(held_baseline)
            or fit_residual.shape != (len(fit_rows), images.shape[1])
            or held_baseline.shape[1] != images.shape[1]):
        raise ValueError("Fitting features, gallery images or baseline predictions are misaligned")
    vectors = F.normalize(images.to(device=fit_features.device, dtype=fit_features.dtype), dim=1)
    edit, background, metadata = matched_background(bench, fit_rows, vectors, image_names, neighbors)
    foreground_cov = centered_covariance(edit)
    background_cov = centered_covariance(background)
    traces = torch.stack((foreground_cov.trace(), background_cov.trace()))
    if not (torch.isfinite(traces) & traces.gt(0)).all():
        raise ValueError("Degenerate fitting covariance in at least one panel")
    alpha = traces[0] / traces[1]
    contrast = foreground_cov - alpha * background_cov
    edit_values, edit_axes = torch.linalg.eigh(foreground_cov)
    contrast_values, contrast_axes = torch.linalg.eigh(contrast)
    # Ignore eigenvalues at the symmetric eigensolver's rounding scale. Both
    # regressions use the same effective dimension even if enrichment is weak.
    tol = torch.finfo(vectors.dtype).eps * vectors.shape[1] * edit_values[-1]
    positive = int((contrast_values > tol).sum().item())
    k = min(rank, positive, int((edit_values > tol).sum().item()))
    metadata.update(alpha=alpha.item(), edit_trace=traces[0].item(), background_trace=traces[1].item(),
                    positive_contrast_axes=positive, requested_rank=rank, effective_rank=k,
                    eigenvalue_tolerance=tol.item(), ridge=ridge, fit_queries=len(fit_rows),
                    edit_eigenvalues=edit_values.flip([0])[:k].tolist(),
                    contrast_eigenvalues=contrast_values.flip([0])[:k].tolist())
    predictions = {}
    if k == 0:
        return dict(edit_pca=held_baseline, contrastive_pca=held_baseline), metadata
    design = RidgeDesign(fit_features, ridge)
    for label, axes in (("edit_pca", edit_axes[:, -k:]), ("contrastive_pca", contrast_axes[:, -k:])):
        _, coordinates = design.predict(fit_residual @ axes, held_features)
        predictions[label] = held_baseline + coordinates @ axes.T
    return predictions, metadata
