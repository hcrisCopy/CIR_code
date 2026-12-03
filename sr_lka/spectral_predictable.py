"""Select target-space directions with predictable edit signal relative to prediction error.

The generalized Rayleigh quotient follows Fisher's discriminant criterion
(doi:10.1111/j.1469-1809.1936.tb02137.x). Here the numerator and denominator
are cross-fitted prediction and error scatters on labeled training queries.
"""

import math
import random

import torch

from sr_lka.probe_readout import RidgeDesign


def _conditional(context, text, response, fit, other, rank, ridge):
    """Fit the common query/reference baseline and residualize text in the same fold."""
    base_design = RidgeDesign(context[fit], ridge)
    fit_base, other_base = base_design.predict(response[fit], context[other], rank)
    fit_text, other_text = base_design.predict(text[fit], context[other])
    text_design = RidgeDesign(text[fit] - fit_text, ridge)
    return other_base, text_design, response[fit] - fit_base, text[other] - other_text


def _spectral_bases(signal, error, rank, shrinkage):
    # Each fold was centered separately. All scatters use the same denominator.
    signal, error = signal.double(), error.double()
    signal_cov = signal.T @ signal
    noise_cov = error.T @ error
    noise_scale = noise_cov.diagonal().mean()
    if not torch.isfinite(noise_scale) or noise_scale <= 0:
        raise ValueError("The unexplained scatter must have positive finite trace")
    noise_cov.mul_(1 - shrinkage)
    noise_cov.diagonal().add_(shrinkage * noise_scale)
    lower = torch.linalg.cholesky(noise_cov)
    left = torch.linalg.solve_triangular(lower, signal_cov, upper=False)
    white = torch.linalg.solve_triangular(lower, left.T, upper=False).T
    _, axes = torch.linalg.eigh((white + white.T) * 0.5)
    generalized = torch.linalg.solve_triangular(lower.T, axes[:, -rank:], upper=True)
    # Generalized eigenvectors are orthogonal in the noise metric. Predictions
    # and galleries use Euclidean cosine, so project onto an orthonormal span.
    predictable = torch.linalg.qr(generalized, mode="reduced").Q
    base_residual = signal + error
    _, pca = torch.linalg.eigh(base_residual.T @ base_residual)
    return {"predictable_gev": predictable, "target_residual_pca": pca[:, -rank:]}


@torch.inference_mode()
def predict(q0, r, text, target_fit, nfit, rank, ridge, *, reference_ids, shrinkage=0.1):
    """Return two same-budget held-out query predictions, without using held-out labels.

    q0, r, text and reference_ids include the fit rows followed by held-out
    rows. q0 and r are native unit embeddings, text is the cached edit-token
    mean. target_fit contains native unit embeddings only for the fit rows.
    """
    if (q0.ndim != 2 or r.shape != q0.shape or text.ndim != 2 or text.size(0) != len(q0)
            or target_fit.shape != (nfit, q0.size(1)) or not 4 <= nfit < len(q0)
            or not 1 <= rank <= min(nfit - 2, q0.size(1))):
        raise ValueError("Invalid input shapes, fitting count or spectral rank")
    if not math.isfinite(ridge) or ridge <= 0 or not 0 < shrinkage <= 1:
        raise ValueError("Require positive finite ridge and shrinkage in (0, 1]")
    if len(reference_ids) != len(q0) or set(reference_ids[:nfit]).intersection(reference_ids[nfit:]):
        raise ValueError("Provide reference IDs for every row; fitting and held-out groups must be disjoint")
    groups = sorted(set(reference_ids[:nfit]))
    if len(groups) < 4:
        raise ValueError("Two-fold cross-fitting needs at least four distinct fitting references")
    random.Random(42).shuffle(groups)
    left_groups = set(groups[::2])
    left = torch.tensor([ref in left_groups for ref in reference_ids[:nfit]], device=q0.device)
    context = torch.cat((q0, r), dim=1)
    response = target_fit - q0[:nfit]
    signal, error = torch.empty_like(response), torch.empty_like(response)
    for train_mask in (left, ~left):
        fit = train_mask.nonzero().flatten()
        other = (~train_mask).nonzero().flatten()
        base, design, fit_residual, held_text = _conditional(
            context, text, response, fit, other, min(rank, len(fit) - 1), ridge)
        _, increment = design.predict(fit_residual, held_text)
        remainder = response[other] - base - increment
        # Discard fold intercepts: the axes should describe variation across
        # edits, not shifts between separately estimated regression intercepts.
        signal[other] = increment - increment.mean(0)
        error[other] = remainder - remainder.mean(0)

    bases = _spectral_bases(signal, error, rank, shrinkage)
    base, design, fit_residual, held_text = _conditional(
        context, text, response, slice(0, nfit), slice(nfit, None), rank, ridge)
    predictions = {}
    for name, basis in bases.items():
        basis = basis.to(dtype=fit_residual.dtype)
        _, coordinates = design.predict(fit_residual @ basis, held_text)
        predictions[name] = q0[nfit:] + base + coordinates @ basis.T
    return predictions
