"""Read residual edit information using a different ridge operator around each reference.

Uses the weighted dual ridge solve of scikit-learn's KernelRidge with a linear
kernel. CIR supplies the neighborhood from independent reference-image embeddings
and the regression features from conditional edit-text hidden states.
https://scikit-learn.org/stable/modules/generated/sklearn.kernel_ridge.KernelRidge.html
"""

import math

import torch
from torch.nn import functional as F
from tqdm import tqdm


@torch.inference_mode()
def local_readout(fit_reference, query_reference, fit_x, query_x, fit_y, baseline,
                  *, neighbors=32, ridge=1.0, temperature=0.1):
    """Predict target residuals from fit rows; evaluation labels never enter this function.

    fit_x/query_x are edit features residualized using fit-only coefficients.
    fit_y is the training target embedding minus its shared baseline prediction.
    Return two unnormalized retrieval queries, each equal to baseline plus a
    no-intercept weighted local ridge prediction. The null permutes which fit
    examples occupy the same neighbor slots, preserving all weights and budgets.
    """
    matrices = (fit_reference, query_reference, fit_x, query_x, fit_y, baseline)
    if any(x.ndim != 2 or not x.numel() or not x.is_floating_point() for x in matrices):
        raise ValueError('Expected six nonempty floating-point matrices.')
    if (len(fit_reference) != len(fit_x) or len(fit_x) != len(fit_y)
            or len(query_reference) != len(query_x) or len(query_x) != len(baseline)
            or any(a.shape[1] != b.shape[1] for a, b in
                   ((fit_reference, query_reference), (fit_x, query_x), (fit_y, baseline)))):
        raise ValueError('Fit and evaluation feature dimensions or row counts differ.')
    if (any(x.device != fit_x.device or not torch.isfinite(x).all() for x in matrices)
            or not isinstance(neighbors, int) or neighbors < 1 or not math.isfinite(ridge) or ridge <= 0
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError('Provide finite colocated tensors, a positive neighborhood size, ridge and temperature.')
    if any((x.norm(dim=1) == 0).any() for x in (fit_reference, query_reference)):
        raise ValueError('Cannot retrieve nearest neighbors of a zero reference vector.')

    dtype = torch.float64 if any(x.dtype == torch.float64 for x in matrices) else torch.float32
    fit_ref, eval_ref, fit_edit, eval_edit = [F.normalize(x.to(dtype), dim=-1)
                                              for x in (fit_reference, query_reference, fit_x, query_x)]
    residual = fit_y.to(dtype)
    k = min(neighbors, len(fit_reference))
    generator = torch.Generator(device='cpu').manual_seed(42)
    perm = torch.randperm(len(fit_reference), generator=generator).to(fit_x.device)
    predictions = {key: baseline.to(dtype).clone() for key in ('local_reference', 'local_random')}
    sums = dict(nearest_cosine=0., random_cosine=0., effective_neighbors=0.)
    for start in tqdm(range(0, len(baseline), 32), desc='Read local edit neighborhoods'):
        sl = slice(start, min(start + 32, len(baseline)))
        similarity = eval_ref[sl] @ fit_ref.T
        # Stable ties use the original fit-row order. A mean weight of one keeps
        # the ridge penalty comparable when the reference similarities are flat.
        ids = torch.argsort(similarity, dim=1, descending=True, stable=True)[:, :k]
        cosines = similarity.gather(1, ids)
        prob = (cosines / temperature).softmax(1)
        root_w = (k * prob).sqrt().unsqueeze(-1)
        random_ids = perm[ids]
        sums['nearest_cosine'] += cosines.mean(1).sum().item()
        sums['random_cosine'] += similarity.gather(1, random_ids).mean(1).sum().item()
        sums['effective_neighbors'] += prob.square().sum(1).reciprocal().sum().item()
        for name, indices in [('local_reference', ids), ('local_random', random_ids)]:
            weighted = fit_edit[indices] * root_w
            gram = weighted @ weighted.transpose(1, 2)
            gram.diagonal(dim1=1, dim2=2).add_(ridge)
            # One k-dimensional right-hand side suffices for every output coordinate.
            dual = torch.cholesky_solve(weighted @ eval_edit[sl].unsqueeze(-1),
                                        torch.linalg.cholesky(gram))
            correction = ((dual * root_w).transpose(1, 2) @ residual[indices]).squeeze(1)
            predictions[name][sl] += correction

    metadata = dict(neighbors_requested=neighbors, neighbors_used=k, ridge=ridge,
                    temperature=temperature, seed=42, fit_rows=len(fit_reference),
                    query_rows=len(query_reference), permutation_fixed_slots=int(
                        (perm == torch.arange(len(perm), device=perm.device)).sum()),
                    control='Jointly permute fit edit and target residuals across reference slots. '
                            'Every query retains its original slot weights and neighborhood size.')
    metadata.update({key: value / len(query_reference) for key, value in sums.items()})
    return {key: value.to(baseline.dtype) for key, value in predictions.items()}, metadata
