"""Transfer a training example's missed edit between reference-image tangent spaces.

Unit-sphere log, exp and parallel transport follow Table 3 of
https://proceedings.neurips.cc/paper_files/paper/2020/file/cbf8710b43df3f2c1553e649403426df-Supplemental.pdf
"""

import torch
from torch.nn import functional as F


def sphere_log(base, point):
    cosine = (base * point).sum(-1, keepdim=True).clamp(-1, 1)
    tangent = point - cosine * base
    sine = tangent.norm(dim=-1, keepdim=True)
    if ((sine < 1e-6) & (cosine < 0)).any():
        raise ValueError("A pair of antipodal embeddings has no unique shortest edit")
    angle = torch.atan2(sine, cosine)
    scale = torch.where(sine > 1e-6, angle / sine.clamp_min(1e-6), 1.)
    return scale * tangent


def sphere_exp(base, tangent):
    length = tangent.norm(dim=-1, keepdim=True)
    return length.cos() * base + torch.sinc(length / torch.pi) * tangent


@torch.inference_mode()
def sphere_predictions(q0, r, text, target_fit, nfit, *, neighbors=32, temperature=.1):
    """Use the same train exemplars and weights in the spherical and chord arms."""
    if not 0 < nfit < len(q0) or len(target_fit) != nfit or neighbors < 1 or temperature <= 0:
        raise ValueError("Invalid fit count, neighborhood or temperature")
    query, reference, targets = [F.normalize(x, dim=-1) for x in (q0, r, target_fit)]
    native = sphere_log(reference, query)
    missed = sphere_log(reference[:nfit], targets) - native[:nfit]
    chord = targets - query[:nfit]
    # A memory item is retrieved by reference appearance and the edit-token mean.
    # Center the latter using training examples only to reduce shared prompt bias.
    edits = F.normalize(text - text[:nfit].mean(0), dim=-1)
    k = min(neighbors, nfit)
    output = {name: torch.empty_like(query[nfit:]) for name in ("sphere_transfer", "chord_transfer")}
    norm_error = 0.
    for start in range(nfit, len(query), 64):
        sl = slice(start, min(start + 64, len(query)))
        dest = slice(sl.start - nfit, sl.stop - nfit)
        similarity = (reference[sl] @ reference[:nfit].T + edits[sl] @ edits[:nfit].T) * .5
        indices = torch.argsort(similarity, dim=1, descending=True, stable=True)[:, :k]
        weight = (similarity.gather(1, indices) / temperature).softmax(1).unsqueeze(-1)
        src, end = reference[indices], reference[sl, None]
        denom = 1 + (src * end).sum(-1, keepdim=True)
        if (denom < 1e-6).any():
            raise ValueError("Cannot transport an exemplar along a non-unique shortest geodesic")
        offset = missed[indices]
        transported = offset - ((end * offset).sum(-1, keepdim=True) / denom) * (src + end)
        norm_error = max(norm_error, float((transported.norm(dim=-1) - offset.norm(dim=-1)).abs().max()))
        active = text[sl].ne(0).any(dim=1, keepdim=True)
        output["sphere_transfer"][dest] = sphere_exp(reference[sl], native[sl] + active * (weight * transported).sum(1))
        output["chord_transfer"][dest] = query[sl] + active * (weight * chord[indices]).sum(1)
    return output, dict(neighbors=k, temperature=temperature, train_examples=nfit,
                        max_transport_norm_error=norm_error, empty_edits=int(text[nfit:].eq(0).all(1).sum()))
