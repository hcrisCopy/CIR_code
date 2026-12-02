"""Context-conditioned retrieval in reference-specific visual subspaces."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


VARIANTS = {
    "sr_lka": "full",
    "sr_lka_plain": "plain",
    "sr_lka_context": "context",
    "sr_lka_subspace": "full",
    "sr_lka_random": "random_basis",
}


def variant_for(mode: str) -> str:
    return VARIANTS[mode]


@torch.no_grad()
def fit_calibration(image_means: Tensor, image_embeddings: Tensor, ridge: float = 0.01) -> Tensor:
    """Fit the bias-free ridge map from pooled visual states to native image embeddings.

    Use each independent training image once. The penalty is relative to the mean
    diagonal of A.T @ A. The dual solve gives exactly the same ridge estimator
    when a debug split has fewer images than hidden dimensions.
    """
    if image_means.ndim != 2 or image_means.shape != image_embeddings.shape or not image_means.numel():
        raise ValueError("Calibration requires equally shaped, nonempty [images, hidden] matrices.")
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("The relative ridge penalty must be finite and positive.")
    a = image_means.detach().to(device="cpu", dtype=torch.float64)
    y = image_embeddings.detach().to(device="cpu", dtype=torch.float64)
    count, hidden = a.shape
    dual = count < hidden
    gram = a @ a.T if dual else a.T @ a
    penalty = ridge * gram.diagonal().sum() / hidden
    if not torch.isfinite(penalty) or penalty <= 0 or not torch.isfinite(y).all():
        raise ValueError("Calibration needs finite training states with nonzero visual energy.")
    gram.diagonal().add_(penalty)
    factor = torch.linalg.cholesky(gram)
    solution = torch.cholesky_solve(y if dual else a.T @ y, factor)
    return (a.T @ solution if dual else solution).float().contiguous()


def _orient_tied_block(block: Tensor, count: int) -> Tensor:
    """Choose axes by projecting coordinate unit vectors into a repeated eigenspace.

    Row norms and the resulting vectors depend only on the projector of the block.
    Work in its small coefficient space, including when a tie straddles the cutoff.
    """
    residual = block.clone()
    axes = []
    for _ in range(count):
        energy = residual.square().sum(1)
        # Resolve numerical ties by the first coordinate in retrieval space.
        pivot = (energy >= energy.max() * (1 - 1e-10)).to(torch.int64).argmax()
        axis = F.normalize(residual[pivot], dim=0)
        axes.append(block @ axis)
        residual = residual - (residual @ axis).unsqueeze(1) * axis
    return torch.stack(axes, dim=1)


@torch.no_grad()
def reference_basis(visual: Tensor, calibration: Tensor, rank: int = 32) -> Tensor:
    """Return [hidden,k] right singular vectors of this reference, padded by zero columns.

    Pass only valid visual rows. The usual Qwen input has fewer patches than
    hidden dimensions: its token Gram matrix is smaller than a hidden-space
    covariance. FP64 for the eigensolve avoids amplifying roundoff in weak modes.
    """
    if (visual.ndim != 2 or not len(visual) or calibration.shape != (visual.size(1), visual.size(1))
            or not 1 <= rank <= visual.size(1) or visual.device != calibration.device):
        raise ValueError("Expected valid visual [tokens,hidden], local square calibration and 1 <= k <= hidden.")
    mapped = (visual.float() @ calibration.float()).double()
    n, hidden = mapped.shape
    token_gram = n <= hidden
    gram = mapped @ mapped.T if token_gram else mapped.T @ mapped
    energies, vectors = torch.linalg.eigh(gram)
    energies = energies.flip([0]).clamp_min_(0)
    spectrum = energies.sqrt().tolist()
    # Treat noise below the resolution of the calibrated FP32 features as null.
    tolerance = spectrum[0] * max(n, hidden) * torch.finfo(torch.float32).eps
    nonzero = sum(value > tolerance for value in spectrum)
    keep = min(nonzero, rank)
    basis = mapped.new_zeros((hidden, rank), dtype=torch.float32)
    if not keep:
        return basis
    # Keep the entire eigenspace if its repeated eigenvalue crosses the k cutoff.
    extent = keep
    while extent < nonzero and math.isclose(spectrum[extent], spectrum[keep - 1], rel_tol=1e-5):
        extent += 1
    right = vectors[:, -extent:].flip([1])
    if token_gram:
        right = (mapped.T @ right) / energies[:extent].sqrt()
    # The Gram recovery can lose orthogonality near the numerical rank boundary.
    right = torch.linalg.qr(right, mode="reduced").Q
    basis[:, :keep] = right[:, :keep]
    start = 0
    while start < keep:
        end = start + 1
        while end < extent and math.isclose(spectrum[end], spectrum[start], rel_tol=1e-5):
            end += 1
        if end > start + 1:
            count = min(end, keep) - start
            basis[:, start:start + count] = _orient_tied_block(right[:, start:end], count)
        start = end
    return basis


class EditContext(nn.Module):
    """Read the reference with the edit words and pool interacting word states using q0.

    Masked cross-attention follows the public ConText-CIR src/Models.py readout:
    https://github.com/mvrl/ConText-CIR . Here the text attends to frozen visual
    states, and its result controls updates in the reference retrieval geometry.
    """

    def __init__(self, hidden_size: int, dim: int):
        super().__init__()
        heads = next(n for n in (4, 2, 1) if dim % n == 0)
        self.text = nn.Linear(hidden_size, dim, bias=False)
        self.visual = nn.Linear(hidden_size, dim, bias=False)
        self.cross = nn.MultiheadAttention(dim, heads, bias=False, batch_first=True)
        self.fuse = nn.Sequential(nn.Linear(4 * dim, dim, bias=False), nn.GELU(),
                                  nn.Linear(dim, dim, bias=False))
        self.self_attention = nn.MultiheadAttention(dim, heads, bias=False, batch_first=True)
        self.pool_query = nn.Linear(hidden_size, dim, bias=False)

    def forward(self, visual, visual_mask, text, text_mask, q0):
        dim = self.text.out_features
        p = F.layer_norm(self.text(text.float()), (dim,))
        x = F.layer_norm(self.visual(visual.float()), (dim,))
        # One zero position for the official empty edit. The caller keeps native q0 for that row.
        p = torch.cat((p, p.new_zeros((p.size(0), 1, dim))), dim=1)
        valid = torch.cat((text_mask, ~text_mask.any(1, keepdim=True)), dim=1)
        z = self.cross(p, x, x, key_padding_mask=~visual_mask, need_weights=False)[0]
        fused = self.fuse(torch.cat([p, z, p - z, p * z], dim=-1))
        normed = F.layer_norm(fused, (dim,))
        mixed = self.self_attention(normed, normed, normed, key_padding_mask=~valid, need_weights=False)[0]
        features = F.layer_norm(fused + mixed, (dim,))
        global_key = self.pool_query(q0 * math.sqrt(q0.size(-1)))
        weights = ((features * global_key[:, None, :]).sum(-1) / math.sqrt(dim)).masked_fill(~valid, -torch.inf)
        return (weights.softmax(-1).unsqueeze(-1) * features).sum(1)


def _residual_head(inputs: int, width: int, outputs: int) -> nn.Sequential:
    head = nn.Sequential(nn.Linear(inputs, width, bias=False), nn.GELU(),
                         nn.Linear(width, outputs, bias=False))
    nn.init.zeros_(head[-1].weight)
    return head


class SRLKA(nn.Module):
    """One external adapter; the reference basis is frozen and the gallery is native."""

    def __init__(self, hidden_size: int = 2048, dim: int = 256, rank: int = 32, variant: str = "full"):
        super().__init__()
        if variant not in VARIANTS.values() or not 1 <= dim <= hidden_size or not 1 <= rank <= hidden_size:
            raise ValueError("Invalid adapter variant, bottleneck dimension or reference rank.")
        self.variant, self.rank = variant, rank
        self.scale = math.sqrt(hidden_size)
        # All projections are bias-free. The full model contains 8 Dd + 16 d² parameters.
        budget = 8 * hidden_size * dim + 16 * dim**2
        if variant == "plain":
            width = max(1, round(budget / (2 * hidden_size)))
            self.update = _residual_head(hidden_size, width, hidden_size)
            return
        self.context = EditContext(hidden_size, dim)
        if variant == "context":
            remaining = budget - sum(p.numel() for p in self.context.parameters())
            width = max(1, round(remaining / (2 * hidden_size + dim)))
            self.update = _residual_head(hidden_size + dim, width, hidden_size)
            return
        self.parallel_head = _residual_head(hidden_size + dim, dim, hidden_size)
        self.complement_head = _residual_head(hidden_size + dim, dim, hidden_size)
        self.gate_direction = nn.Linear(hidden_size, dim, bias=False)
        self.gate_context = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.gate_context.weight)
        if variant == "random_basis":
            # A common random orthogonal coordinate shuffle preserves each image's rank
            # and all cross-image basis geometry while breaking alignment with the gallery.
            rng = torch.Generator(device="cpu").manual_seed(42)
            self.register_buffer("permutation", torch.randperm(hidden_size, generator=rng))
            self.register_buffer("signs", torch.randint(2, (hidden_size,), generator=rng).float().mul_(2).sub_(1))

    def forward(self, visual, visual_mask, text, text_mask, q0, basis=None):
        q0 = q0.float()
        has_edit = text_mask.any(1, keepdim=True)
        features = q0 * self.scale
        if self.variant != "plain":
            context = self.context(visual, visual_mask, text, text_mask, q0)
            features = torch.cat([context, features], dim=-1)
        if self.variant in {"plain", "context"}:
            update = self.update(features) * has_edit / self.scale
            return {"query": F.normalize(q0 + update, dim=-1), "parallel": None, "complement": None, "basis": None}
        if basis is None or basis.shape != (len(q0), q0.size(1), self.rank):
            raise ValueError("Dual-space models require a [batch,hidden,k] reference basis.")
        basis = basis.detach().float()
        if self.variant == "random_basis":
            basis = basis[:, self.permutation, :] * self.signs[None, :, None]
        bt = basis.transpose(1, 2)
        coefficients = (bt @ q0.unsqueeze(-1)).squeeze(-1)
        inherited = (basis @ coefficients.unsqueeze(-1)).squeeze(-1)
        # The gate reads a_j b_j, invariant to the arbitrary sign of singular direction j.
        direction_key = self.gate_direction(bt * self.scale)
        gate = (direction_key * self.gate_context(context).unsqueeze(1)).sum(-1)
        gate = (gate * coefficients / math.sqrt(direction_key.size(-1))).tanh()
        local = self.parallel_head(features) / self.scale
        shifts = (bt @ local.unsqueeze(-1)).squeeze(-1)
        delta_parallel = (basis @ (gate * coefficients + shifts).unsqueeze(-1)).squeeze(-1)
        supplement = self.complement_head(features) / self.scale
        delta_complement = supplement - (basis @ (bt @ supplement.unsqueeze(-1))).squeeze(-1)
        total = q0 + has_edit * (delta_parallel + delta_complement)
        norm = total.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        parallel = (inherited + has_edit * delta_parallel) / norm
        complement = (q0 - inherited + has_edit * delta_complement) / norm
        return {"query": total / norm, "parallel": parallel, "complement": complement, "basis": basis}


def dsc_loss(output: dict, target: Tensor, negatives: Tensor, valid: Tensor,
             margin: float = 0.1, reduction: str = "mean") -> Tensor:
    """Weight two cosine-margin hinges by the positive/negative difference energy.

    The branches share the normalization of the final query. Each valid candidate
    counts once. A sum reduction lets DDP normalize by the global candidate count.
    """
    if (not math.isfinite(margin) or margin < 0 or reduction not in {"sum", "mean"}
            or negatives.ndim != 3 or valid.shape != negatives.shape[:2] or valid.dtype != torch.bool
            or target.shape != (negatives.size(0), negatives.size(2))):
        raise ValueError("DSC expects [B,D], [B,J,D], a [B,J] bool mask and a nonnegative margin.")
    basis = output["basis"]
    if basis is None:
        raise ValueError("DSC requires a dual-space adapter.")
    difference = target.detach().float()[:, None, :] - negatives.detach().float()
    coord = difference @ basis
    aligned = coord @ basis.transpose(1, 2)
    outside = difference - aligned
    e_parallel = aligned.square().sum(-1)
    e_complement = outside.square().sum(-1)
    energy = difference.square().sum(-1) + 1e-12
    win_parallel = (aligned * output["parallel"][:, None, :]).sum(-1)
    win_complement = (outside * output["complement"][:, None, :]).sum(-1)
    losses = (e_parallel * F.relu(margin * e_parallel.sqrt() - win_parallel)
              + e_complement * F.relu(margin * e_complement.sqrt() - win_complement)) / energy
    total = losses.masked_fill(~valid, 0).sum()
    return total if reduction == "sum" else total / valid.sum().clamp_min(1)
