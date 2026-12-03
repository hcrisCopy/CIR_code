"""One retrieval objective for query-conditioned weights and gallery visual evidence."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from sr_lka.model import WeightedPlane


def unit_ball(rows):
    """Bound the score correction without amplifying weak evidence."""
    return rows / rows.norm(dim=-1, keepdim=True).clamp_min(1.0)


class JointVisualHead(nn.Module):
    """Train on frozen native vectors, edit-token states and offline gallery residuals."""

    def __init__(self, hidden, width, score_width, factors, beta):
        super().__init__()
        if min(hidden, width, score_width, factors) < 1 or not math.isfinite(beta) or beta <= 0:
            raise ValueError("Joint projection dimensions and the correction bound must be positive")
        self.beta = beta
        self.query_head = WeightedPlane(hidden, width, score_width, start_at_base=False)
        self.edit_weights = nn.Linear(hidden, factors, bias=False)
        self.gallery_readout = nn.Sequential(nn.Linear(factors, factors, bias=False), nn.GELU(),
                                             nn.Linear(factors, factors, bias=False))

    def query_parts(self, q0, reference, late, early, mask):
        edit = self.query_head.pool_edit(q0, reference, late, early, mask)
        global_query = self.query_head.plane(q0, reference, edit)
        local_query = self.edit_weights(F.normalize(edit, dim=1) * self.query_head.scale)
        return global_query, unit_ball(local_query)

    def gallery_evidence(self, residual):
        # Zero residual stays zero; the trainable nonlinear map adjusts its contribution.
        return unit_ball(residual + self.gallery_readout(residual))

    def forward(self, q0, reference, late, early, mask, gallery_x, gallery_z):
        query, weights = self.query_parts(q0, reference, late, early, mask)
        visual = self.gallery_evidence(gallery_z)
        return query @ gallery_x.T + self.beta * (weights @ visual.T)

    def encode_query(self, q0, reference, late, early, mask):
        query, weights = self.query_parts(q0, reference, late, early, mask)
        return torch.cat((query, self.beta * weights, torch.zeros_like(weights[:, :1])), dim=1)

    def encode_gallery(self, native, residual):
        visual = self.gallery_evidence(residual)
        # Equal-length gallery rows preserve forward() rankings in the cosine evaluator.
        pad = (1.0 - visual.square().sum(dim=1, keepdim=True)).clamp_min(0.0).sqrt()
        return torch.cat((F.normalize(native.float(), dim=1), visual, pad), dim=1)
