"""SCVER modules A-D over frozen Qwen3-VL and DINOv3 features.

Module A turns the two frozen dense feature fields of one image into a set of attribute slots:
Qwen layer-14 tokens give the semantic anchor, DINOv3 patches registered onto the same grid give
a shared readout and a complementary residual. Module B reads the edit text from two depths into
a small number of semantic factors. Module C predicts, per factor, which slots of the reference
survive and what target state the edit asks for, and turns that into a global score against a
candidate's slots. Module D re-scores a shortlist with the same evidence plus the competition
inside that shortlist.

A candidate is never scored by comparing slot s of one image with slot s of another: the shared
codebook does not promise that slot s means the same thing across images. Every cross-image
comparison is a smooth maximum over the candidate's own slots.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


EPS = 1e-6


def unit(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), dim=-1)


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    if mask.shape != logits.shape:
        raise ValueError(f"Mask {tuple(mask.shape)} must match logits {tuple(logits.shape)}; "
                         f"broadcast the absent axis at the call site")
    filled = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    weight = filled.softmax(dim)
    # Rows without a valid position would otherwise carry the uniform distribution.
    return weight * mask.to(weight.dtype)


class EvidenceEncoder(nn.Module):
    """Module A: shared and complementary cross-model visual evidence, pooled into slots."""

    def __init__(self, hidden=2048, native=192, dim=128, slots=8):
        super().__init__()
        self.dim, self.slots = dim, slots
        self.semantic = nn.Linear(hidden, dim, bias=False)
        self.shared = nn.Linear(native, dim, bias=False)
        self.residual = nn.Linear(native, dim, bias=False)
        self.subtract = nn.Linear(dim, dim, bias=False)
        self.merge = nn.Linear(3 * dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.queries = nn.Parameter(torch.randn(slots, dim) / math.sqrt(dim))

    def forward(self, qwen, native, mask):
        if qwen.shape[:2] != mask.shape or native.shape[:2] != mask.shape:
            raise ValueError(f"Evidence inputs {tuple(qwen.shape)}, {tuple(native.shape)} "
                             f"disagree with mask {tuple(mask.shape)}")
        anchor = unit(self.semantic(qwen.float()))
        common = unit(self.shared(native.float()))
        # The residual keeps whatever DINOv3 says beyond the projection of the Qwen anchor.
        leftover = self.norm(self.residual(native.float()) - self.subtract(anchor.detach()))
        token = self.norm(self.merge(torch.cat((anchor, common, leftover), dim=-1)))
        logits = torch.einsum("sd,bnd->bsn", self.queries, token) / math.sqrt(self.dim)
        attention = masked_softmax(logits, mask[:, None, :].expand_as(logits), dim=2)
        mass = attention.sum(2)
        if not (mass > 0).all():
            raise ValueError("An evidence slot received no token; check the visual mask")
        slots = self.norm(torch.einsum("bsn,bnd->bsd", attention, token))
        return dict(token=token, anchor=anchor, common=common, slots=slots,
                    attention=attention, mask=mask)


class EditReader(nn.Module):
    """Module B: read the edit text from two depths into a few semantic factors.

    The cached edit tokens are already projected to 192 dims by the published instruction
    stage, so the token projections start from that width while the terminal and reference
    context stay at the backbone width.
    """

    def __init__(self, token_width=192, hidden=2048, dim=128, factors=4):
        super().__init__()
        self.dim, self.factors = dim, factors
        self.late = nn.Linear(token_width, dim, bias=False)
        self.early = nn.Linear(token_width, dim, bias=False)
        self.value = nn.Linear(token_width, dim, bias=False)
        self.combine = nn.LayerNorm(dim)
        self.context = nn.Linear(2 * hidden, dim)
        self.context_norm = nn.LayerNorm(dim)
        self.queries = nn.Parameter(torch.randn(factors, dim) / math.sqrt(dim))
        self.scale = math.sqrt(hidden)

    def forward(self, terminal, reference, late, early, mask):
        combined = self.combine(unit(self.late(late.float())) + unit(self.early(early.float())))
        value = self.value(late.float())
        context = self.context_norm(self.context(
            torch.cat((unit(terminal), unit(reference)), dim=-1) * self.scale))
        key = self.queries[None] + context[:, None, :]
        logits = torch.einsum("bfd,bld->bfl", key, combined) / math.sqrt(self.dim)
        attention = masked_softmax(logits, mask[:, None, :].expand_as(logits), dim=2)
        factors = self.combine(torch.einsum("bfl,bld->bfd", attention, value))
        return dict(factors=factors, attention=attention,
                    edit=factors.mean(1), mask=mask)


def evidence_match(prototype: torch.Tensor, slots: torch.Tensor, temperature: float) -> torch.Tensor:
    """Smooth maximum cosine between prototypes and each candidate's valid slots.

    `prototype` is [B, F, d] and `slots` is [B, J, S, d]; the result is [B, F, J]. Slot index is
    never paired across images, so the match is a maximum over the candidate's own slots. The
    logsumexp keeps the gradient on every slot instead of only the argmax one.
    """
    if prototype.ndim != 3 or slots.ndim != 4:
        raise ValueError(f"Expected [b, f, d] and [b, j, s, d], got "
                         f"{tuple(prototype.shape)} and {tuple(slots.shape)}")
    cosine = torch.einsum("bfd,bjsd->bfjs", unit(prototype), unit(slots)) / temperature
    return temperature * (torch.logsumexp(cosine, dim=-1) - math.log(slots.shape[-2]))


class Selector(nn.Module):
    """Module C: per-factor keep/edit/ignore roles and the predicted target state."""

    def __init__(self, dim=128, factors=4):
        super().__init__()
        self.dim, self.factors = dim, factors
        self.role = nn.Sequential(nn.Linear(3 * dim, 64), nn.GELU(), nn.Linear(64, 3))
        self.target = nn.Linear(3 * dim, dim, bias=False)
        self.weight = nn.Linear(dim, 1, bias=False)
        nn.init.zeros_(self.weight.weight)

    def forward(self, edit, slots):
        factors = edit["factors"]
        joined = torch.einsum("bfd,bsd->bfsd", factors, slots)
        pair = torch.cat((factors[:, :, None].expand_as(joined),
                          slots[:, None].expand(len(slots), self.factors, -1, -1), joined), dim=-1)
        role = self.role(pair).softmax(-1)
        keep, change_role = role[..., 0], role[..., 1]
        keep_proto = (keep[..., None] * slots[:, None]).sum(2) / (EPS + keep.sum(-1)[..., None])
        edit_proto = ((change_role[..., None] * slots[:, None]).sum(2)
                      / (EPS + change_role.sum(-1)[..., None]))
        target = unit(self.target(torch.cat((factors, edit_proto, factors * edit_proto), dim=-1)))
        beta = torch.softmax(self.weight(factors).squeeze(-1), dim=-1)
        return dict(roles=role, keep=keep_proto, edited=edit_proto, target=target,
                    beta=beta, factors=factors)


class Competition(nn.Module):
    """Module D: candidate-conditioned local score and a permutation-equivariant correction."""

    def __init__(self, dim=128, eta=0.1, width=32):
        super().__init__()
        self.eta = eta
        self.score = nn.Sequential(nn.Linear(dim + 6, 64), nn.GELU(), nn.Linear(64, 1))
        self.set_context = nn.Sequential(nn.Linear(5, width), nn.GELU(), nn.Linear(width, width))
        self.correct = nn.Sequential(nn.Linear(2 * width + 5, width), nn.GELU(),
                                     nn.Linear(width, 1))
        nn.init.zeros_(self.correct[-1].weight)
        nn.init.zeros_(self.correct[-1].bias)

    def forward(self, edit, selector, candidate_slots, global_scores, temperature):
        factors, beta = edit["factors"], selector["beta"]
        width = candidate_slots.shape[1]
        keep_score = evidence_match(selector["keep"], candidate_slots, temperature)
        old_score = evidence_match(selector["edited"], candidate_slots, temperature)
        new_score = evidence_match(selector["target"], candidate_slots, temperature)
        # Mean role probability per factor, broadcast over candidates: a context, not a score.
        roles = selector["roles"].mean(2)[:, :, None, :].expand(-1, -1, width, -1)
        pair = torch.cat((factors[:, :, None, :].expand(-1, -1, width, -1),
                          keep_score[..., None], old_score[..., None], new_score[..., None],
                          roles), dim=-1)
        local = (beta[..., None] * self.score(pair).squeeze(-1)).sum(1)
        coordinates = torch.stack((global_scores, local,
                                   (beta[..., None] * keep_score).sum(1),
                                   (beta[..., None] * new_score).sum(1),
                                   (beta[..., None] * old_score).sum(1)), dim=-1)
        context = self.set_context(coordinates)
        width = coordinates.shape[1]
        shared = context.mean(1, keepdim=True).expand(-1, width, -1)
        spread = context.max(1, keepdim=True).values.expand(-1, width, -1)
        pooled = torch.cat((coordinates, shared, spread), dim=-1)
        correction = self.eta * torch.tanh(self.correct(pooled).squeeze(-1))
        return dict(local=local, correction=correction, coordinates=coordinates,
                    keep=keep_score, old=old_score, new=new_score)


def masked_mean(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of the valid positions, used as the reference content vector for module B."""
    weight = mask.to(tokens.dtype)[..., None]
    total = weight.sum(1).clamp_min(1)
    return (tokens.float() * weight).sum(1) / total


class SCVER(nn.Module):
    """One forward interface for modules A-D."""

    def __init__(self, hidden=2048, native=192, token_width=192, dim=128, slots=8, factors=4,
                 eta=0.1, slot_temperature=0.1, local_temperature=0.1):
        super().__init__()
        self.dim, self.factors = dim, factors
        self.slot_temperature = slot_temperature
        self.local_temperature = local_temperature
        self.evidence = EvidenceEncoder(hidden, native, dim, slots)
        self.reader = EditReader(token_width, hidden, dim, factors)
        self.selector = Selector(dim, factors)
        self.competition = Competition(dim, eta)

    def slot_table(self, tokens, native, mask):
        """Slots of a batch of gallery images, in the order given."""
        return self.evidence(tokens, native, mask)["slots"]

    def encode(self, reference_tokens, reference_native, reference_mask,
               terminal, late, early, text_mask):
        evidence = self.evidence(reference_tokens, reference_native, reference_mask)
        content = masked_mean(reference_tokens, reference_mask)
        edit = self.reader(terminal, content, late, early, text_mask)
        selector = self.selector(edit, evidence["slots"])
        return dict(evidence=evidence, edit=edit, selector=selector)

    def slot_scores(self, selector, candidate_slots, temperature=None):
        """s_slot(c) = sum_f beta_f * smooth-max_j cos(e'_f, z_j^c), shape [B, J].

        `candidate_slots` is [B, J, S, d]. Only the predicted target state is read here; the
        keep/old-state responses are inputs to module D, not part of the global score.
        """
        temperature = self.slot_temperature if temperature is None else temperature
        response = evidence_match(selector["target"], candidate_slots, temperature)
        return (selector["beta"][..., None] * response).sum(1)

    def rerank(self, edit, selector, candidate_slots, global_scores, temperature=None):
        temperature = self.local_temperature if temperature is None else temperature
        return self.competition(edit, selector, candidate_slots, global_scores, temperature)
