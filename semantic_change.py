"""Train-only change statistics and external adapters for frozen Qwen features."""

from collections import defaultdict
from itertools import combinations
import math
import re

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@torch.no_grad()
def fit_basis(reference: Tensor, language: Tensor, target: Tensor, rank: int,
              ridge: float = 0.01) -> dict[str, Tensor]:
    """Fit the right singular vectors of language/change covariance conditional on reference.

    Each input row is one training triple; image statistics pool fixed projected tokens.
    Ridge regularizes the sample covariance, making its coefficient independent of n.
    """
    if reference.ndim != 2 or reference.shape != language.shape or reference.shape != target.shape:
        raise ValueError("Reference, language and target summaries must have the same [n, dim] shape.")
    count, dim = reference.shape
    if not 1 <= rank <= min(count - 1, dim) or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError(f"Need ridge > 0 and rank in [1, min(n-1,dim)] for n={count}, dim={dim}.")
    ref = reference.detach().to(device="cpu", dtype=torch.float64)
    lang = language.detach().to(device="cpu", dtype=torch.float64)
    delta = target.detach().to(device="cpu", dtype=torch.float64) - ref
    ref_mean, lang_mean = ref.mean(0), lang.mean(0)
    ref = ref - ref_mean
    lang = lang - lang_mean
    delta = delta - delta.mean(0)
    gram = ref.T @ ref / (count - 1)
    gram.diagonal().add_(ridge)
    responses = torch.cat([lang, delta], dim=1)
    regression = torch.linalg.solve(gram, (ref.T @ responses) / (count - 1))
    lang_residual, delta_residual = (responses - ref @ regression).split(dim, dim=1)
    cross_covariance = lang_residual.T @ delta_residual / (count - 1)
    left, singular, right_t = torch.linalg.svd(cross_covariance, full_matrices=False)
    if singular[rank - 1] <= singular[0] * dim * torch.finfo(singular.dtype).eps:
        raise ValueError("Insufficient independent training changes for this rank; lower --change-rank or use more triples.")
    return {name: value.float().contiguous() for name, value in {
        "reference_mean": ref_mean, "language_mean": lang_mean, "language_regression": regression[:, :dim],
        "language_basis": left[:, :rank], "change_basis": right_t[:rank].T, "singular_values": singular[:rank],
    }.items()}


class SemanticAdapter(nn.Module):
    """Read edit slots, attend to reference patches, then edit in fixed visual coordinates.

    Learnable pooling queries and masked cross-attention follow ConText-CIR (src/Models.py):
    https://github.com/mvrl/ConText-CIR
    The visual values are the original projected patches, so that adding a fitted
    change direction has exactly the same meaning as in the offline supervision.
    """

    def __init__(self, hidden_size: int, dim: int, rank: int, slots: int = 8):
        super().__init__()
        if not 1 <= rank <= dim <= hidden_size or slots < 1:
            raise ValueError("Require 1 <= rank <= dim <= hidden_size and at least one slot.")
        for name, shape in {
            "reference_mean": (dim,), "language_mean": (dim,), "language_regression": (dim, dim),
            "language_basis": (dim, rank), "change_basis": (dim, rank), "singular_values": (rank,),
        }.items():
            self.register_buffer(name, torch.zeros(shape))
        self.slots = nn.Parameter(torch.randn(slots, dim) / math.sqrt(dim))
        self.eos_query = nn.Linear(dim, dim)
        self.text_key = nn.Linear(dim, dim, bias=False)
        self.text_value = nn.Linear(dim, dim, bias=False)
        self.intent_norm = nn.LayerNorm(dim)
        self.visual_key = nn.Linear(dim, dim, bias=False)
        self.condition = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU())
        self.gate = nn.Linear(dim, rank)
        self.signed = nn.Linear(dim, rank)
        self.residual = nn.Linear(dim, dim)
        self.output = nn.Linear(dim, hidden_size, bias=False)
        nn.init.zeros_(self.output.weight)
        self.output_scale = hidden_size ** -0.5

    @torch.no_grad()
    def set_basis(self, state: dict[str, Tensor]) -> None:
        buffers = dict(self.named_buffers())
        if state.keys() != buffers.keys():
            raise ValueError(f"Expected fitted statistics {tuple(buffers)}, got {tuple(state)}.")
        for name, value in state.items():
            if value.shape != buffers[name].shape or not torch.isfinite(value).all():
                raise ValueError(f"Invalid fitted statistic {name}, expected {tuple(buffers[name].shape)}.")
            buffers[name].copy_(value)

    @staticmethod
    def _read(query: Tensor, key: Tensor, value: Tensor, valid: Tensor) -> Tensor:
        scores = (query @ key.transpose(1, 2)) / math.sqrt(key.size(-1))
        weights = scores.masked_fill(~valid[:, None, :], -torch.inf).softmax(-1)
        return weights @ value

    def forward(self, visual: Tensor, visual_mask: Tensor, text: Tensor, text_mask: Tensor,
                eos: Tensor, q0: Tensor) -> tuple[Tensor, Tensor]:
        visual, text, eos = visual.float(), text.float(), eos.float()
        queries = self.slots.unsqueeze(0) + self.eos_query(eos).unsqueeze(1)
        # CIRR test1 includes an empty caption. In that row EOS is the only text context.
        context = torch.cat([text, eos.unsqueeze(1)], dim=1)
        valid = torch.cat([text_mask, ~text_mask.any(1, keepdim=True)], dim=1)
        read = self._read(queries, self.text_key(context), self.text_value(context), valid)
        intent = self.intent_norm(queries + read)
        state = self._read(intent, self.visual_key(visual), visual, visual_mask)
        features = self.condition(torch.cat([intent, state], dim=-1))
        coeff = self.gate(features).sigmoid() * self.signed(features)
        change = coeff @ self.change_basis.T
        # Keep the unmodeled residual orthogonal to V and below 10% of the modeled norm.
        residual = self.residual(features)
        residual = residual - (residual @ self.change_basis) @ self.change_basis.T
        cap = 0.1 * change.norm(dim=-1, keepdim=True)
        scale = (cap / residual.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1)
        edited = state + change + scale * residual
        update = self.output(edited.mean(1)) * self.output_scale
        return F.normalize(q0.float() + update, dim=-1), coeff.mean(1)

    @torch.no_grad()
    def change_targets(self, reference: Tensor, language: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
        """Ground-truth displacement in V and per-query language relevance for its axes."""
        reference = reference.float()
        truth = (target.float() - reference) @ self.change_basis
        residual = language.float() - self.language_mean - (reference - self.reference_mean) @ self.language_regression
        relevance = (residual @ self.language_basis).abs() * self.singular_values
        # A zero residual conveys no direction-specific supervision.
        weights = relevance / relevance.sum(-1, keepdim=True).clamp_min(torch.finfo(relevance.dtype).tiny)
        return truth, weights


class PlainAdapter(nn.Module):
    """Frozen-base control: an external bottleneck on the original query, trained by retrieval alone."""

    def __init__(self, hidden_size: int, dim: int):
        super().__init__()
        if not 1 <= dim <= hidden_size:
            raise ValueError("Require 1 <= dim <= hidden_size for the bottleneck.")
        self.down = nn.Linear(hidden_size, dim)
        self.up = nn.Linear(dim, hidden_size, bias=False)
        nn.init.zeros_(self.up.weight)
        self.scale = math.sqrt(hidden_size)

    def forward(self, visual: Tensor, visual_mask: Tensor, text: Tensor, text_mask: Tensor,
                eos: Tensor, q0: Tensor) -> tuple[Tensor, None]:
        base = q0.float()
        update = self.up(F.gelu(self.down(base * self.scale))) / self.scale
        return F.normalize(base + update, dim=-1), None


def transition_loss(predicted: Tensor, truth: Tensor, weights: Tensor) -> Tensor:
    per_axis = F.smooth_l1_loss(predicted, truth, reduction="none")
    return (weights * per_axis).sum(-1).mean()


def paired_losses(query: Tensor, gallery: Tensor, predicted: Tensor, truth: Tensor, pairs,
                  margin: float = 0.1) -> tuple[Tensor, Tensor]:
    """Mean swap hinge and coefficient displacement loss over eligible pairs in the batch."""
    indices = torch.as_tensor(pairs, device=query.device, dtype=torch.long).reshape(-1, 2)
    if not len(indices):
        return query.sum() * 0, predicted.sum() * 0
    a, b = indices.unbind(1)
    swap_advantage = ((query[a] - query[b]) * (gallery[a] - gallery[b])).sum(-1)
    pair_loss = F.relu(margin - swap_advantage).mean()
    change = predicted[a] - predicted[b]
    label = truth[a] - truth[b]
    actual_norm = label.norm(dim=-1)
    direction = 1 - F.cosine_similarity(change, label, dim=-1, eps=1e-6)
    magnitude = F.smooth_l1_loss(change.norm(dim=-1), actual_norm, reduction="none")
    difference_loss = (direction.masked_fill(actual_norm < 1e-6, 0) + magnitude).mean()
    return pair_loss, difference_loss


# Match complete edit clauses. For example, "longer sleeves" is a sleeve change,
# while "longer" alone is a garment length change. Unmatched text supplies no evidence.
_CLAUSES = {
    "sleeves": {
        "none": r"(?:is |looks )?sleeveless|(?:has |with )?no sleeves|without sleeves",
        "short": r"(?:has |with )?short sleeves?|(?:is )?short sleeved",
        "long": r"(?:has |with )?long sleeves?|(?:is )?long sleeved",
    },
    "sleeve_length_change": {
        "longer": r"(?:has |with )?longer sleeves?|(?:the )?sleeves? (?:are|is) longer",
        "shorter": r"(?:has |with )?shorter sleeves?|(?:the )?sleeves? (?:are|is) shorter",
    },
    "garment_length_change": {
        "longer": r"(?:is |looks )?(?:a (?:bit|little) )?longer(?: in length)?",
        "shorter": r"(?:is |looks )?(?:a (?:bit|little) )?shorter(?: in length)?",
    },
    "brightness_change": {
        "lighter": r"(?:is |looks )?(?:a (?:bit|little) )?lighter(?: in colou?r)?|has a lighter colou?r",
        "darker": r"(?:is |looks )?(?:a (?:bit|little) )?darker(?: in colou?r)?|has a darker colou?r",
    },
    "fit_change": {
        "tighter": r"(?:is |looks )?(?:tighter|more (?:fitted|form fitting))",
        "looser": r"(?:is |looks )?(?:looser|more (?:loose|baggy)|baggier)",
    },
}
_CLAUSES = {axis: {value: re.compile(pattern) for value, pattern in values.items()}
            for axis, values in _CLAUSES.items()}
_SOLID_COLOR = re.compile(r"(?:is |looks )?(?:a )?(?:solid|entirely|all|completely) "
                          r"(black|white|red|green|blue|pink|brown|purple|yellow|gray|grey|orange)")
_FACING = re.compile(r"(?:(?:the |a |an )?([a-z]+)(?: is)? )?(?:facing|faces|looking|looks) "
                     r"(?:to (?:the )?)?(left|right)")
_AMOUNT = re.compile(r"(?:has |is |with )?(more|less|fewer) ([a-z]+(?: [a-z]+)?)")


def _edit_constraints(caption):
    constraints = defaultdict(set)
    for clause in re.split(r"\band\b|[,.!?;]", caption.casefold().replace("-", " ")):
        clause = " ".join(clause.split())
        # Negated or comparative descriptions often mention the source's attributes.
        if re.search(r"\b(?:not|than|instead|rather|or)\b|n't\b", clause):
            continue
        for axis, values in _CLAUSES.items():
            for value, pattern in values.items():
                if pattern.fullmatch(clause):
                    constraints[axis].add(value)
        color = _SOLID_COLOR.fullmatch(clause)
        if color:
            constraints["solid_color"].add(color.group(1).replace("grey", "gray"))
        facing = _FACING.fullmatch(clause)
        if facing:
            # "the dog faces left" and "the man faces right" can both hold.
            constraints[f"facing:{facing.group(1) or ''}"].add(facing.group(2))
        amount = _AMOUNT.fullmatch(clause)
        if amount:
            constraints[f"amount:{amount.group(2)}"].add("up" if amount.group(1) == "more" else "down")
    # Ambiguous edits cannot establish a directional label for this attribute.
    return {axis: next(iter(values)) for axis, values in constraints.items() if len(values) == 1}


def candidate_pairs(queries) -> list[tuple[int, int]]:
    """Find distinct training edits whose annotated targets can serve as swapped negatives."""
    groups = defaultdict(list)
    constraints = []
    captions = []
    for i, query in enumerate(queries):
        if query.target is None:
            raise ValueError("Pair mining requires labeled training triples.")
        groups[(query.category, query.reference)].append(i)
        captions.append(tuple(re.findall(r"\w+", query.caption.casefold())))
        constraints.append({} if query.category == "cirr" else _edit_constraints(query.caption))
    candidates = []
    for group in groups.values():
        for a, b in combinations(group, 2):
            qa, qb = queries[a], queries[b]
            if qa.target == qb.target or not captions[a] or not captions[b] or captions[a] == captions[b]:
                continue
            if qa.category == "cirr":
                # CIRR annotators saw the six-image set and described one unique target.
                # Thus each swapped target must have been an actual distractor for the other edit.
                # https://openaccess.thecvf.com/content/ICCV2021/papers/Liu_Image_Retrieval_on_Real-Life_Images_With_Pre-Trained_Vision-and-Language_Models_ICCV_2021_paper.pdf
                supported = (len(qa.group) == len(qb.group) == 6
                             and qb.target in qa.group and qa.target in qb.group)
            else:
                axes = constraints[a].keys() & constraints[b].keys()
                supported = any(constraints[a][k] != constraints[b][k] for k in axes)
            if supported:
                candidates.append((a, b))
    return candidates


@torch.no_grad()
def confident_pairs(queries, base_queries: Tensor, gallery_targets: Tensor,
                    margin: float = 0.02) -> list[tuple[int, int]]:
    """Require reciprocal native preference on top of independent annotation evidence.

    Base query and target embeddings have one row per query. The two positive
    margins verify that these labeled targets are distinguishable under the edits.
    This conservative heuristic can legitimately yield no pairs on a small split.
    """
    if (base_queries.ndim != 2 or base_queries.shape != gallery_targets.shape
            or len(base_queries) != len(queries) or not math.isfinite(margin) or margin < 0):
        raise ValueError("Pair mining requires aligned [n,hidden] embeddings and a nonnegative margin.")
    candidates = candidate_pairs(queries)
    base = F.normalize(base_queries.detach().float(), dim=-1)
    gallery = F.normalize(gallery_targets.detach().to(base), dim=-1)
    kept = []
    for offset in range(0, len(candidates), 512):
        chunk = candidates[offset:offset + 512]
        a, b = torch.tensor(chunk, device=base.device).unbind(1)
        delta = gallery[a] - gallery[b]
        own_a = (base[a] * delta).sum(-1)
        own_b = -(base[b] * delta).sum(-1)
        kept.extend(pair for pair, keep in zip(chunk, ((own_a > margin) & (own_b > margin)).tolist()) if keep)
    return kept
