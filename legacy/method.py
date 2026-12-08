"""Instruction-conditioned edits in the visual subspace of one decoder layer."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _read_tokens(query: Tensor, keys: Tensor, values: Tensor, valid: Tensor) -> Tensor:
    """Scaled dot-product attention with one query per example."""
    scores = torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1) / math.sqrt(keys.size(-1))
    weights = scores.float().masked_fill(~valid, -torch.inf).softmax(dim=-1)
    return torch.bmm(weights.to(values.dtype).unsqueeze(1), values).squeeze(1)


def _check_tokens(tokens: Tensor, valid: Tensor, name: str) -> None:
    if tokens.ndim != 3 or valid.shape != tokens.shape[:2] or valid.dtype != torch.bool:
        raise ValueError(f"{name} requires [batch, tokens, features] and a matching bool mask")
    if not valid.any(dim=1).all():
        raise ValueError(f"Each sample needs at least one valid {name} token")


class IntentReader(nn.Module):
    """Stage 1. Use the contextual EOS to read the words of the edit."""

    def __init__(self, hidden_size: int, visual_dim: int):
        super().__init__()
        self.query = nn.Linear(hidden_size, visual_dim, bias=False)
        self.key = nn.Linear(hidden_size, visual_dim, bias=False)
        self.value = nn.Linear(hidden_size, visual_dim, bias=False)
        self.norm = nn.LayerNorm(visual_dim)

    def forward(self, eos: Tensor, text: Tensor, valid: Tensor) -> Tensor:
        eos_query = self.query(F.layer_norm(eos, (eos.size(-1),)))
        # EOS is a real context slot, including for an officially empty edit.
        context = torch.cat((eos.unsqueeze(1), text), dim=1)
        context = F.layer_norm(context, (context.size(-1),))
        eos_valid = valid.new_ones((valid.size(0), 1))
        context_mask = torch.cat((eos_valid, valid), dim=1)
        edit = _read_tokens(eos_query, self.key(context), self.value(context), context_mask)
        return self.norm(eos_query + edit)


class ConditionalVisualTransform(nn.Module):
    """Stage 2. Share the update directions across queries and condition them on intent."""

    def __init__(self, visual_dim: int, rank: int):
        super().__init__()
        self.down = nn.Linear(visual_dim, rank, bias=False)
        self.up = nn.Linear(rank, visual_dim, bias=False)
        self.coefficients = nn.Linear(visual_dim, rank)
        self.offset = nn.Linear(visual_dim, rank)
        self.gate = nn.Linear(visual_dim, visual_dim)
        # At initialization the predicted state exactly inherits the reference.
        for layer in (self.coefficients, self.offset):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, source: Tensor, intent: Tensor) -> Tensor:
        gain = self.coefficients(intent).unsqueeze(1)
        bias = self.offset(intent).unsqueeze(1)
        delta = self.up(self.down(source) * gain + bias)
        gate = self.gate(intent).sigmoid().unsqueeze(1)
        return source + gate * delta


class VisualEdit(nn.Module):
    """Stage 3 couples the predicted visual set to EOS and to same-layer target tokens."""

    def __init__(self, hidden_size: int, visual_dim: int = 256, rank: int = 16):
        super().__init__()
        if not 1 <= rank <= visual_dim <= hidden_size or visual_dim < 2:
            raise ValueError("Require 1 <= rank <= visual_dim <= hidden_size and visual_dim >= 2")
        self.intent_reader = IntentReader(hidden_size, visual_dim)
        self.transform = ConditionalVisualTransform(visual_dim, rank)

        # Frozen orthonormal rows define the same coordinates on both branches.
        # An independently seeded CPU draw also reproduces the basis on resume.
        basis = torch.empty(visual_dim, hidden_size, device="cpu", dtype=torch.float32)
        generator = torch.Generator(device="cpu").manual_seed(42)
        nn.init.orthogonal_(basis, generator=generator)
        self.register_buffer("visual_basis", basis)

        self.eos_query = nn.Linear(hidden_size, visual_dim, bias=False)
        self.state_key = nn.Linear(visual_dim, visual_dim, bias=False)
        self.state_value = nn.Linear(visual_dim, visual_dim, bias=False)
        self.eos_update = nn.Linear(visual_dim, hidden_size, bias=False)
        # Step zero reproduces native EOS. Retrieval gradients first open this path.
        nn.init.zeros_(self.eos_update.weight)

    def _project(self, visual: Tensor) -> Tensor:
        return F.linear(F.layer_norm(visual, (visual.size(-1),)), self.visual_basis)

    def edit(
        self, eos: Tensor, text: Tensor, text_mask: Tensor, visual: Tensor, visual_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Return the updated EOS [B,H] and predicted visual tokens [B,N,D]."""
        updated, predicted, _ = self.edit_with_reference(eos, text, text_mask, visual, visual_mask)
        return updated, predicted

    def edit_with_reference(
        self, eos: Tensor, text: Tensor, text_mask: Tensor, visual: Tensor, visual_mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Also expose the inherited state for paired comparisons without another projection."""
        if text.ndim != 3 or text.shape[:2] != text_mask.shape or text_mask.dtype != torch.bool:
            raise ValueError("Edit text requires [batch, tokens, features] and a matching bool mask")
        _check_tokens(visual, visual_mask, "reference image")
        intent = self.intent_reader(eos, text, text_mask)
        reference = self._project(visual)
        predicted = self.transform(reference, intent)
        query = self.eos_query(F.layer_norm(eos, (eos.size(-1),)))
        readout = _read_tokens(query, self.state_key(predicted), self.state_value(predicted), visual_mask)
        return eos + self.eos_update(readout), predicted, reference

    @torch.no_grad()
    def target(self, visual: Tensor) -> Tensor:
        """Only the auxiliary visual labels are detached. Gallery embeddings train normally."""
        return self._project(visual)

    @staticmethod
    def alignment(
        predicted: Tensor,
        predicted_mask: Tensor,
        target: Tensor,
        target_mask: Tensor,
        temperature: float = 0.07,
    ) -> Tensor:
        loss, _ = VisualEdit.alignment_metrics(predicted, predicted_mask, target, target_mask, temperature)
        return loss

    @staticmethod
    def alignment_metrics(
        predicted: Tensor,
        predicted_mask: Tensor,
        target: Tensor,
        target_mask: Tensor,
        temperature: float = 0.07,
        *,
        reference: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Two-way soft Chamfer matching in cosine space, weighted equally per pair.

        Adapted from PyTorch3D's two directed mean reductions in its Chamfer loss.
        https://pytorch3d.readthedocs.io/en/latest/_modules/pytorch3d/loss/chamfer.html
        Soft nearest-neighbor assignment replaces hard KNN. Each token's log-mean-exp
        similarity normalizes for the number of valid candidate tokens.
        """
        if temperature <= 0:
            raise ValueError("Visual matching temperature must be positive")
        _check_tokens(predicted, predicted_mask, "predicted image")
        _check_tokens(target, target_mask, "target image")

        def directed(scores: Tensor, source_mask: Tensor, candidate_mask: Tensor) -> Tensor:
            masked = scores.masked_fill(~candidate_mask.unsqueeze(1), -torch.inf)
            log_count = candidate_mask.sum(-1, keepdim=True).float().log()
            soft_best = temperature * (masked.logsumexp(dim=-1) - log_count)
            distance = (1 - soft_best).masked_fill(~source_mask, 0)
            return distance.sum(-1) / source_mask.sum(-1)

        with torch.autocast(device_type=predicted.device.type, enabled=False):
            target_keys = F.normalize(target.detach().float(), dim=-1).transpose(1, 2)

            def match(states: Tensor) -> Tensor:
                scores = torch.bmm(F.normalize(states.float(), dim=-1), target_keys) / temperature
                forward = directed(scores, predicted_mask, target_mask)
                backward = directed(scores.transpose(1, 2), target_mask, predicted_mask)
                return (0.5 * (forward + backward)).mean()

            loss = match(predicted)
            metrics = {}
            if reference is not None:
                with torch.no_grad():
                    # One Frobenius norm ratio per image, excluding padded tokens.
                    delta_sq = (predicted - reference).square().sum(-1).masked_fill(~predicted_mask, 0)
                    ref_sq = reference.square().sum(-1).masked_fill(~predicted_mask, 0)
                    metrics["relative_visual_edit"] = (delta_sq.sum(-1) / ref_sq.sum(-1)).sqrt().mean()
                    metrics["inherited_visual"] = match(reference)
            return loss, metrics
