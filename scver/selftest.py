"""CPU self-test for the SCVER modules. No data, no GPU, no training.

Every check here guards a contract the training and evaluation stages rely on: mask handling,
slot normalisation, the empty-edit case, candidate-order equivariance and finiteness. Run
`python -m scver.selftest` before any GPU run.
"""

import torch

from scver.grid import NATIVE_GRID, overlap_weights, register_batch
from scver.model import SCVER, masked_softmax


def check_grid():
    for rows, columns in ((2, 2), (14, 14), (9, 20), (40, 60), (4, 77)):
        weight = overlap_weights(rows, columns)
        assert weight.shape == (rows * columns, NATIVE_GRID ** 2), weight.shape
        assert torch.isfinite(weight).all()
        assert (weight.sum(1) - 1).abs().max() < 1e-5, (rows, columns)
        assert (weight >= 0).all()
    native = torch.randn(3, NATIVE_GRID ** 2, 192)
    shapes = [(9, 20), (14, 14), (4, 4)]
    blocks = register_batch(native, shapes)
    assert blocks.shape == (sum(r * c for r, c in shapes), 192), blocks.shape
    assert torch.isfinite(blocks).all()
    print(f"grid ok: cells {[r * c for r, c in shapes]}")


def build(seed=42, dim=64, slots=8, factors=4):
    torch.manual_seed(seed)
    return SCVER(dim=dim, slots=slots, factors=factors).eval()


def check_evidence(model):
    spans = [17, 9, 30]
    width = max(spans)
    qwen = torch.randn(3, width, 2048)
    native = torch.randn(3, width, 192)
    mask = torch.zeros(3, width, dtype=torch.bool)
    for i, span in enumerate(spans):
        mask[i, :span] = True
    slots = model.slot_table(qwen, native, mask)
    assert slots.shape == (3, model.evidence.slots, model.dim), slots.shape
    assert torch.isfinite(slots).all()
    # LayerNorm leaves a fixed scale of sqrt(dim); matching is always done after unit().
    for i, span in enumerate(spans):
        norms = slots[i].norm(dim=-1)
        assert (norms - norms[0]).abs().max() < 2e-2, (i, norms)
    attention = model.evidence(qwen, native, mask)["attention"]
    for i, span in enumerate(spans):
        if span < width:
            assert attention[i, :, span:].abs().max() < 1e-8, f"padding received attention at {i}"
        assert (attention[i, :, :span].sum(1) - 1).abs().max() < 1e-5, i
    print("evidence ok: slot scale stable, padding silent")


def check_empty_edit(model):
    """A query with no edit token must contribute exactly zero in module B."""
    qwen = torch.randn(2, 12, 2048)
    native = torch.randn(2, 12, 192)
    mask = torch.ones(2, 12, dtype=torch.bool)
    late = torch.randn(2, 5, 2048)
    early = torch.randn(2, 5, 2048)
    text_mask = torch.ones(2, 5, dtype=torch.bool)
    text_mask[1] = False
    late[1] = 0
    early[1] = 0
    out = model.encode(qwen, native, mask, torch.randn(2, 2048), late, early, text_mask)
    attention = out["edit"]["attention"]
    assert attention[1].abs().max() < 1e-8, "empty edit received attention mass"
    assert out["edit"]["factors"][1].abs().max() < 1e-8, "empty edit produced a factor"
    assert out["edit"]["factors"][0].abs().max() > 0
    print("edit reader ok: empty edit is exactly zero")
    return out


def check_selector(model, out):
    selector = out["selector"]
    roles = selector["roles"]
    assert roles.shape == (2, model.factors, model.evidence.slots, 3), roles.shape
    assert (roles.sum(-1) - 1).abs().max() < 1e-5
    assert (selector["beta"].sum(-1) - 1).abs().max() < 1e-5
    assert torch.isfinite(selector["target"]).all()
    norms = selector["target"].norm(dim=-1)
    assert (norms - 1).abs().max() < 1e-4
    print("selector ok: roles and factor weights normalised, target is unit")


def check_scores(model, out):
    candidates = 7
    slots = model.slot_table(torch.randn(candidates, 11, 2048),
                             torch.randn(candidates, 11, 192),
                             torch.ones(candidates, 11, dtype=torch.bool))
    batched = slots[None].expand(2, -1, -1, -1)
    scores = model.slot_scores(out["selector"], batched)
    assert scores.shape == (2, candidates), scores.shape
    assert torch.isfinite(scores).all()
    global_scores = scores + torch.randn(2, candidates) * 0.1
    detail = model.rerank(out["edit"], out["selector"], batched, global_scores)
    assert detail["local"].shape == (2, candidates)
    assert detail["correction"].shape == (2, candidates)
    assert detail["correction"].abs().max() < model.competition.eta + 1e-6
    order = torch.tensor([3, 0, 6, 1, 5, 2, 4])
    permuted = model.slot_scores(out["selector"], batched[:, order])
    assert (permuted - scores[:, order]).abs().max() < 1e-5, "slot scores are not equivariant"
    detail_permuted = model.rerank(out["edit"], out["selector"], batched[:, order],
                                   global_scores[:, order])
    assert (detail_permuted["local"] - detail["local"][:, order]).abs().max() < 1e-5
    assert (detail_permuted["correction"] - detail["correction"][:, order]).abs().max() < 1e-5
    print("scores ok: finite and permutation-equivariant")


def check_masked_softmax():
    logits = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    mask = torch.tensor([[True, True, False], [False, False, False]])
    weight = masked_softmax(logits, mask, dim=1)
    assert (weight[0, :2].sum() - 1).abs() < 1e-6
    assert weight[0, 2].abs() < 1e-8
    assert weight[1].abs().max() < 1e-8, "an all-false row must be zero, not uniform"
    try:
        masked_softmax(logits, mask[0], dim=1)
    except ValueError:
        pass
    else:
        raise AssertionError("a mis-shaped mask must be rejected, not broadcast")
    print("masked softmax ok: empty rows are zero, shape checked")


def main():
    check_masked_softmax()
    check_grid()
    model = build()
    check_evidence(model)
    out = check_empty_edit(model)
    check_selector(model, out)
    check_scores(model, out)
    print("all self-tests passed")


if __name__ == "__main__":
    main()
