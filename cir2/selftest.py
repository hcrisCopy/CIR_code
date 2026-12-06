"""CPU checks for the queue, the contrastive loss and the batching helpers."""

import torch

from cir2.train import NegativeQueue, chunks, contrastive


def check_chunks():
    assert list(chunks(10, 4)) == [(0, 4), (4, 8), (8, 10)]
    assert list(chunks(0, 4)) == []
    covered = [i for a, b in chunks(10, 4) for i in range(a, b)]
    assert covered == list(range(10))
    print("chunks ok")


def check_queue_growth():
    queue = NegativeQueue(4, 3, torch.device("cpu"))
    assert queue.usable().shape == (0, 3)
    queue.push(torch.ones(2, 3))
    assert queue.filled == 2 and queue.usable().shape == (2, 3)
    queue.push(torch.full((2, 3), 2.0))
    assert queue.filled == 4, queue.filled
    assert torch.equal(queue.usable(), torch.cat((torch.ones(2, 3), torch.full((2, 3), 2.0))))
    queue.push(torch.full((3, 3), 3.0))
    # A ring buffer keeps cyclic order in memory, so only the contents may be asserted: the three
    # newest entries plus one leftover 2. Order inside the queue never reaches the loss.
    kept = queue.usable()
    assert kept.shape == (4, 3), kept.shape
    assert torch.equal(kept[:, 0].sort().values, torch.tensor([2.0, 3.0, 3.0, 3.0])), kept[:, 0]
    print("queue growth and wraparound ok")


def check_queue_oversized():
    queue = NegativeQueue(3, 2, torch.device("cpu"))
    queue.push(torch.arange(12, dtype=torch.float32).reshape(6, 2))
    assert torch.equal(queue.usable(), torch.tensor([[6.0, 7.0], [8.0, 9.0], [10.0, 11.0]]))
    print("oversized push keeps the newest tail ok")


def check_detach():
    queue = NegativeQueue(8, 4, torch.device("cpu"))
    batch = torch.randn(3, 4, requires_grad=True)
    queue.push(batch)
    assert not queue.values.requires_grad, "queue must hold detached vectors"
    print("queue stores detached vectors ok")


def check_contrastive():
    torch.manual_seed(0)
    queries = torch.nn.functional.normalize(torch.randn(4, 6), dim=1).requires_grad_(True)
    targets = torch.nn.functional.normalize(torch.randn(4, 6), dim=1)
    empty = NegativeQueue(0, 6, torch.device("cpu"))
    loss = contrastive(queries, targets, empty, 0.05)
    manual = torch.nn.functional.cross_entropy(queries @ targets.T / 0.05, torch.arange(4))
    assert torch.allclose(loss, manual, atol=1e-6), (loss, manual)

    queue = NegativeQueue(5, 6, torch.device("cpu"))
    queue.push(torch.nn.functional.normalize(torch.randn(5, 6), dim=1))
    bigger = contrastive(queries, targets, queue, 0.05)
    assert bigger.shape == ()
    assert torch.isfinite(bigger)
    # Positives must sit in the first columns, so the perfect-alignment case has to be tiny.
    same = contrastive(queries, queries.detach(), queue, 0.05)
    assert same < loss, (same, loss)
    bigger.backward()
    assert queries.grad is not None and queries.grad.abs().sum() > 0
    print("contrastive loss matches manual CE and reaches the query vector ok")


def check_false_negative_note():
    """A duplicated positive inside the queue only lowers the reported loss bound, never breaks it."""
    queries = torch.tensor([[1.0, 0.0]])
    targets = torch.tensor([[1.0, 0.0]])
    queue = NegativeQueue(1, 2, torch.device("cpu"))
    queue.push(torch.tensor([[1.0, 0.0]]))
    loss = contrastive(queries, targets, queue, 1.0)
    expected = torch.log(torch.tensor(2.0))
    assert torch.allclose(loss, expected, atol=1e-6), (loss, expected)
    print("duplicate-in-queue case behaves as expected (this is the known false-negative bias)")


def check_factors():
    import torch.nn.functional as F

    from cir2.factors import FactorComposer, FactorDecoder

    torch.manual_seed(0)
    hidden, factors, batch, tokens = 8, 4, 3, 5
    module = FactorComposer(hidden=hidden, factors=factors, width=4)
    image = torch.randn(batch, tokens, hidden)
    mask = torch.ones(batch, tokens, dtype=torch.bool)
    mask[1, 3:] = False
    mask[2, 1:] = False

    z = module.image_factors(image, mask)
    assert z.shape == (batch, factors, hidden), z.shape
    assert (z.norm(dim=-1) - 1).abs().max() < 1e-4, "factor states must be unit norm"
    # Padding must not influence a row at all.
    masked = image.clone()
    masked[1, 3:] = 1e3
    assert torch.allclose(module.image_factors(masked, mask), z, atol=1e-5)

    text = torch.randn(batch, 4, hidden)
    text_mask = torch.ones(batch, 4, dtype=torch.bool)
    h = module.text_factors(text, text_mask)
    state, gate, proposal = module.compose(z, h)
    assert state.shape == (batch, factors, hidden)
    assert gate.shape == (batch, factors) and gate.min() >= 0 and gate.max() <= 1
    assert proposal.shape == (batch, factors, hidden)

    # With the gate driven to zero the composed state must be the reference's own factors.
    with torch.no_grad():
        module.gate.bias.fill_(-30.0)
    closed, closed_gate, _ = module.compose(z, h)
    assert closed_gate.max() < 1e-5, closed_gate.max()
    assert torch.allclose(closed, z, atol=1e-5), "g=0 must reproduce the reference factors"
    with torch.no_grad():
        module.gate.bias.zero_()

    candidates = F.normalize(torch.randn(6, factors, hidden), dim=-1)
    scores = module.score(state, candidates)
    assert scores.shape == (batch, 6), scores.shape
    assert scores.abs().max() <= 1.0 + 1e-4, "per-factor cosine average must stay within [-1,1]"

    # Identical candidate factors must score 1 for a query whose state equals them.
    same = module.score(z, z)
    assert (same.diagonal() - 1).abs().max() < 1e-4, same.diagonal()

    module.zero_grad()
    scores.sum().backward()
    assert module.image_query.grad is not None and module.image_query.grad.abs().sum() > 0
    assert module.gate.weight.grad is not None and module.gate.weight.grad.abs().sum() > 0
    print(f"factor composer ok: {module.count():,} trainable parameters")

    decoder = FactorDecoder(hidden=hidden, factors=factors, bins=49, width=4)
    # Detached input: the composer graph was already freed by the check above, and the decoder's own
    # gradient is what this check is about.
    predicted = decoder(state.detach())
    assert predicted.shape == (batch, 49, hidden), predicted.shape
    loss = 1 - F.cosine_similarity(predicted, torch.randn_like(predicted), dim=-1).mean()
    loss.backward()
    assert decoder.grid.grad is not None and decoder.grid.grad.abs().sum() > 0
    print("factor decoder ok")


def check_ema():
    from cir2.train import ema_update

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.live = torch.nn.Parameter(torch.zeros(3))
            self.frozen = torch.nn.Parameter(torch.ones(2))

    online, target = Tiny(), Tiny()
    target.load_state_dict(online.state_dict())
    target.frozen.requires_grad_(False)
    target.live.requires_grad_(False)
    online.live.requires_grad_(True)
    online.frozen.requires_grad_(False)
    with torch.no_grad():
        online.live.fill_(1.0)
    ema_update(online, target, 0.9)
    # Only the trainable tensor moves, and it moves by exactly (1 - decay) of the gap.
    assert torch.allclose(target.live, torch.full((3,), 0.1), atol=1e-6), target.live
    assert torch.allclose(target.frozen, torch.ones(2)), "frozen tensor must not be touched"
    try:
        ema_update(online, target, 1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("decay of 1 must be rejected")
    print("ema update ok: only trainable tensors move, frozen base untouched")


def check_pool_bins():
    from cir2.terms import pool_to_bins

    torch.manual_seed(0)
    tokens = torch.randn(2, 70, 4)
    mask = torch.ones(2, 70, dtype=torch.bool)
    mask[0, 60:] = False           # different valid lengths must not leak
    mask[1, 49:] = False
    bins = pool_to_bins(tokens, mask, 49)
    assert bins.shape == (2, 49, 4), bins.shape
    # Every bin must be a mean of real tokens, so it must lie inside the token range.
    assert bins.min() >= tokens.min() - 1e-6 and bins.max() <= tokens.max() + 1e-6
    perturbed = tokens.clone()
    perturbed[0, 60:] = 1e3
    assert torch.allclose(pool_to_bins(perturbed, mask, 49), bins, atol=1e-5), \
        "padding must not reach any bin"
    # A narrow image can carry fewer tokens than bins; those rows must still produce `bins` cells.
    short = torch.randn(1, 12, 4)
    short_mask = torch.ones(1, 12, dtype=torch.bool)
    short_mask[0, 8:] = False
    assert pool_to_bins(short, short_mask, 16).shape == (1, 16, 4), "short rows must be resampled"
    print("pool_to_bins ok: fixed bins, padding never leaks, short rows resampled")


if __name__ == "__main__":
    check_chunks()
    check_queue_growth()
    check_queue_oversized()
    check_detach()
    check_contrastive()
    check_false_negative_note()
    check_factors()
    check_ema()
    check_pool_bins()
    print("all checks passed")
