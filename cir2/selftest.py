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


if __name__ == "__main__":
    check_chunks()
    check_queue_growth()
    check_queue_oversized()
    check_detach()
    check_contrastive()
    check_false_negative_note()
    print("all checks passed")
