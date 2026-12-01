"""Full-batch CIR objective and optional two-pass encoder gradient caching.

Gradient-cache and DDP replay follow https://github.com/luyug/GradCache .
"""

from contextlib import nullcontext

import torch
from torch.distributed.nn.functional import all_gather


def contrastive_loss(query, target, ids, rank, world, temperature):
    """Local query rows against the global target batch, with gradients across GPUs.

    Follows OpenCLIP's local-loss, gather-with-grad pattern:
    https://github.com/mlfoundations/open_clip/blob/main/src/open_clip/loss.py
    Repeated target IDs share an image's probability mass across all GPUs.
    """
    gallery = torch.cat(all_gather(target.contiguous())) if world > 1 else target
    unique, inverse, counts = torch.unique(ids, return_inverse=True, return_counts=True)
    if len(unique) < 2:
        raise ValueError("InfoNCE needs at least two distinct target images per global batch.")
    scores = (query.float() @ gallery.float().T) / temperature - counts[inverse].float().log()
    local_ids = ids.chunk(world)[rank]
    positives = local_ids[:, None].eq(ids[None, :])
    return (scores.logsumexp(1) - scores.masked_fill(~positives, -torch.inf).logsumexp(1)).mean()


def cached_backward(network, references, edits, targets, ids, rank, world,
                    temperature, align_weight, microbatch, diagnostics=False):
    """Accumulate one optimizer batch of gradients; return detached local mean metrics."""
    count = len(references)
    if (microbatch < 1 or not count or len(edits) != count or len(targets) != count
            or ids.numel() != count * world):
        raise ValueError("Expected aligned per-rank inputs, global target IDs and a positive microbatch.")
    chunks = [slice(start, min(start + microbatch, count)) for start in range(0, count, microbatch)]
    module = network.module if world > 1 else network
    cuda_devices = [ids.device] if ids.is_cuda else []

    # Keep only pooled representations across chunks. Training mode and preprocessing
    # are identical on both passes. The detached target-side auxiliary has no RNG.
    rng_states, queries, gallery = [], [], []
    with torch.no_grad():
        for s in chunks:
            rng_states.append((torch.get_rng_state(), torch.cuda.get_rng_state(ids.device) if cuda_devices else None))
            queries.append(module.encode_query(references[s], edits[s]))
            gallery.append(module.encode_gallery(targets[s]))
    query = torch.cat(queries).detach().requires_grad_()
    target = torch.cat(gallery).detach().requires_grad_()
    retrieval = contrastive_loss(query, target, ids, rank, world, temperature)
    # all_gather backward sums contributions from all query ranks to local targets.
    query_grad, target_grad = torch.autograd.grad(retrieval, (query, target))
    retrieval = retrieval.detach()
    visual_mean = retrieval.new_zeros(())
    extras = {}

    for s, (cpu_rng, cuda_rng) in zip(chunks, rng_states):
        fraction = (s.stop - s.start) / count
        sync = network.no_sync() if world > 1 and s.stop < count else nullcontext()
        with sync:
            with torch.random.fork_rng(devices=cuda_devices):
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, ids.device)
                output = network(references[s], edits[s], targets[s], diagnostics=diagnostics)
            q, t, visual = output[:3]
            # The cached derivatives already include the full local query mean.
            # Only the per-pair auxiliary mean needs the chunk's sample fraction.
            surrogate = (q * query_grad[s]).sum() + (t * target_grad[s]).sum()
            (surrogate + align_weight * fraction * visual).backward()
        visual_mean += fraction * visual.detach()
        if diagnostics:
            for key, value in output[3].items():
                extras[key] = extras.get(key, 0.0) + fraction * value.detach()

    return {"loss": retrieval + align_weight * visual_mean, "InfoNCE": retrieval,
            "visual": visual_mean, **extras}
