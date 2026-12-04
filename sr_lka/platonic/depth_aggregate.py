"""Combine the three depths before the position maximum instead of after it.

The single-depth local score is a free energy: for one instruction word it takes a soft
maximum over the candidate's patches, and the retrieval score then averages that over
words. Each depth produces its own free energy. How the three are allowed to combine is
a modelling choice that the previous runs never tested:

  mean: average the word-to-patch similarities across depths, then one soft maximum.
        This is an AND over depth: a location scores well only if it is the right
        location at every depth.
  max:  take the position-wise maximum across depths, then one soft maximum. This is an
        OR over depth: a location scores well if any depth recognises it.

Neither is a sum of per-depth retrieval scores, which the project has already rejected.
The soft maximum is convex in its input, so the order of the two reductions matters:
averaging before the maximum keeps the score an energy over one field, while averaging
after it turns three calibrated numbers into a vote. The single-depth arms are
recomputed in the same run so that the whole table shares one word cache and one patch
cache, and the gallery is scanned in blocks so that three depths fit in memory at once.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from metrics import rank_query, summarize
from runtime import distributed, write_json
from sr_lka.features import load_tensor
from sr_lka.platonic.local_retrieval import (TEMPERATURES, _reduce, load_words, read_baseline,
                                             segment_soft_max)


GALLERY_BLOCK = 512


def arms(layers):
    """Arm names, grouped by the reduction they apply across depth."""
    return ([f"depth{layer}" for layer in layers]
            + [f"mean{int(t * 100):02d}" for t in TEMPERATURES]
            + [f"max{int(t * 100):02d}" for t in TEMPERATURES]
            + ["pooled"])


def open_fields(runs, dataset, split, names, layer):
    """Row offsets of each gallery image inside the cached patch table, in gallery order."""
    import json
    directory = runs / "_checks" / "platonic_val_patches" / dataset / split
    config = json.load(open(directory / "config.json", encoding="utf-8"))
    order = {name: i for i, name in enumerate(config["images"])}
    missing = [name for name in names if name not in order]
    if missing:
        raise KeyError(f"{len(missing)} gallery images are outside the patch cache, "
                       f"first: {missing[0]}")
    lengths = load_tensor(directory / "lengths.pt")
    bounds = torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0)))
    picks = torch.tensor([order[name] for name in names], dtype=torch.long)
    tiles = load_tensor(directory / ("final.pt" if layer == "final" else f"layer-{layer}.pt"))
    return tiles, bounds[picks], (bounds[picks + 1] - bounds[picks])


def gather(tiles, starts, lengths):
    """One block of images as a flat (patch, dim) matrix with its own boundaries."""
    pieces = [tiles[int(a):int(a + n)] for a, n in zip(starts.tolist(), lengths.tolist())]
    return torch.cat(pieces), torch.tensor([0] + list(np.cumsum(lengths.tolist())), dtype=torch.long)


def token_mean(flat, boundaries):
    """Per-image mean token, normalised, used by the pooled reference arm."""
    out = torch.zeros(len(boundaries) - 1, flat.size(1), device=flat.device)
    out.index_add_(0, torch.repeat_interleave(
        torch.arange(len(boundaries) - 1, device=flat.device), boundaries[1:] - boundaries[:-1]), flat)
    out /= (boundaries[1:] - boundaries[:-1]).unsqueeze(1)
    return F.normalize(out, dim=-1)


def run(args, device):
    bench = load_split(args.data_root, args.dataset, args.split)
    if args.limit:
        keep, seen = [], {}
        for i, query in enumerate(bench.queries):
            want = args.limit if args.dataset == "cirr" else max(args.limit // 3, 1)
            if seen.get(query.category, 0) < want:
                seen[query.category] = seen.get(query.category, 0) + 1
                keep.append(i)
        bench.queries = [bench.queries[i] for i in keep]
    keys = [q.key for q in bench.queries]
    words, mask = load_words(args.runs, args.dataset, args.split, keys)
    words, mask = words.to(device), mask.to(device)
    baseline, _ = read_baseline(args.runs, args.dataset, args.split, keys)
    layers = [str(layer) for layer in args.layers]
    names_arms = arms(layers)
    scores = {arm: torch.zeros(len(bench.queries), sum(len(v) for v in bench.galleries.values()),
                               device=device) for arm in names_arms}
    temperature = TEMPERATURES[1]
    offset = 0

    for category, names in bench.galleries.items():
        local = [i for i, q in enumerate(bench.queries) if q.category == category]
        if not local:
            continue
        index = {n: i for i, n in enumerate(names)}
        tables = {layer: open_fields(args.runs, args.dataset, args.split, names, layer)
                  for layer in layers}
        sequence = torch.tensor(local, device=device)
        for block in range(0, len(names), GALLERY_BLOCK):
            stop = min(block + GALLERY_BLOCK, len(names))
            fields, counts = {}, None
            for layer in layers:
                flat, boundaries = gather(tables[layer][0], tables[layer][1][block:stop],
                                          tables[layer][2][block:stop])
                if counts is not None and not torch.equal(boundaries, counts):
                    raise ValueError(f"Layer {layer} has a different patch count per image")
                counts = boundaries
                # CIRR stores about 500 tokens per image, so the block is copied to the
                # device in half precision and widened there instead of on the host.
                fields[layer] = F.normalize(flat.to(device, non_blocking=True).float(), dim=-1)
                del flat
            boundaries = counts.to(device)
            pooled = token_mean(fields[layers[-1]], boundaries.to(fields[layers[-1]].device))
            with torch.no_grad():
                for start in tqdm(range(0, len(local), args.batch_size),
                                  desc=f"{args.dataset} {category} [{block}:{stop}]", leave=False):
                    chunk = sequence[start:start + args.batch_size]
                    live = mask[chunk]
                    evidence = {layer: words[chunk][live] @ fields[layer].T for layer in layers}
                    mean_field = torch.stack(list(evidence.values())).mean(0)
                    max_field = torch.stack(list(evidence.values())).amax(0)
                    owner = torch.arange(len(chunk), device=device).repeat_interleave(live.sum(1))
                    views = {}
                    for layer in layers:
                        views[f"depth{layer}"] = _reduce(
                            segment_soft_max(evidence[layer], boundaries, temperature),
                            owner, len(chunk))
                    del evidence
                    for t in TEMPERATURES:
                        views[f"mean{int(t * 100):02d}"] = _reduce(
                            segment_soft_max(mean_field, boundaries, t), owner, len(chunk))
                        views[f"max{int(t * 100):02d}"] = _reduce(
                            segment_soft_max(max_field, boundaries, t), owner, len(chunk))
                    centre = words[chunk].masked_fill(~live[..., None], 0).sum(1)
                    centre = centre / live.sum(1, keepdim=True).clamp_min(1)
                    views["pooled"] = (pooled @ F.normalize(centre, dim=-1).T).T
                    for arm, values in views.items():
                        if tuple(values.shape) != (len(chunk), stop - block):
                            raise ValueError(f"Arm {arm} produced {tuple(values.shape)}")
                        scores[arm][chunk, offset + block:offset + stop] = values
        offset += len(names)
        del tables

    rows = {arm: [None] * len(bench.queries) for arm in names_arms}
    cursor = 0
    for category, names in bench.galleries.items():
        index = {n: i for i, n in enumerate(names)}
        for position in [i for i, q in enumerate(bench.queries) if q.category == category]:
            for arm in names_arms:
                rows[arm][position] = rank_query(
                    bench.queries[position], names,
                    scores[arm][position, cursor:cursor + len(names)], index)
        cursor += len(names)

    report = {}
    for arm in names_arms:
        if any(row is None for row in rows[arm]):
            raise ValueError(f"Arm {arm} is incomplete")
        report[arm] = summarize(args.dataset, rows[arm])["metrics"]
        wins = sum(1 for i, q in enumerate(bench.queries)
                   if rows[arm][i]["global_rank"] < baseline[q.key])
        report[arm]["wins"] = wins
        print(args.dataset, arm, report[arm], flush=True)

    destination = args.runs / "_checks" / "platonic_depth_aggregate" / args.dataset
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "rankings.json", {arm: rows[arm] for arm in names_arms})
    write_json(destination / "summary.json", dict(
        dataset=args.dataset, split=args.split, queries=len(bench.queries), layers=layers,
        temperatures=list(TEMPERATURES), block=GALLERY_BLOCK, metrics=report))
    print("written", destination / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--layers", default=["7", "14", "final"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    with distributed() as (rank, world, device):
        if rank == 0 and world == 1:
            run(args, device)


if __name__ == "__main__":
    main()
