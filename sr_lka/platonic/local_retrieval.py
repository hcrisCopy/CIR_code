"""Score candidates by word-to-patch evidence instead of one pooled vector.

Every previous patch-level attempt in this project read the 196 visual tokens and then
collapsed them into a single vector before retrieval: a learned part weight, an
attention pool, a distilled part distribution. The spatial resolution was discarded in
that collapse, not in the input, which is why the measurements kept showing that
shuffling the DINO correspondence helped as much as keeping it.

This module keeps the patches. For each instruction word it finds the best matching
location inside a candidate image and aggregates those per-word evidences with a soft
maximum. The score is therefore a conjunction over words and an existential over
locations, matching the structure of a composed query: every requested attribute must
be found somewhere, and no single location has to carry all of them.

Two measurements decide whether the idea is worth anything:

1. Does the local score, used alone, beat the pooled baseline on the attributes that
   are genuinely local (FashionIQ's "slightly longer sleeves", "more floral")?
2. Does it add information the pooled score does not have? The oracle over both arms
   answers this directly and is the only quantity that can clear the COMBINER line,
   because the pooled arms are already at their ceiling.

A word-position shuffle is scored alongside, because the project has repeatedly found
that a rearrangement control reproduces the gain. If shuffling does as well as the real
alignment, the score is measuring how much evidence exists rather than where it is.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from data import load_split
from metrics import rank_query, summarize
from runtime import distributed, write_json
from sr_lka.features import load_tensor



TEMPERATURES = (0.05, 0.08, 0.2, 0.5, 1.0)
MIXES = (0.2, 0.5, 1.0, 2.0)
ARMS = (tuple(f"local{int(t * 100):02d}" for t in TEMPERATURES)
        + ("local_swap", "pooled") + tuple(f"mix{int(m * 10)}" for m in MIXES))
# A soft maximum needs a finite temperature; 1.0 is deliberately too flat to be a
# maximum and therefore reports how much of the score is just "average similarity".
DECADES = 4


def load_words(root, dataset, split, keys):
    """Unit-norm instruction word vectors, padded per query with an explicit mask."""
    directory = root / dataset / "main/cache/math-edit-tokens/layer-28" / split
    files = sorted(directory.glob("*.pt"))
    if not files:
        raise FileNotFoundError(f"No word cache under {directory}")
    merged = {"ids": [], "tokens": [], "offsets": [0]}
    for path in files:
        part = torch.load(path, weights_only=True, map_location="cpu")
        merged["ids"].extend(part["ids"])
        merged["tokens"].append(part["tokens"])
        merged["offsets"].extend((part["offsets"][1:] + merged["offsets"][-1]).tolist())
    data = {"ids": merged["ids"], "tokens": torch.cat(merged["tokens"]),
            "offsets": torch.tensor(merged["offsets"])}
    if len(data["offsets"]) != len(data["ids"]) + 1:
        raise ValueError("Word offsets do not describe one span per query")
    position = {name: i for i, name in enumerate(data["ids"])}
    missing = [k for k in keys if k not in position]
    if missing:
        raise KeyError(f"{len(missing)} queries have no cached instruction words, first: {missing[0]}")
    lengths = [int(data["offsets"][position[k] + 1] - data["offsets"][position[k]]) for k in keys]
    width = max(lengths)
    dim = data["tokens"].size(1)
    words = torch.zeros(len(keys), width, dim)
    mask = torch.zeros(len(keys), width, dtype=torch.bool)
    for row, key in enumerate(keys):
        start, end = int(data["offsets"][position[key]]), int(data["offsets"][position[key] + 1])
        words[row, :end - start] = data["tokens"][start:end].float()
        mask[row, :end - start] = True
    return torch.nn.functional.normalize(words, dim=-1), mask


def load_patch_table(root, dataset, split, names, layer):
    """Gather every cached visual token, ordered as the gallery, with image boundaries."""
    import json
    directory = root / "_checks" / "platonic_val_patches" / dataset / split
    config_path = directory / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"No validation patch cache under {directory}; "
                                f"run sr_lka.platonic.val_patches first")
    config = json.load(open(config_path))
    order = {n: i for i, n in enumerate(config["images"])}
    missing = [n for n in names if n not in order]
    if missing:
        raise KeyError(f"{len(missing)} gallery images are outside the patch cache, "
                       f"first: {missing[0]}")
    path = directory / ("final.pt" if layer == "final" else f"layer-{layer}.pt")
    tiles = load_tensor(path)
    lengths = load_tensor(directory / "lengths.pt")
    bounds = torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0)))
    picks = [order[n] for n in names]
    pieces = [tiles[int(bounds[i]):int(bounds[i + 1])] for i in picks]
    counts = [int(lengths[i]) for i in picks]
    if sum(counts) != sum(p.size(0) for p in pieces):
        raise ValueError("Patch spans do not match the recorded per-image lengths")
    return torch.cat(pieces), counts


def segment_soft_max(sims, boundaries, temperature):
    """Per-image soft maximum of word-to-patch similarities.

    sims: (T, P) similarities of T words against P patches of the whole gallery.
    boundaries: (N+1,) cumulative patch counts, so patch p of image i lies in
    [boundaries[i], boundaries[i+1]).
    Returns (T, N): for every word, tau * log(mean_k exp(sim/tau) - 0) over the image's
    patches, which is the log-sum-exp normalised by the patch count so that images with
    more patches are not favoured.
    """
    counts = boundaries[1:] - boundaries[:-1]
    images = len(counts)
    segments = torch.repeat_interleave(
        torch.arange(images, device=sims.device), counts)
    index = segments.unsqueeze(0).expand(sims.size(0), -1)
    scaled = sims / temperature
    peak = torch.full((sims.size(0), images), torch.finfo(sims.dtype).min,
                      device=sims.device, dtype=sims.dtype)
    peak = peak.scatter_reduce(1, index, scaled, reduce="amax", include_self=True)
    shift = scaled - peak.gather(1, index)
    total = torch.zeros_like(peak).scatter_add(1, index, shift.exp())
    return temperature * (peak + total.log() - counts.log())


def read_baseline(root, dataset, split, keys):
    """Per-query ranks of the current pooled pipeline, read from its own records.

    Both the global rank and, for CIRR, the same-reference rank are returned: the oracle
    is an upper bound over two evidence types, so it takes the better rank of the two on
    each metric separately. That combination is not produced by a single ranking and is
    reported as a bound, not as a runnable method.
    """
    import glob
    import json
    files = sorted(glob.glob(str(root / "_checks/platonic_short_readout" / dataset / split
                               / "rankings" / "*.json")))
    if not files:
        raise FileNotFoundError(f"No pooled ranking records for {dataset}")
    global_ranks, subset_ranks = {}, {}
    for path in files:
        part = json.load(open(path))
        for row in part["new"]:
            global_ranks[row["key"]] = int(row["global_rank"])
            if "subset_rank" in row:
                subset_ranks[row["key"]] = int(row["subset_rank"])
    missing = [k for k in keys if k not in global_ranks]
    if missing:
        raise KeyError(f"{len(missing)} queries missing pooled ranks, first: {missing[0]}")
    return global_ranks, subset_ranks


def run(args, device, rank):
    bench = load_split(args.data_root, args.dataset, args.split)
    if args.limit:
        # Debug-sized runs keep every category instead of truncating the gallery, so the
        # macro average still reflects all three FashionIQ categories.
        keep = []
        seen = {}
        for i, query in enumerate(bench.queries):
            want = args.limit if args.dataset == "cirr" else max(args.limit // 3, 1)
            if seen.get(query.category, 0) < want:
                seen[query.category] = seen.get(query.category, 0) + 1
                keep.append(i)
        bench.queries = [bench.queries[i] for i in keep]
    keys = [q.key for q in bench.queries]
    words, mask = load_words(args.runs, args.dataset, args.split, keys)
    words, mask = words.to(device), mask.to(device)
    baseline, base_subset = read_baseline(args.runs, args.dataset, args.split, keys)
    rows = {arm: [None] * len(bench.queries) for arm in ARMS}
    by_key = {q.key: i for i, q in enumerate(bench.queries)}
    counts = {c: len(v) for c, v in bench.galleries.items()}
    total = sum(counts.values())

    for category, names in bench.galleries.items():
        local = [i for i, q in enumerate(bench.queries) if q.category == category]
        if not local:
            continue
        index = {n: i for i, n in enumerate(names)}
        patches, patch_counts = load_patch_table(args.runs, args.dataset, args.split, names, args.layer)
        patches = torch.nn.functional.normalize(patches.float(), dim=-1).to(device)
        boundaries = torch.tensor([0] + list(np.cumsum(patch_counts)), device=device)
        sequence = torch.tensor(local, device=device)
        pooled = torch.zeros(len(names), patches.size(1), device=device)
        for i, n in enumerate(names):
            pooled[i] = patches[boundaries[i]:boundaries[i + 1]].mean(0)
        pooled = torch.nn.functional.normalize(pooled, dim=-1)

        with torch.no_grad():
            for start in tqdm(range(0, len(local), args.batch_size),
                              desc=f"{args.dataset} {category}", leave=False):
                chunk = sequence[start:start + args.batch_size]
                batch = torch.zeros(len(chunk), words.size(1), words.size(2), device=device)
                live = torch.zeros(len(chunk), words.size(1), dtype=torch.bool, device=device)
                batch[:] = words[chunk]
                live[:] = mask[chunk]
                flat = batch[live].to(device)
                if flat.size(0) != int(live.sum()):
                    raise ValueError("Masked word gather diverged")
                sims = flat @ patches.T
                owner = torch.arange(len(chunk), device=device).repeat_interleave(live.sum(1))
                views = {}
                for t in TEMPERATURES:
                    soft = segment_soft_max(sims, boundaries, t)
                    views[f"local{int(t * 100):02d}"] = _reduce(soft, owner, len(chunk))
                # Rotating the word order inside one query is not a control here: the score
                # averages over words, so any permutation of them leaves it unchanged. The
                # control has to break the pairing between a query and its own words, so the
                # words of the next query in the batch are used against this one's gallery.
                swapped = torch.roll(batch, shifts=1, dims=0)
                swap_sims = swapped[live] @ patches.T
                soft = segment_soft_max(swap_sims, boundaries, TEMPERATURES[1])
                views["local_swap"] = _reduce(soft, owner, len(chunk))
                # The padded rows are exact zeros, so an unweighted mean would shrink every
                # query by its word count and make the pooled arm incomparable.
                center = ((batch * live.unsqueeze(-1)).sum(1)
                          / live.sum(1, keepdim=True).clamp_min(1))
                content = (pooled @ torch.nn.functional.normalize(center, dim=-1).T).T
                views["pooled"] = content
                # The local score answers "is every requested attribute present somewhere",
                # the content score answers "is this the same item". They live on different
                # scales across queries, so each is centred against its own candidate set
                # before the mix; a single global weight cannot serve 6,000 queries.
                local = views[f"local{int(TEMPERATURES[1] * 100):02d}"]
                zc = (content - content.mean(1, keepdim=True)) / content.std(1, keepdim=True).clamp_min(1e-6)
                zl = (local - local.mean(1, keepdim=True)) / local.std(1, keepdim=True).clamp_min(1e-6)
                for lam in MIXES:
                    views[f"mix{int(lam * 10)}"] = zc + lam * zl
                for arm, scores in views.items():
                    if tuple(scores.shape) != (len(chunk), len(names)):
                        raise ValueError(f"Arm {arm} produced {tuple(scores.shape)}, "
                                         f"expected {(len(chunk), len(names))}")
                    for j, position in enumerate(chunk.tolist()):
                        query = bench.queries[position]
                        rows[arm][position] = rank_query(query, names, scores[j], index)

    report = {}
    for arm in ARMS:
        if any(r is None for r in rows[arm]):
            raise ValueError(f"Arm {arm} is incomplete")
        report[arm] = summarize(args.dataset, rows[arm])["metrics"]
        print(args.dataset, arm, report[arm], flush=True)

    # The oracle is what the two evidence types can do together; it is the only number
    # that can clear the target line, because the pooled arms are at their ceiling.
    oracle_rows = []
    for i, query in enumerate(bench.queries):
        local_rank = rows["local08"][i]["global_rank"]
        low = min(local_rank, baseline[query.key])
        # The subset rank belongs to one evidence type only; mixing global ranks from two
        # sources while reusing one source's subset rank would report a number no single
        # ranking produced, so the oracle is reported on the global metrics alone.
        record = {"key": query.key, "category": query.category,
                  "global_rank": low, "global_top1": int(low == 1)}
        local_subset = rows["local08"][i].get("subset_rank")
        if local_subset is not None and query.key in base_subset:
            record["subset_rank"] = min(local_subset, base_subset[query.key])
        oracle_rows.append(record)
    report["oracle_pooled_local"] = summarize(args.dataset, oracle_rows)["metrics"]
    print(args.dataset, "oracle_pooled_local", report["oracle_pooled_local"], flush=True)

    for arm in ("local08", "pooled"):
        wins = sum(1 for i, q in enumerate(bench.queries)
                   if rows[arm][i]["global_rank"] < baseline[q.key])
        losses = sum(1 for i, q in enumerate(bench.queries)
                     if rows[arm][i]["global_rank"] > baseline[q.key])
        print(args.dataset, arm, f"vs pooled: wins={wins} losses={losses}", flush=True)
        report[arm]["wins"] = wins
        report[arm]["losses"] = losses

    destination = args.runs / "_checks" / "platonic_local_retrieval" / args.dataset
    destination.mkdir(parents=True, exist_ok=True)
    # Per-query records are kept so a rank-level fusion can be scanned offline; the
    # metrics alone cannot tell whether the two evidence types complement or overlap.
    write_json(destination / "rankings.json", {arm: rows[arm] for arm in ARMS})
    write_json(destination / "summary.json", dict(
        dataset=args.dataset, split=args.split, queries=len(bench.queries),
        layer=args.layer, temperatures=list(TEMPERATURES), metrics=report))
    print("written", destination / "summary.json", flush=True)


def _reduce(soft, owner, count):
    """Average the per-word evidences of each query, ignoring nothing: every word counts."""
    out = torch.zeros(count, soft.size(1), device=soft.device)
    out.index_add_(0, owner, soft)
    words_per_query = torch.zeros(count, device=soft.device).index_add_(
        0, owner, torch.ones_like(owner, dtype=soft.dtype))
    return out / words_per_query.unsqueeze(1).clamp_min(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--layer", default="final",
                        help="final for the last block, or an integer block index")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0,
                        help="Debug only: number of queries to score, 0 keeps the full split")
    args = parser.parse_args()
    with distributed() as (rank, world, device):
        if rank == 0 and world == 1:
            run(args, device, rank)


if __name__ == "__main__":
    main()
