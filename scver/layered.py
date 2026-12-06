"""Read the released short readout as one inner product, then change that readout.

The published archive only stored the rank of each target, never the candidate scores, so nothing
could be reranked on top of it.  `short_inference --export` now dumps the query-side vectors and
the candidate-side matrices of the released readout.  With them the whole score becomes

    s(c) = <concat[(1-w) nq, w qt, alpha*w dq], concat[n_c, t_c, x_c]>

i.e. a single inner product in a concatenated space.  That is the only reason the zero-parameter
orthogonal readout is well defined here: subtracting the reference direction from the query is a
projection in exactly the space the score lives in.

Stages
    check   rebuild the released ranking from the export and require exact parity
    orth    swap the subset (same-reference) ranking for the orthogonal query, gallery part kept
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from data import load_split
from gallery_cache import shards
from metrics import rank_query, summarize
from runtime import read_json


RUN = "sr_lka_short_readout"
CUTOFFS = (1, 2, 5, 10, 50, 100)


def as_numpy(value):
    """save_tensor promotes arrays to tensors, so accept either here."""
    if hasattr(value, "detach"):
        return value.detach().to(torch.float32).cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def load_raw(path):
    """Own exports only: they hold NumPy arrays, which weights_only=True refuses by design."""
    return torch.load(path, map_location="cpu", weights_only=False)


def export_root(runs, dataset):
    return runs / "scver" / "parent_export" / dataset


def load_gallery(root):
    """Per-category candidate matrices of the released readout: native part and task part."""
    tables = {}
    for path in sorted((root / "gallery").glob("*.pt")):
        part = load_raw(path)
        tables[path.stem] = (list(part["names"]), as_numpy(part["n"]), as_numpy(part["t"]))
    if not tables:
        raise FileNotFoundError(f"No exported gallery matrices under {root / 'gallery'}")
    return tables


def load_queries(root):
    """Concatenate the exported query shards in the original query order."""
    paths = sorted((root / "queries").glob("*.pt"))
    if not paths:
        raise FileNotFoundError(f"No exported query shards under {root / 'queries'}")
    pieces = [load_raw(path) for path in paths]
    keys = [key for part in pieces for key in part["ids"]]
    stack = {}
    for field in ("nq", "qt", "dq", "short"):
        stack[field] = np.concatenate([as_numpy(part[field]) for part in pieces])
    mix = pieces[0]["mix"]
    for part in pieces[1:]:
        if part["mix"] != mix:
            raise ValueError("Exported query shards disagree about the parent mixture")
    return keys, stack, mix


def candidate_space(native, task, width):
    """[n_c, t_c, x_c]: the three blocks the released score multiplies with the query blocks."""
    if native.shape[0] != task.shape[0]:
        raise ValueError("Native and task gallery matrices disagree about the gallery size")
    if task.shape[1] < width:
        raise ValueError(f"Task gallery has only {task.shape[1]} columns, needs {width}")
    return np.concatenate((native, task, task[:, :width]), axis=1)


def query_space(nq, qt, dq, task_weight, short_fraction, width):
    """The matching query blocks, weighted exactly as the released scoring code does."""
    if dq.shape[1] != width:
        raise ValueError(f"Short correction is {dq.shape[1]} wide, gallery image block is {width}")
    if qt.shape[1] < width:
        raise ValueError("Task query vector is narrower than the gallery image block")
    return np.concatenate(((1.0 - task_weight) * nq,
                           task_weight * qt,
                           (short_fraction * task_weight) * dq), axis=1)


def scores_for(query_vector, candidates):
    values = query_vector @ candidates.T
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Non-finite reconstructed scores")
    return values


def block_slices(widths):
    """The three blocks of the concatenated space, in the order the query and gallery share."""
    edges = [0]
    for width in widths:
        edges.append(edges[-1] + width)
    return [(edges[i], edges[i + 1]) for i in range(len(widths))]


def remove_reference(vector, reference, beta, spans):
    """Match the reference direction inside one or several blocks; the rest of the query is kept."""
    out = np.array(vector, dtype=np.float32, copy=True)
    for start, stop in spans:
        piece = reference[start:stop]
        norm = float(piece @ piece)
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError("Degenerate reference block")
        out[start:stop] = out[start:stop] - (beta * float(vector[start:stop] @ piece) / norm) * piece
    return out


def cheap_subset_rank(query, vector, candidates, index):
    """Group rank from the sibling scores only; enough to compare removal strengths."""
    target = float(vector @ candidates[index[query.target]])
    group = [index[name] for name in query.group if name != query.reference]
    return 1 + int((candidates[group] @ vector > target).sum())


def subset_rank(query, scores, index):
    """Rank of the target inside its own reference group, matching COMBINER's convention."""
    target = scores[index[query.target]]
    group = [index[name] for name in query.group if name != query.reference]
    return 1 + int((scores[group] > target).sum())


def recall(records, dataset):
    metrics = {}
    for k in CUTOFFS:
        if all("global_rank" in r for r in records):
            metrics[f"R@{k}"] = 100.0 * sum(r["global_rank"] <= k for r in records) / len(records)
    if dataset == "cirr":
        for k in (1, 2, 3):
            metrics[f"Rs@{k}"] = 100.0 * sum(r["subset_rank"] <= k for r in records) / len(records)
        metrics["mean(R@5,Rs@1)"] = 0.5 * (metrics["R@5"] + metrics["Rs@1"])
    else:
        metrics["mean(R@10,R@50)"] = 0.5 * (metrics["R@10"] + metrics["R@50"])
    return metrics


def reconstruct(args, bench, keys, stack, mix, tables):
    """One pass over the gallery producing the released score vector for every query."""
    if keys != [q.key for q in bench.queries]:
        raise ValueError("Exported query order differs from the benchmark split")
    width = 2048
    by_category = {}
    for category, (names, native, task) in tables.items():
        by_category[category] = (names, candidate_space(native, task, width),
                                 {name: i for i, name in enumerate(names)})
    query_vectors = query_space(stack["nq"], stack["qt"], stack["dq"],
                                mix["task_weight"], mix["short_fraction"], width)
    return by_category, query_vectors


def stage_check(args, bench, by_category, query_vectors):
    archive = args.runs / args.dataset / RUN / "eval/short_readout" / args.split / "all"
    records = []
    mismatched = []
    for row, query in enumerate(bench.queries):
        names, candidates, index = by_category[query.category]
        scores = scores_for(query_vectors[row], candidates)
        record = rank_query(query, names, scores, index)
        records.append(record)
    for path in sorted((archive / "rankings").glob("*.json")):
        stored = read_json(path)
        start = int(path.stem.split("-")[0])
        for offset, expected in enumerate(stored):
            got = records[start + offset]
            if any(got.get(field) != expected.get(field) for field in ("key", "global_rank", "subset_rank")):
                mismatched.append((expected["key"], expected.get("global_rank"), got.get("global_rank")))
    if mismatched:
        raise ValueError(f"{len(mismatched)} of {len(records)} released rankings are not reproduced, "
                         f"first {mismatched[0]}")
    measured = recall(records, args.dataset)
    reference = read_json(archive / "complete.json")["metrics"]
    for name, value in reference.items():
        if abs(measured[name] - value) > 1e-9:
            raise ValueError(f"{name}: rebuilt {measured[name]:.4f} != released {value:.4f}")
    print("released readout reproduced exactly:", {k: round(v, 2) for k, v in measured.items()})
    return records


def stage_decontam(args, bench, by_category, query_vectors, stack, baseline, task_width, gamma,
                   space):
    """s - gamma * <nq, n_ref> * <x_c, x_ref>: the per-query identity term the diagnostics found.

    This one moves the global ranking, so it is the only remaining zero-training lever on R@1.
    """
    native_width = stack["nq"].shape[1]
    records = []
    for row, query in enumerate(bench.queries):
        names, candidates, index = by_category[query.category]
        native = candidates[:, :native_width]
        block = native[:, :2048] if space == "native" else candidates[:, -2048:]
        reference = index[query.reference]
        weight = float(stack["nq"][row] @ native[reference])
        scores = scores_for(query_vectors[row], candidates) - gamma * weight * (block @ block[reference])
        records.append(rank_query(query, names, scores, index))
    measured = recall(records, args.dataset)
    before = recall(baseline, args.dataset)
    print(f"decontam gamma={gamma:g} space={space}:")
    for name in ("R@1", "R@5", "R@10", "R@50", "Rs@1", "mean(R@5,Rs@1)"):
        if name in measured:
            print(f"  {name:<18} {before[name]:7.2f} -> {measured[name]:7.2f}  "
                  f"({measured[name] - before[name]:+.2f})")
    return records


def stage_orth(args, bench, by_category, query_vectors, baseline, task_width):
    """Rank the reference group by the query with its own reference direction removed.

    Only the subset rank is taken from the orthogonal readout; the global rank stays the released
    one, so R@1/R@5/R@10/R@50 cannot move and the change is attributable to the group decision.
    """
    records = []
    for row, query in enumerate(bench.queries):
        if query.category != "cirr":
            records.append(baseline[row])
            continue
        names, candidates, index = by_category[query.category]
        reference = candidates[index[query.reference]]
        vector = query_vectors[row]
        spans = block_slices((query_vectors.shape[1] - 2048 - task_width, task_width, 2048))
        if args.mode == "concat":
            chosen = [(0, vector.shape[0])]
        elif args.mode == "block":
            chosen = spans
        elif args.mode == "native":
            chosen = spans[:1]
        elif args.mode == "short":
            chosen = spans[2:]
        else:
            raise ValueError(f"Unknown mode {args.mode!r}")
        orthogonal = remove_reference(vector, reference, args.beta, chosen)
        if not np.isfinite(orthogonal).all():
            raise ValueError(f"Non-finite orthogonal query for {query.key}")
        record = dict(baseline[row])
        record["subset_rank"] = rank_query(query, names, scores_for(orthogonal, candidates),
                                           index)["subset_rank"]
        records.append(record)
    measured = recall(records, args.dataset)
    before = recall(baseline, args.dataset)
    print(f"mode={args.mode} beta={args.beta}: global ranking kept, subset readout swapped:")
    for name in measured:
        print(f"  {name:<18} {before[name]:7.2f} -> {measured[name]:7.2f}  "
              f"({measured[name] - before[name]:+.2f})")
    return records


def masked_recall(records, mask, field="subset_rank", cutoff=1):
    """Recall restricted to the rows a fold actually owns."""
    values = [records[row][field] for row in range(len(records)) if mask[row]]
    if not values:
        raise ValueError("Empty fold")
    return 100.0 * sum(value <= cutoff for value in values) / len(values)


def folds_by_reference(bench, count=3):
    """Group queries by reference image so no reference is calibrated and reported at once."""
    groups = {}
    for row, query in enumerate(bench.queries):
        groups.setdefault(query.reference, []).append(row)
    keys = sorted(groups)
    assignment = np.zeros(len(bench.queries), dtype=np.int64)
    for position, name in enumerate(keys):
        for row in groups[name]:
            assignment[row] = position % count
    return assignment


def stage_crossfit(args, bench, by_category, query_vectors, baseline, task_width):
    """Pick the removal strength on held-out references, then report the outer-fold result."""
    assignment = folds_by_reference(bench, args.folds)
    grid = [step / 20 for step in range(0, 21)]
    chosen = {}
    scored = {}
    for fold in range(args.folds):
        inner = assignment != fold
        best = None
        for beta in grid:
            value = cheap_recall(args, bench, by_category, query_vectors, task_width, beta, inner)
            scored[(fold, beta)] = value
            if best is None or value > best[1]:
                best = (beta, value)
        chosen[fold] = best[0]
    records = list(baseline)
    for fold in range(args.folds):
        part = orth_records(args, bench, by_category, query_vectors, baseline, task_width,
                            chosen[fold], take=assignment == fold)
        for row in np.flatnonzero(assignment == fold).tolist():
            records[row] = part[row]
    measured = recall(records, args.dataset)
    before = recall(baseline, args.dataset)
    print("cross-fitted removal strength per fold:", chosen)
    for name in measured:
        print(f"  {name:<18} {before[name]:7.2f} -> {measured[name]:7.2f}  "
              f"({measured[name] - before[name]:+.2f})")
    return records


def removal_spans(args, width, task_width):
    spans = block_slices((width - 2048 - task_width, task_width, 2048))
    return {"concat": [(0, width)], "block": spans, "native": spans[:1],
            "short": spans[2:]}[args.mode]


def cheap_recall(args, bench, by_category, query_vectors, task_width, beta, mask):
    """Rs@1 over the masked rows using sibling-only scores; seconds instead of an hour."""
    chosen = removal_spans(args, query_vectors.shape[1], task_width)
    hit, total = 0, 0
    for row, query in enumerate(bench.queries):
        if query.category != "cirr" or not mask[row]:
            continue
        names, candidates, index = by_category[query.category]
        vector = remove_reference(query_vectors[row], candidates[index[query.reference]],
                                  beta, chosen)
        hit += cheap_subset_rank(query, vector, candidates, index) <= 1
        total += 1
    if not total:
        raise ValueError("Empty fold")
    return 100.0 * hit / total


def orth_records(args, bench, by_category, query_vectors, baseline, task_width, beta,
                 subset=None, take=None):
    """Orthogonal subset ranks for the selected rows; others keep the released numbers."""
    chosen = removal_spans(args, query_vectors.shape[1], task_width)
    records = list(baseline)
    for row, query in enumerate(bench.queries):
        if query.category != "cirr":
            continue
        if (subset is not None and not subset[row]) or (take is not None and not take[row]):
            continue
        names, candidates, index = by_category[query.category]
        reference = candidates[index[query.reference]]
        orthogonal = remove_reference(query_vectors[row], reference, beta, chosen)
        record = dict(baseline[row])
        record["subset_rank"] = rank_query(query, names, scores_for(orthogonal, candidates),
                                           index)["subset_rank"]
        records[row] = record
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="cirr", choices=("cirr",))
    parser.add_argument("--split", default="val", choices=("val",))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--stage", default="check",
                        choices=("check", "orth", "crossfit", "decontam", "combined"))
    parser.add_argument("--gamma", type=float, default=0.2,
                        help="Strength of the per-query identity term; 0 keeps the released score")
    parser.add_argument("--space", default="image", choices=("image", "native"),
                        help="Block the identity term compares candidates in")
    parser.add_argument("--mode", default="block", choices=("concat", "block", "native", "short"))
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--beta", type=float, default=1.0,
                        help="How much of the reference direction to remove; 1 is the zero-parameter value")
    args = parser.parse_args()
    root = export_root(args.runs, args.dataset)
    bench = load_split(args.data_root, args.dataset, args.split)
    tables = load_gallery(root)
    keys, stack, mix = load_queries(root)
    by_category, query_vectors = reconstruct(args, bench, keys, stack, mix, tables)
    task_width = next(iter(tables.values()))[2].shape[1]
    baseline = stage_check(args, bench, by_category, query_vectors)
    if args.stage == "orth":
        stage_orth(args, bench, by_category, query_vectors, baseline, task_width)
    elif args.stage == "crossfit":
        stage_crossfit(args, bench, by_category, query_vectors, baseline, task_width)
    elif args.stage == "decontam":
        stage_decontam(args, bench, by_category, query_vectors, stack, baseline, task_width,
                       args.gamma, args.space)
    elif args.stage == "combined":
        moved = stage_decontam(args, bench, by_category, query_vectors, stack, baseline,
                               task_width, args.gamma, args.space)
        records = orth_records(args, bench, by_category, query_vectors, moved, task_width, args.beta,
                               take=np.ones(len(bench.queries), dtype=bool))
        measured = recall(records, args.dataset)
        before = recall(baseline, args.dataset)
        print(f"combined: decontam gamma={args.gamma:g} on the global rank, "
              f"orth {args.mode} beta={args.beta:g} on the group rank")
        for name in ("R@1", "R@5", "Rs@1", "Rs@2", "mean(R@5,Rs@1)"):
            if name in measured:
                print(f"  {name:<18} {before[name]:7.2f} -> {measured[name]:7.2f}  "
                      f"({measured[name] - before[name]:+.2f})")


if __name__ == "__main__":
    main()
