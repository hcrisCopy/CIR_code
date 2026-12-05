"""Query-adaptive fusion of the global shortlist score with the local word evidence.

The pipeline score and the token-level "attribute presence" score live on scales that depend on
the candidate set: the global score is a cosine over the whole gallery, the local score is a sum of
per-word maxima inside one six-image group. Every previous attempt to fuse them used one global
scalar, which forces both evidences onto a shared ruler and was falsified twice.

This script asks a narrower question on cached artifacts only. Inside one CIRR group the local
score is standardised per query, rescaled by that query's own global spread, and added to the
global score:

    s'(c) = s_G(c) + beta * std_G * z_L(c),   c in the reference group

so the weight of the local evidence is expressed in units of the query's own score spread rather
than in absolute cosine points. beta is selected on four of five reference folds and reported on
the held fold, and the switch rule (replace the pick only when the global margin is small and the
local margin is large) is evaluated on the same fold split.

Outputs (relative to --runs):
    _checks/verify_gate/{dataset}/{split}/summary.json
"""

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from data import load_split
from metrics import rank_query, summarize
from runtime import digest_file, read_json, write_json
from sr_lka.features import load_tensor


FOLDS = 5
BETAS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0)
MARGINS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8)


def load_parts(args, bench):
    archive = np.load(args.runs / "_checks/verify_scores" / args.dataset / args.split / "scores.npz")
    # Decompress every matrix once: indexing an NpzFile re-reads the member on each access.
    dense = {f"scores/{c}": archive[f"scores/{c}"].astype(np.float64) for c in bench.galleries}
    local = load_tensor(args.runs / "_checks/verify_signed_change" / args.dataset / args.split / "records.pt")
    position = {n: i for i, n in enumerate(bench.image_paths)}
    # One category per query in CIRR; the local score vector follows the benchmark group order.
    local_by_key = {}
    for key, target, values in zip(local["keys"], local["target"], local["exist"], strict=True):
        local_by_key[key] = (int(target), values.numpy().astype(np.float64))
    rows = {}
    for i, query in enumerate(tqdm(bench.queries, desc="Assemble group rows", disable=True)):
        names = bench.galleries[query.category]
        index = {n: j for j, n in enumerate(names)}
        group = [n for n in query.group if n != query.reference]
        target, values = local_by_key[query.key]
        if group[target] != query.target or len(values) != len(group):
            raise ValueError(f"Local score vector does not follow the benchmark group order for {query.key}")
        rows[query.key] = dict(category=query.category, index=index, group=group,
                               score=dense[f"scores/{query.category}"][i],
                               local=values, target=target)
    return rows


def folds_of(bench):
    """Split by reference image so one reference never appears in both halves."""
    order = {}
    assignment = {}
    for query in bench.queries:
        if query.reference not in order:
            order[query.reference] = len(order)
        assignment[query.key] = order[query.reference] % FOLDS
    return assignment


def standardise(values):
    spread = float(values.std())
    return (values - values.mean()) / spread if spread > 0 else values * 0.0


def apply_blend(row, beta):
    """Add the per-query standardised local evidence, expressed in the query's own global units."""
    group = np.asarray([row["index"][n] for n in row["group"]], dtype=np.int64)
    score = row["score"].copy()
    spread = float(score[group].std())
    score[group] = score[group] + beta * spread * standardise(row["local"])
    return score


def apply_switch(row, beta, margin):
    """Only replace the global pick when the group is ambiguous and the local evidence is confident."""
    group = np.asarray([row["index"][n] for n in row["group"]], dtype=np.int64)
    score = row["score"].copy()
    spread = float(score[group].std())
    global_margin = (score[group].max() - np.sort(score[group])[-2]) / spread if spread > 0 else 0.0
    z = standardise(row["local"])
    local_margin = float(z.max() - np.sort(z)[-2])
    if global_margin <= margin and local_margin >= beta:
        score[group] = row["local"]
    return score


def apply_flat(row, beta):
    """Control: lift every member of the reference group by the same amount, ignoring local evidence.

    Matching the blend's rise in global recall without touching either within-group order isolates
    how much of the blend is "the group is the plausible pool" rather than "the local evidence picks".
    """
    group = np.asarray([row["index"][n] for n in row["group"]], dtype=np.int64)
    score = row["score"].copy()
    score[group] = score[group] + beta * float(score[group].std())
    return score


def evaluate(bench, rows, betas=None, margins=None, flat=None):
    keys = [q.key for q in bench.queries]
    records = []
    for query in tqdm(bench.queries, desc="Rank galleries", disable=True):
        row = rows[query.key]
        if betas is not None:
            score = apply_blend(row, betas)
        elif flat is not None:
            score = apply_flat(row, flat)
        else:
            score = apply_switch(row, margins[0], margins[1])
        records.append(rank_query(query, bench.galleries[row["category"]], score, row["index"]))
    return summarize("cirr", records)["metrics"]


def sweep_blend(bench, rows, assignment):
    grid = {}
    for beta in BETAS:
        grid[beta] = evaluate(bench, rows, betas=beta)
        print(f"blend beta={beta:<5} ", {k: round(v, 3) for k, v in grid[beta].items()}, flush=True)
    # Cross-fitted selection: pick beta on four folds, score the fifth.
    held = []
    for k in range(FOLDS):
        fit = [q.key for q in bench.queries if assignment[q.key] != k]
        pick = max(BETAS, key=lambda b: fit_score(bench, rows, fit, b))
        held.append((k, pick))
    return grid, held


def fit_score(bench, rows, keys, beta):
    """Rs@1 on the fitting folds only, computed inside groups without touching the full gallery."""
    hit = 0
    for query in bench.queries:
        if query.key not in keys:
            continue
        row = rows[query.key]
        score = apply_blend(row, beta)
        group = np.asarray([row["index"][n] for n in row["group"]], dtype=np.int64)
        hit += int(np.argmax(score[group]) == row["target"])
    return 100.0 * hit / len(keys)


def sweep_switch(bench, rows):
    grid = {}
    for margin in MARGINS:
        for local_margin in (0.0, 0.5, 1.0, 1.5, 2.0):
            metrics = evaluate(bench, rows, margins=(local_margin, margin))
            grid[f"g{margin}_l{local_margin}"] = metrics
            print(f"switch global<={margin} local>={local_margin}:",
                  {k: round(v, 3) for k, v in metrics.items()}, flush=True)
    return grid


def sweep_flat(bench, rows):
    grid = {}
    for beta in BETAS[1:]:
        grid[beta] = evaluate(bench, rows, flat=beta)
        print(f"flat beta={beta:<5}", {k: round(v, 3) for k, v in grid[beta].items()}, flush=True)
    return grid


def run(args):
    bench = load_split(args.data_root, args.dataset, args.split)
    rows = load_parts(args, bench)
    assignment = folds_of(bench)
    baseline = evaluate(bench, rows, betas=0.0)
    print("baseline", {k: round(v, 3) for k, v in baseline.items()}, flush=True)
    grid, held = sweep_blend(bench, rows, assignment)
    flat = sweep_flat(bench, rows)
    switch = sweep_switch(bench, rows) if args.switch else {}
    best = max(BETAS, key=lambda b: grid[b]["Rs@1"])
    dest = args.runs / "_checks/verify_gate" / args.dataset / args.split
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "summary.json", dict(
        dataset=args.dataset, split=args.split, queries=len(bench.queries), baseline=baseline,
        blend={str(b): v for b, v in grid.items()}, best_beta=best, held_picks=held,
        flat={str(b): v for b, v in flat.items()}, switch=switch,
        scores=digest_file(args.runs / "_checks/verify_scores" / args.dataset / args.split / "scores.npz"),
        local=digest_file(args.runs / "_checks/verify_signed_change" / args.dataset / args.split / "records.pt"),
        source=digest_file(Path(__file__))))
    print("best beta", best, {k: round(v, 3) for k, v in grid[best].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="cirr", choices=("cirr",))
    parser.add_argument("--split", default="val", choices=("val",))
    parser.add_argument("--switch", action="store_true", help="Also sweep the ambiguous-group switch rule.")
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    cli = parser.parse_args()
    run(cli)
