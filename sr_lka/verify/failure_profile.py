"""Profile where the two datasets actually lose, using only the archived dense score matrices.

Both datasets lose in a different place, and the difference decides which interventions can work:

* CIRR asks two questions. R@1 ranks the whole gallery, Rs@1 ranks the six candidates that share
  the reference. An error is either "another reference's image outranked the true target" or "a
  sibling candidate outranked it". Only the second is reachable by candidate-level evidence.
* FashionIQ has one gallery per category and no sibling structure. An error is either rerankable
  (the target is already inside a short shortlist) or not, and the unreachable share bounds every
  reranking idea.

This script reports those shares plus the score margin that separates the winner from the target,
so a later method can be judged against the size of the region it could possibly fix.

Outputs (relative to --runs):
    _checks/verify_failure_profile/{dataset}/{split}/summary.json
"""

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from data import load_split
from metrics import rank_query
from runtime import digest_file, write_json


def profile(bench, scores):
    records = []
    for i, query in enumerate(tqdm(bench.queries, desc="Rank galleries", disable=True)):
        names = bench.galleries[query.category]
        index = {n: j for j, n in enumerate(names)}
        score = scores[query.category][i]
        record = rank_query(query, names, score, index)
        siblings = {index[n] for n in query.group if n != query.reference}
        winner = names.index(record["global_top1"])
        target = index[query.target]
        records.append(dict(rank=record["global_rank"], subset=record.get("subset_rank"),
                            winner=winner, target=target, sibling=winner in siblings,
                            gap=float(score[winner] - score[target]),
                            top=float(score[winner])))
    return records


def summarize_records(bench, records):
    ranks = np.asarray([r["rank"] for r in records])
    report = {"queries": len(records),
              "rank_histogram": {str(k): int((ranks <= k).sum()) for k in (1, 5, 10, 20, 50, 100)},
              "beyond_50": float(100 * (ranks > 50).mean()),
              "beyond_100": float(100 * (ranks > 100).mean())}
    errors = [r for r in records if r["rank"] > 1]
    margin = np.asarray([r["gap"] for r in errors])
    report["errors"] = len(errors)
    report["margin"] = dict(mean=float(1000 * margin.mean()), median=float(1000 * np.median(margin)),
                            p10=float(1000 * np.percentile(margin, 10)),
                            p90=float(1000 * np.percentile(margin, 90)))
    if bench.dataset == "cirr":
        sibling = sum(r["sibling"] for r in errors)
        report["error_kind"] = dict(sibling=sibling, other_reference=len(errors) - sibling,
                                    sibling_share=float(100 * sibling / len(errors)))
        # Within one group the target is beaten by a sibling; how many siblings outrank it.
        subsets = np.asarray([r["subset"] for r in records if r["subset"] is not None])
        report["subset"] = {str(k): int((subsets <= k).sum()) for k in (1, 2, 3)}
        report["subset_histogram"] = {str(k): int((subsets == k).sum()) for k in range(1, 7)}
    else:
        by_category = {}
        for i, query in enumerate(bench.queries):
            by_category.setdefault(query.category, []).append(records[i])
        categories = {}
        for category, rows in sorted(by_category.items()):
            values = np.asarray([r["rank"] for r in rows])
            categories[category] = dict(queries=len(rows), r10=float(100 * (values <= 10).mean()),
                                        beyond_50=float(100 * (values > 50).mean()))
        report["categories"] = categories
    return report


def run(args):
    bench = load_split(args.data_root, args.dataset, args.split)
    archive = np.load(args.runs / "_checks/verify_scores" / args.dataset / args.split / "scores.npz")
    scores = {c: archive[f"scores/{c}"].astype(np.float64) for c in bench.galleries}
    records = profile(bench, scores)
    report = summarize_records(bench, records)
    dest = args.runs / "_checks/verify_failure_profile" / args.dataset / args.split
    dest.mkdir(parents=True, exist_ok=True)
    report["scores"] = digest_file(args.runs / "_checks/verify_scores" / args.dataset / args.split / "scores.npz")
    report["source"] = digest_file(Path(__file__))
    write_json(dest / "summary.json", report)
    print(args.dataset, report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--split", default="val", choices=("val",))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    run(parser.parse_args())
