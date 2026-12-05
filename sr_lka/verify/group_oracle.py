"""Measure whether a local within-group pick rescues the cases the released pipeline gets wrong.

CIRR's subset metric compares candidates that share one reference, so it is the cleanest place to
ask a set-level question: when the archived pipeline picks the wrong member, does an independent
local statistic pick the right one? If the two agree on their mistakes, adding the local branch can
only reshuffle noise. If the local pick is right on a large share of the pipeline's errors, the two
branches are complementary and the interface between them has to be a set decision, not a weighted
sum of scores.

Outputs (relative to --runs):
    _checks/verify_group_oracle/{dataset}/{split}/summary.json
"""

import argparse
from pathlib import Path

import numpy as np

from data import load_split
from runtime import digest_file, read_json, write_json
from sr_lka.features import load_tensor


def archived_pick(args, bench, dense):
    """The released pipeline's best member inside each group, from the archived score matrix."""
    picked = {}
    for index, query in enumerate(bench.queries):
        names = dense[f"names/{query.category}"].tolist()
        position = {n: i for i, n in enumerate(names)}
        score = dense[f"scores/{query.category}"][index].astype(np.float32)
        group = [n for n in query.group if n != query.reference]
        best = max(group, key=lambda n: score[position[n]])
        picked[query.key] = best
    return picked


def run(args):
    bench = load_split(args.data_root, args.dataset, args.split)
    source = args.runs / "_checks/verify_scores" / args.dataset / args.split
    if not read_json(source / "metrics.json")["released_rankings_exact"]:
        raise ValueError("Rebuild the archived short-readout scores first")
    dense = np.load(source / "scores.npz")
    local = load_tensor(args.runs / "_checks/verify_signed_change" / args.dataset / args.split / "records.pt")
    pipeline = archived_pick(args, bench, dense)
    by_key = {q.key: q for q in bench.queries}
    if [by_key[k].key for k in local["keys"]] != [q.key for q in bench.queries]:
        raise ValueError("Local records do not cover the same queries in the same order")
    report = dict(dataset=args.dataset, split=args.split, queries=len(local["keys"]), metrics={})
    for statistic in ("exist", "absolute", "signed"):
        values = local[statistic]
        both = pipeline_only = local_only = neither = 0
        for i, key in enumerate(local["keys"]):
            query = by_key[key]
            group = [n for n in query.group if n != query.reference]
            rows = values[i]
            if len(rows) != len(group):
                raise ValueError(f"Local scores cover {len(rows)} of {len(group)} members for {key}")
            local_pick = group[int(rows.argmax())]
            good_pipeline = pipeline[key] == query.target
            good_local = local_pick == query.target
            both += good_pipeline and good_local
            pipeline_only += good_pipeline and not good_local
            local_only += (not good_pipeline) and good_local
            neither += (not good_pipeline) and (not good_local)
        total = len(local["keys"])
        report["metrics"][statistic] = dict(
            both=both, pipeline_only=pipeline_only, local_only=local_only, neither=neither,
            subset_at1=100.0 * (both + local_only) / total,
            pipeline_subset_at1=100.0 * (both + pipeline_only) / total,
            oracle_subset_at1=100.0 * (both + pipeline_only + local_only) / total,
            rescue_rate_of_pipeline_errors=100.0 * local_only / max(pipeline_only + local_only, 1))
        print(statistic, report["metrics"][statistic], flush=True)
    dest = args.runs / "_checks/verify_group_oracle" / args.dataset / args.split
    dest.mkdir(parents=True, exist_ok=True)
    report.update(scores=digest_file(source / "scores.npz"), source=digest_file(Path(__file__)))
    write_json(dest / "summary.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="cirr", choices=("cirr",))
    parser.add_argument("--split", default="val", choices=("val",))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    run(parser.parse_args())
