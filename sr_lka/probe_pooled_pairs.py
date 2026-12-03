"""Compare pooled query heads on the exact saved validation edit pairs."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, scope_signature
from runtime import digest_file, read_json, write_json
from sr_lka.math_val_cache import load_val_features


RUNS = ("math_plane_gallery", "math_pair_assignment", "math_pair_bottleneck")


def sample_rows(root, bench, meta):
    path = root / "lk_paired/analysis/sr_lka/val-edit-pairs-n512"
    cfg = read_json(path / "config.json")
    previous = read_json(path / "summary.json")
    chosen = cfg["selected"]
    if (cfg["dataset"] != bench.dataset or cfg["split"] != "val" or cfg["protocol"] != PROTOCOL
            or cfg["scope"] != scope_signature(bench) or cfg["image_sha256"] != meta["gallery"]["images"]
            or cfg["seed"] != 42 or len(chosen) != 512 or previous["coverage"]["sampled_references"] != len(chosen)):
        raise ValueError(f"Different gallery, protocol or saved reference sample in {path}")
    rows = [r for a, b in shards(len(chosen), cfg["batch_size"] // 2)
            for r in read_json(shard_file(path / "scores", a, b, "json"))]
    if [r["ids"] for r in rows] != chosen or len({r["reference"] for r in rows}) != len(rows):
        raise ValueError("Saved pairs must match in order, with one pair per distinct validation reference")
    by_key = {q.key: q for q in bench.queries}
    for r in rows:
        pair = [by_key[k] for k in r["ids"]]
        if (len(pair) != 2 or any(q.reference != r["reference"] or q.category != r["category"] for q in pair)
                or [q.target for q in pair] != r["targets"] or [q.caption for q in pair] != r["captions"]):
            raise ValueError(f"Reference, instructions or targets disagree for {r['ids']}")
    return rows, previous, digest_file(path / "config.json")


def read_vectors(root, bench, run, meta):
    path = root / run / "eval/math_head/val/all"
    cfg, metrics = read_json(path / "config.json"), read_json(path / "metrics.json")
    if (cfg["dataset"] != bench.dataset or cfg["run"] != run or cfg["split"] != "val" or cfg["mode"] != "math_head"
            or cfg["protocol"] != PROTOCOL or cfg["val_features"] != meta["config_sha256"]
            or cfg["scope_sha256"] != meta["scope_sha256"] or metrics["scope_sha256"] != cfg["scope_sha256"]
            or metrics["partial"] or metrics["queries"] != len(bench.queries)):
        raise ValueError(f"Saved query features or scope disagree in {path}")
    vectors = {}
    for file in sorted((path / "queries").glob("*.pt")):
        a, b = map(int, file.stem.split("-"))
        ids = [q.key for q in bench.queries[a:b]]
        part = torch.load(file, weights_only=True, map_location="cpu")
        if a != len(vectors) or not a < b <= len(bench.queries) or part["ids"] != ids or len(part["vectors"]) != b-a:
            raise ValueError(f"Missing or misaligned query rows in {file}")
        vectors.update(zip(ids, normalized_features(part["vectors"]), strict=True))
    if len(vectors) != bench.total_queries:
        raise ValueError(f"Incomplete validation query vectors for {run}")
    return vectors, cfg["adapter_sha256"]


def measures(matrices):
    margins = matrices[:, (0, 1), (0, 1)] - matrices[:, (0, 1), (1, 0)]
    wins = margins > 0
    return dict(both_correct=wins.all(1), directional_accuracy=wins.mean(1),
                mean_assignment_correct=margins.mean(1) > 0, mean_margin=margins.mean(1),
                margin_A=margins[:, 0], margin_B=margins[:, 1]), wins


def interval(values, weights):
    return dict(mean=float(values.mean()), ci95=np.quantile(weights @ values, [.025, .975]).tolist())


def evaluate(args, ds):
    root = args.output_root / ds
    bench = load_split(args.data_root, ds, "val")
    _, _, images, meta = load_val_features(args.output_root, ds, bench)
    rows, previous, sample_hash = sample_rows(root, bench, meta)
    n = len(rows)
    # The original diagnostic resampled one stored pair per distinct reference, using this exact draw.
    weights = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=2000) / n
    for name, original in previous["methods"].items():
        stats, wins = measures(np.array([r["scores"][name] for r in rows]))
        if not np.array_equal(wins, [r["correct"][name] for r in rows]):
            raise ValueError(f"The positive-margin win definition differs for {name}")
        for key, values in stats.items():
            check = interval(values, weights)
            if not np.allclose([check["mean"], *check["ci95"]], [original[key]["mean"], *original[key]["ci95"]], atol=1e-12, rtol=0):
                raise ValueError(f"Source summary could not be reproduced for {name}/{key}")
    targets = [np.stack([images[name].numpy() for name in r["targets"]]) for r in rows]
    observations, outcomes, methods, pairs = {}, {}, {}, {}
    for run in tqdm(RUNS, desc=f"Score saved instruction pairs ({ds})"):
        vectors, identity = read_vectors(root, bench, run, meta)
        matrices = np.stack([np.stack([vectors[key] for key in r["ids"]]) @ t.T for r, t in zip(rows, targets)])
        stats, wins = measures(matrices.astype(np.float64))
        observations[run], outcomes[run], pairs[run] = stats, wins, matrices
        methods[run] = dict(adapter=identity, metrics={k: interval(v, weights) for k, v in stats.items()},
                            correct_both=int(wins.all(1).sum()), correct_directions=int(wins.sum()),
                            tied_directions=int((stats["margin_A"] == 0).sum() + (stats["margin_B"] == 0).sum()))
    comparisons = {}
    for before, after in combinations(RUNS, 2):
        old, new = outcomes[before], outcomes[after]
        prior, now = old.all(1), new.all(1)
        effects = {k: interval(v.astype(float) - observations[before][k], weights) for k, v in observations[after].items()}
        comparisons[f"{after}_minus_{before}"] = dict(metrics=effects, fixed_both=int((~prior & now).sum()),
                broken_both=int((prior & ~now).sum()), fixed_directions=int((~old & new).sum()), broken_directions=int((old & ~new).sum()))
    cases = [dict(reference=r["reference"], ids=r["ids"], targets=r["targets"], scores={k: p[i].tolist() for k, p in pairs.items()})
             for i, r in enumerate(rows)]
    path = args.output_root / "math_exploration_1203/pooled_pairs" / f"{ds}.json"
    write_json(path, dict(dataset=ds, split="val", protocol=PROTOCOL, scope_sha256=meta["scope_sha256"],
                          val_cache=meta["config_sha256"], sample_sha256=sample_hash, references=n, seed=42,
                          bootstrap_draws=2000, methods=methods, comparisons=comparisons, cases=cases,
                          definition="Rows are instructions A/B, columns are targets A/B. Both own-minus-swapped margins must be strictly positive. Accuracy and its paired changes use fractions. Intervals resample distinct references."))
    for name, stats in methods.items():
        print(f"{ds} {name}: both directions correct {stats['correct_both']}/{n}")
    print(f"Wrote {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fashioniq", "cirr", "both"), default="both")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    args = parser.parse_args()
    for dataset in (("fashioniq", "cirr") if args.dataset == "both" else (args.dataset,)):
        evaluate(args, dataset)
