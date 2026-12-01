"""Verify completed COMBINER training, comparisons and CIRR rc2 exports."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys


PROTOCOL = "TIP26-COMBINER-4feab4c"
OURS = "Ours (Qwen3-VL-Embedding-2B)"
FASHION = {"dress": 2017, "shirt": 2038, "toptee": 1961}
CIRR = ("R@1", "R@5", "R@10", "R@50", "Rs@1", "Rs@2", "Rs@3")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    try:
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)
    except (ValueError, OSError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def check_training(train, dataset, epochs):
    config = read(train / "config.json")
    complete = read(train / "complete.json")
    history = read(train / "history.json")
    require(config["dataset"] == dataset and config["epochs"] == complete["epochs"] == epochs
            and config["limit"] == config["val_limit"] == 0, f"Incomplete full training in {train}")
    require([row["epoch"] for row in history] == list(range(1, epochs + 1)), f"Epoch history differs in {train}")
    for row in history:
        require(row["optimizer_updates"] > 0 and all(math.isfinite(row[k]) for k in ("loss", "selection_score")),
                f"Invalid training history in {train} at epoch {row['epoch']}")
    best = max(history, key=lambda row: row["selection_score"])
    require((best["epoch"], best["selection_score"]) == (complete["best_epoch"], complete["best_score"]),
            f"Best epoch differs from training history in {train}")
    with (train / "best.pt").open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def context(path, dataset, split, label):
    doc = read(path / "report_context.json")
    size = sum(FASHION.values()) if dataset == "fashioniq" else {"val": 4181, "test1": 4148}[split]
    require((doc["dataset"], doc["split"], doc["method_label"], doc["queries"], doc["protocol"]) ==
            (dataset, split, label, size, PROTOCOL) and doc["partial"] is False,
            f"Incorrect method, protocol or query count in {path}")
    require(re.fullmatch(r"[0-9a-f]{64}", doc["scope_sha256"]), f"Invalid scope in {path}")
    return doc


def table_values(result, dataset, check_author):
    if dataset == "cirr":
        values = [result["metrics"][k] for k in (*CIRR, "mean(R@5,Rs@1)")]
        author = {k.replace("Rs@", "cirr_subset_r").replace("R@", "cirr_r"): result["metrics"][k] for k in CIRR}
    else:
        groups = result["categories"]
        require({c: g["queries"] for c, g in groups.items()} == FASHION, "Incorrect FashionIQ category coverage")
        values = [groups[c][k] for c in FASHION for k in ("R@10", "R@50")]
        values.extend(result["metrics"][k] for k in ("R@10", "R@50"))
        author = {f"{c}_r{k}": groups[c][f"R@{k}"] for c in FASHION for k in (1, 10, 50)}
    require(all(math.isfinite(v) and 0 <= v <= 100 for v in (*values, *author.values())), "Invalid recall")
    if check_author:
        measured = result["upstream_metrics"]
        for key, expected in author.items():
            require(math.isclose(measured[key], expected, rel_tol=0, abs_tol=1e-9), f"Author scorer differs for {key}")
    return [f"{v:.2f}" for v in values]


def verify_eval_config(path, scope, weight_hash):
    config = read(path / "config.json")
    require((config["dataset"], config["split"], config["protocol"], config["scope"], config["checkpoint"]) ==
            (scope["dataset"], scope["split"], PROTOCOL, scope["scope_sha256"], weight_hash),
            f"Evaluation in {path} differs from best.pt or benchmark scope")


def validation(combiner, ours, dataset, weight_hash):
    rows = [line.strip("|").split("|") for line in (ours / "comparison.md").read_text(encoding="utf-8").splitlines()
            if line.startswith("|")]
    table = [[v.strip() for v in row] for row in rows]
    scopes = []
    for path, label in ((combiner, "COMBINER"), (ours, OURS)):
        meta = context(path, dataset, "val", label)
        scopes.append(meta["scope_sha256"])
        result = read(path / "metrics.json")
        require(all(result[k] == meta[k] for k in ("dataset", "split", "scope_sha256", "protocol", "queries")),
                f"Metrics and report scope differ in {path}")
        is_combiner = path == combiner
        require(result.get("method", result.get("method_label")) == label, f"Incorrect method in {path}")
        if is_combiner:
            verify_eval_config(path, meta, weight_hash)
        row_label = "COMBINER (reproduced)" if is_combiner else OURS
        expected = [row_label, "val", *table_values(result, dataset, is_combiner)]
        require(table.count(expected) == 1, f"Missing or stale {row_label} row in {ours / 'comparison.md'}")
    require(scopes[0] == scopes[1], f"COMBINER and Ours use different {dataset} validation scopes")


def verify_submissions(combiner, ours, dataset_root, weight_hash):
    annotations = dataset_root / "cirr_dataset" / "cirr"
    gallery = set(read(annotations / "image_splits" / "split.rc2.test1.json"))
    pairs = {str(row["pairid"]): row for row in read(annotations / "captions" / "cap.rc2.test1.json")}
    require(len(gallery) == 2315 and len(pairs) == 4148, "Unexpected CIRR rc2 test1 reference data")
    scopes = []
    for path, label in ((combiner, "COMBINER"), (ours, OURS)):
        meta = context(path, "cirr", "test1", label)
        scopes.append(meta["scope_sha256"])
        if path == combiner:
            verify_eval_config(path, meta, weight_hash)
        for field, metric, n in (("global_file", "recall", 50), ("subset_file", "recall_subset", 3)):
            require(meta[field] == f"{metric}.json", f"Incorrect file name in {path}")
            data = read(path / meta[field])
            require(data.pop("version") == "rc2" and data.pop("metric") == metric and data.keys() == pairs.keys(),
                    f"Incorrect metadata or test1 pair IDs in {path / meta[field]}")
            for key, names in data.items():
                pair = pairs[key]
                candidates = gallery if n == 50 else set(pair["img_set"]["members"])
                require(isinstance(names, list) and len(names) == len(set(names)) == n
                        and pair["reference"] not in names and candidates.issuperset(names),
                        f"Invalid {metric} ranking for pair {key} in {path}")
    require(scopes[0] == scopes[1], "COMBINER and Ours test1 scopes differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--ours-run", required=True)
    args = parser.parse_args()
    try:
        for dataset in ("cirr", "fashioniq"):
            base = args.output_root / dataset
            combiner = base / "combiner"
            ours = base / args.ours_run / "eval_combiner" / "full"
            weight_hash = check_training(combiner / "train", dataset, args.epochs)
            validation(combiner / "eval" / "val", ours / "val" / "all", dataset, weight_hash)
            if dataset == "cirr":
                verify_submissions(combiner / "eval" / "test1", ours / "test1" / "all",
                                   args.output_root.resolve().parent / "datasets", weight_hash)
            print(f"PASS {dataset} | {args.epochs} epochs | best.pt SHA-256 {weight_hash}", flush=True)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"FAILED | {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
