"""Compare a CIR evaluation with FactEmbed Tables 2 and 3 on the original benchmarks."""

import argparse
from pathlib import Path

from runtime import atomic_file, digest_file, read_json, write_json


PAPER = "https://arxiv.org/html/2611.05193v1"
FASHION_VAL = {"dress": 2017, "shirt": 2038, "toptee": 1961}
CIRR_COUNTS = {"val": 4181, "test1": 4148}
CIRR_KEYS = ("R@1", "R@5", "R@10", "R@50", "Rs@1", "Rs@2", "Rs@3")
# Use the averages as printed, including the paper's rounding.
FACTEMBED_CIRR = (56.60, 84.87, 91.78, 98.41, 81.86, 93.78, 97.61, 83.37)
FACTEMBED_FASHION = (53.25, 74.67, 58.34, 76.30, 61.55, 79.65, 57.71, 76.87)


def _metric_values(dataset, split, result):
    if dataset == "cirr":
        if split == "test1" and result.get("source") != "CIRR official evaluation":
            raise ValueError("CIRR test1 needs the scores returned by its official evaluator.")
        return [result["metrics"][key] for key in (*CIRR_KEYS, "mean(R@5,Rs@1)")]
    groups = result["categories"]
    values = [groups.get(name, {}).get(key) for name in FASHION_VAL for key in ("R@10", "R@50")]
    # A macro over fewer than three categories differs from Table 3's Avg.
    macro = ([result["metrics"]["R@10"], result["metrics"]["R@50"]]
             if set(groups) == set(FASHION_VAL) else [None, None])
    return values + macro


def comparison(dataset, split, metrics_or_None, method_label, partial=False, native=None):
    """Render and label the paper row and the local run in the same metric order."""
    result = metrics_or_None
    if result is None and (dataset, split) != ("cirr", "test1"):
        raise ValueError("A labeled validation split needs measured metrics.")
    notes = []
    if dataset == "fashioniq" and split == "val":
        title = "FashionIQ"
        table_no = 3
        paper_split = "val"
        expected_count = sum(FASHION_VAL.values())
        groups = result["categories"]
        counts = {name: group["queries"] for name, group in groups.items()}
        partial = partial or counts != FASHION_VAL
        headers = [f"{name} {key}" for name in ("Dress", "Shirt", "Top&Tee", "Avg.")
                   for key in ("R@10", "R@50")]
        paper = FACTEMBED_FASHION
    elif dataset == "cirr" and split in CIRR_COUNTS:
        title = "CIRR"
        table_no = 2
        paper_split = "test1"
        expected_count = CIRR_COUNTS[split]
        headers = [*CIRR_KEYS, "Avg."]
        paper = FACTEMBED_CIRR
        if result is not None:
            partial = partial or result["queries"] != expected_count
        if split == "val":
            notes.append("CIRR val and the paper's test1 use different queries.")
        elif result is None:
            if partial:
                notes.append("Official scoring requires all 4,148 test1 queries.")
            else:
                notes.append("Official test1 scores are pending. Submit both ranking files to CIRR.")
    else:
        raise ValueError(f"Unsupported comparison for {dataset}/{split}.")

    rows = [["Method", "Split", *headers]]

    def row(label, row_split, values, fmt):
        cells = ["—" if value is None else format(value, fmt) for value in values]
        rows.append([label, row_split, *cells])

    observed = _metric_values(dataset, split, result) if result is not None else [None] * len(headers)
    local_split = split + (" (sampled)" if partial else "")
    row(method_label, local_split, observed, ".2f")
    row("Factorized MLLM (FactEmbed, paper)", paper_split, paper, ".2f")
    if native is not None:
        row("Qwen3-VL-Embedding-2B (native)", local_split, _metric_values(dataset, split, native), ".2f")
    if split == paper_split and not partial and result is not None:
        delta = [local - reference for local, reference in zip(observed, paper)]
        row("Run − FactEmbed (pp)", split, delta, "+.2f")
    if result is not None:
        notes.append(f"Scored {result['queries']:,} of {expected_count:,} queries.")
    if partial:
        notes.append("Sampled queries use the full gallery. Compare full splits for a paper-level difference.")
    notes.append(f"Published results appear in [FactEmbed Table {table_no}]({PAPER}).")

    widths = [max(4, max(map(len, cells))) for cells in zip(*rows)]
    separator = ["-" * width if i < 2 else "-" * (width - 1) + ":" for i, width in enumerate(widths)]
    rows.insert(1, separator)
    lines = [f"## {title} · Recall (%)", ""]
    for cells in rows:
        padded = [cell.ljust(width) if i < 2 else cell.rjust(width)
                  for i, (cell, width) in enumerate(zip(cells, widths))]
        lines.append("| " + " | ".join(padded) + " |")
    return "\n".join([*lines, "", *notes]) + "\n"


def _submissions(run_dir):
    context = read_json(run_dir / "report_context.json")
    if (context["dataset"], context["split"], context["partial"]) != ("cirr", "test1", False):
        raise ValueError("Official scores require a complete CIRR test1 export.")
    paths = (run_dir / context["global_file"], run_dir / context["subset_file"])
    return context, paths


def saved_official(run_dir, *, strict=True):
    """Recover official scores only when they correspond to the two current exports."""
    run_dir = Path(run_dir)
    path = run_dir / "official_metrics.json"
    if not path.exists():
        return None
    context, files = _submissions(run_dir)
    result = read_json(path)
    if (not all(path.is_file() for path in files)
            or result["submission_sha256"] != [digest_file(path) for path in files]
            or result["method_label"] != context["method_label"]):
        if strict:
            raise ValueError("Recorded CIRR scores belong to a different export.")
        return None
    return result


def matching_native(run_dir):
    """Read the native 2B result from the same experiment, inputs and evaluation setup."""
    run_dir = Path(run_dir).resolve()
    config = read_json(run_dir / "config.json")
    if config["mode"] == "base":
        return None
    # eval/<mode>/<split>/<scope> and eval/base/<split>/<scope> are siblings.
    base_dir = run_dir.parents[2] / "base" / config["split"] / run_dir.name
    if not (base_dir / "config.json").is_file():
        return None
    baseline = read_json(base_dir / "config.json")
    keys = ("dataset", "split", "inputs", "base_model", "source", "torch", "packages", "batch_size")
    if baseline["mode"] != "base" or any(
        key not in baseline or key not in config or baseline[key] != config[key] for key in keys
    ):
        return None
    if config["split"] == "test1":
        return saved_official(base_dir, strict=False)
    path = base_dir / "metrics.json"
    return read_json(path) if path.is_file() else None


def main():
    parser = argparse.ArgumentParser(description="Record the percentages from both CIRR test1 submissions.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory containing the two ranking files.")
    parser.add_argument("--global-recall", nargs=4, type=float, required=True, metavar=("R1", "R5", "R10", "R50"))
    parser.add_argument("--subset-recall", nargs=3, type=float, required=True, metavar=("RS1", "RS2", "RS3"))
    args = parser.parse_args()
    for recalls in (args.global_recall, args.subset_recall):
        if not all(0 <= value <= 100 for value in recalls) or recalls != sorted(recalls):
            parser.error("Enter official percentages in increasing cutoff order, each between 0 and 100.")
    context, files = _submissions(args.run_dir)
    pair_sets = []
    for path, metric in zip(files, ("recall", "recall_subset")):
        payload = read_json(path)
        if (payload["version"], payload["metric"]) != ("rc2", metric):
            raise ValueError(f"Unexpected CIRR submission metadata in {path}.")
        pair_sets.append(payload.keys() - {"version", "metric"})
    if pair_sets[0] != pair_sets[1] or len(pair_sets[0]) != CIRR_COUNTS["test1"]:
        raise ValueError("The two rc2 submissions must contain the same 4,148 query IDs.")
    metrics = dict(zip(CIRR_KEYS, args.global_recall + args.subset_recall))
    metrics["mean(R@5,Rs@1)"] = (metrics["R@5"] + metrics["Rs@1"]) / 2
    result = {"source": "CIRR official evaluation", "method_label": context["method_label"],
              "queries": len(pair_sets[0]), "metrics": metrics,
              "submission_sha256": [digest_file(path) for path in files]}
    report = comparison("cirr", "test1", result, context["method_label"], native=matching_native(args.run_dir))
    write_json(args.run_dir / "official_metrics.json", result)
    with atomic_file(args.run_dir / "comparison.md", "w") as handle:
        handle.write(report)
    print(report)


if __name__ == "__main__":
    main()
