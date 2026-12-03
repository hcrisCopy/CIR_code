"""Report TIP 2026 COMBINER comparisons on matching FashionIQ or CIRR splits."""

import argparse
from pathlib import Path

from checkpoint_compat import ATTENTION_ADAPTER_REVISIONS
from metrics import PROTOCOL
from runtime import atomic_file, digest_file, read_json, write_json


PAPER = "https://arxiv.org/html/2606.04604v1"
FASHION_VAL = {"dress": 2017, "shirt": 2038, "toptee": 1961}
CIRR_COUNTS = {"val": 4181, "test1": 4148}
CIRR_KEYS = ("R@1", "R@5", "R@10", "R@50", "Rs@1", "Rs@2", "Rs@3")
SR_LKA_LABELS = {
    "sr_lka": "SR-LKA",
    "sr_lka_plain": "Plain adapter",
    "sr_lka_context": "Context adapter",
    "sr_lka_subspace": "SR-LKA without DSC",
    "sr_lka_random": "SR-LKA (random basis)",
}
SR_LKA_SOURCES = ("sr_lka/encoder.py", "sr_lka/model.py")
# Use the averages as printed, including the paper's rounding.
COMBINER_CIRR = (52.60, 82.51, 90.12, 98.17, 81.33, 93.06, 97.23, 81.92)
COMBINER_FASHION = (57.96, 79.08, 63.64, 81.84, 68.18, 85.87, 63.26, 82.27)


def _metric_values(dataset, split, result):
    if dataset == "cirr":
        if split == "test1" and result.get("source") != "CIRR official evaluation":
            raise ValueError("CIRR test1 needs the scores returned by its official evaluator.")
        return [result["metrics"][key] for key in (*CIRR_KEYS, "mean(R@5,Rs@1)")]
    groups = result["categories"]
    values = [groups.get(name, {}).get(key) for name in FASHION_VAL for key in ("R@10", "R@50")]
    # Table II averages the three clothing categories with equal weights.
    macro = ([result["metrics"]["R@10"], result["metrics"]["R@50"]]
             if set(groups) == set(FASHION_VAL) else [None, None])
    return values + macro


def comparison(dataset, split, result, method_label, partial=False, native=None, reproduced=None):
    """Only compare numbers in the same split and query scope."""
    if result is None and (dataset, split) != ("cirr", "test1"):
        raise ValueError("A labeled validation split needs measured metrics.")
    notes = []
    if dataset == "fashioniq" and split == "val":
        title = "FashionIQ"
        table_no = "II"
        paper_split = "val"
        expected_count = sum(FASHION_VAL.values())
        groups = result["categories"]
        counts = {name: group["queries"] for name, group in groups.items()}
        partial = partial or counts != FASHION_VAL
        headers = [f"{name} {key}" for name in ("Dress", "Shirt", "Top&Tee", "Avg.")
                   for key in ("R@10", "R@50")]
        paper = COMBINER_FASHION
    elif dataset == "cirr" and split in CIRR_COUNTS:
        title = "CIRR"
        table_no = "III"
        paper_split = "test1"
        expected_count = CIRR_COUNTS[split]
        headers = [*CIRR_KEYS, "Avg."]
        paper = COMBINER_CIRR
        if result is not None:
            partial = partial or result["queries"] != expected_count
        if split == "val":
            notes.append("CIRR Table III reports test1. Its published scores appear in the test1 report.")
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
    if native is not None:
        base_scores = _metric_values(dataset, split, native)
        row("Qwen3-VL-Embedding-2B (native)", local_split, base_scores, ".2f")
        if result is not None:
            delta = [x - y if x is not None and y is not None else None
                     for x, y in zip(observed, base_scores)]
            row("Run − native (pp)", local_split, delta, "+.2f")
    elif method_label.startswith("Plain LoRA + InfoNCE"):
        notes.append("For the native comparison, use a matching base evaluation in the same run, split and scope."
                     + (" Record its official scores too." if split == "test1" else ""))
    if method_label != "COMBINER":
        if reproduced is not None:
            row("COMBINER (reproduced)", local_split, _metric_values(dataset, split, reproduced), ".2f")
        else:
            row("COMBINER (reproduced, pending)", local_split, [None] * len(headers), ".2f")
    if split == paper_split and not partial:
        row("COMBINER (TIP 2026, paper)", split, paper, ".2f")
    if split == paper_split and not partial and result is not None:
        delta = [local - reference for local, reference in zip(observed, paper)]
        row("Run − paper (pp)", split, delta, "+.2f")
    if result is not None:
        notes.append(f"Scored {result['queries']:,} of {expected_count:,} queries.")
    if partial:
        notes.append("Sampled queries use the full gallery. Compare full splits for a paper-level difference.")
    notes.append(f"Published results appear in [COMBINER Table {table_no}]({PAPER}).")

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


def matched_combiner(path, context, run_dir=None):
    """Use an explicit result strictly, or discover the matching standard COMBINER run."""
    explicit = path is not None
    if not explicit:
        if run_dir is None or context["method_label"] == "COMBINER":
            return None
        parents = Path(run_dir).resolve().parents
        if (len(parents) < 5 or parents[2].name != "eval"
                or parents[0].name != context["split"] or parents[4].name != context["dataset"]):
            return None
        filename = "official_metrics.json" if context["split"] == "test1" else "metrics.json"
        path = parents[4] / "combiner" / "eval" / context["split"] / filename
        if not path.is_file():
            return None
    path = Path(path)
    result = read_json(path)
    if result.get("method", result.get("method_label")) != "COMBINER":
        raise ValueError(f"Expected a reproduced COMBINER result in {path}.")
    for key in ("dataset", "split", "protocol", "queries", "scope_sha256"):
        if key not in result:
            raise ValueError(f"COMBINER result {path} lacks {key}.")
        if result[key] != context[key]:
            if not explicit:
                print(f"Skipping COMBINER comparison: {path} differs in {key}.", flush=True)
                return None
            raise ValueError(f"COMBINER result {path} has different {key} from the requested evaluation.")
    if context["split"] == "test1":
        if saved_official(path.parent) != result:
            raise ValueError(f"Expected recorded official test1 scores and their matching JSON exports at {path}.")
    _metric_values(context["dataset"], context["split"], result)
    return result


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


def same_retrieval_source(left, right, *, old_attention=False):
    """Compare numerical source identities across compatible evaluator revisions."""
    if not isinstance(left, dict) or not isinstance(right, dict) or set(left) != set(right):
        return False
    if not {"evaluate.py", "report.py"} <= left.keys():
        return False
    # These evaluator revisions share the original ranking code and existing encoder paths.
    # The new adapter has its own source hash, included in its stage and gallery identities.
    report_only_revisions = {
        "e707f3b4dcc854433feb88b31dbaf59b43187f20bd1edb0e3df1df84f62cf4ca",
        "bf59207b979ea715a0b56c3b25a5d9aec317842bc7c8e0d413f8c40502a152c5",
        "16a0f56467c7458c8da229e14fb3cebb3eb9f1868b2d379281c3f83928d4dbc6",
        "aa60f37588eeb438a943ca0a0fd886fcb65f9674e47573ab9a1a407eff3b4f55",
        "d5321c0bff142575d2097c8ab0a1356676877f565b4bbe4843bb08fc8608c76a",
        "c9aab5c902d6b4c4e3ac74f8479645e7c5de88535a020e1d00fe6ebe857ee8f5",
        "0772731dd8c630d8c6786f2ffcc0326f74ce23fce686d67ff1434e774663b007",
        "a4ad32e1faf7460343b2e4289d11f05f469fc32770ef4c5214e3bffacc5c4ddb",
        "7115ad9b0931bb89c789604580a5019f33522fee25991f2b955d6d88d4ee88da",
        "1bf84309d420883306821b4cf985f2e3862ee94cd20bf931e34c8d4a2aa3020e",
    }
    a, b = left["evaluate.py"], right["evaluate.py"]
    same_evaluator = a == b or {a, b} <= report_only_revisions
    # Both output modules consume rankings only after the scoring and shard writes are complete.
    numerical_files = left.keys() - {"evaluate.py", "report.py", "visualize_retrieval.py"}
    if "sr_lka/joint.py" not in left:
        # These revisions retain the same forward path for pre-joint checkpoints.
        legacy_encoder_files = {
            "sr_lka/encoder.py": {"dae02fa1bd0a4de16bebf33bbcf44cafded44e2b6c8a2190b1e0a844396a4277",
                                  "2a368c47b54f727da463468561c5b677196c7f34472480fdf5de8b0823d46941"},
            "sr_lka/model.py": {"27b99501da2db915c722c10542cd66c7ffdfd1a4dd8f30b2c933508006420053",
                                "6c1f1470456b2cf86967264651ccb4a02d2e401469d93ace1cbd871d8978acfa"},
        }
        for name, revisions in legacy_encoder_files.items():
            if name in numerical_files and {left[name], right[name]} <= revisions:
                numerical_files.remove(name)
    if old_attention and (left.get("plain_lora.py"), right.get("plain_lora.py")) == ATTENTION_ADAPTER_REVISIONS:
        # For this migration the explicit attention path selects the same modules, in the same order.
        numerical_files.remove("plain_lora.py")
    return same_evaluator and all(left[k] == right[k] for k in numerical_files)


def matching_native(run_dir):
    """Read the native 2B result from the same experiment, inputs and evaluation setup."""
    run_dir = Path(run_dir).resolve()
    if not (run_dir / "config.json").is_file():
        return None
    config = read_json(run_dir / "config.json")
    if config.get("mode") not in {"full", "lora", "plain_lora", *SR_LKA_LABELS}:
        return None
    # eval/<mode>/<split>/<scope> and eval/base/<split>/<scope> are siblings.
    base_dir = run_dir.parents[2] / "base" / config["split"] / run_dir.name
    if not (base_dir / "config.json").is_file():
        return None
    baseline = read_json(base_dir / "config.json")
    keys = ("dataset", "split", "inputs", "base_model", "torch", "packages", "batch_size", "protocol")
    source = config.get("source")
    adapter_sources = SR_LKA_SOURCES if config["mode"] in SR_LKA_LABELS else ()
    if adapter_sources and isinstance(source, dict) and "sr_lka/joint.py" in source:
        adapter_sources += ("sr_lka/joint.py", "sr_lka/visual_cache.py")
    if adapter_sources and isinstance(source, dict) and "sr_lka/dual_view.py" in source:
        adapter_sources += ("sr_lka/dual_view.py",)
    if adapter_sources and isinstance(source, dict) and "sr_lka/location.py" in source:
        adapter_sources += ("sr_lka/location.py",)
    if adapter_sources and isinstance(source, dict) and "sr_lka/vision_retrieval.py" in source:
        adapter_sources += ("sr_lka/vision_retrieval.py",)
    if config["mode"] == "plain_lora":
        adapter_sources = ("plain_lora.py",)
    if adapter_sources:
        if not isinstance(source, dict) or not all(name in source for name in adapter_sources):
            return None
        # Native embeddings do not execute the adapter. Compare their shared retrieval path.
        source = {name: digest for name, digest in source.items() if name not in adapter_sources}
    if not same_retrieval_source(baseline.get("source"), source):
        return None
    if baseline["mode"] != "base" or any(
        key not in baseline or key not in config or baseline[key] != config[key] for key in keys
    ):
        return None
    if config["split"] == "test1":
        return saved_official(base_dir, strict=False)
    path = base_dir / "metrics.json"
    return read_json(path) if path.is_file() else None


def record_official(run_dir, global_recall, subset_recall):
    context, files = _submissions(run_dir)
    pair_sets = []
    for path, metric in zip(files, ("recall", "recall_subset")):
        payload = read_json(path)
        if (payload["version"], payload["metric"]) != ("rc2", metric):
            raise ValueError(f"Unexpected CIRR submission metadata in {path}.")
        pair_sets.append(payload.keys() - {"version", "metric"})
    if pair_sets[0] != pair_sets[1] or len(pair_sets[0]) != CIRR_COUNTS["test1"]:
        raise ValueError("The two rc2 submissions must contain the same 4,148 query IDs.")
    metrics = dict(zip(CIRR_KEYS, global_recall + subset_recall))
    metrics["mean(R@5,Rs@1)"] = (metrics["R@5"] + metrics["Rs@1"]) / 2
    result = {**context, "source": "CIRR official evaluation",
              "queries": len(pair_sets[0]), "metrics": metrics,
              "submission_sha256": [digest_file(path) for path in files]}
    write_json(run_dir / "official_metrics.json", result)


def render_report(run_dir, context, native=None, reproduced=None):
    result = (saved_official(run_dir) if context["split"] == "test1"
              else read_json(run_dir / "metrics.json"))
    report = comparison(context["dataset"], context["split"], result, context["method_label"],
                        context["partial"], native=native, reproduced=reproduced)
    with atomic_file(run_dir / "comparison.md", "w") as handle:
        handle.write(report)
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Evaluation output directory.")
    parser.add_argument("--combiner-metrics", type=Path, help="COMBINER metrics for the same split and queries.")
    parser.add_argument("--global-recall", nargs=4, type=float, metavar=("R1", "R5", "R10", "R50"))
    parser.add_argument("--subset-recall", nargs=3, type=float, metavar=("RS1", "RS2", "RS3"))
    args = parser.parse_args()
    context = read_json(args.run_dir / "report_context.json")
    if context.get("protocol") != PROTOCOL or not context.get("scope_sha256"):
        parser.error("This result predates the COMBINER protocol. Run evaluation with the current code.")
    if (args.global_recall is None) != (args.subset_recall is None):
        parser.error("Pass both official recall lists together.")
    reproduced = matched_combiner(args.combiner_metrics, context, args.run_dir)
    if args.global_recall is not None:
        for recalls in (args.global_recall, args.subset_recall):
            if not all(0 <= value <= 100 for value in recalls) or recalls != sorted(recalls):
                parser.error("Enter official percentages in increasing cutoff order, each between 0 and 100.")
        record_official(args.run_dir, args.global_recall, args.subset_recall)
    render_report(args.run_dir, context, matching_native(args.run_dir), reproduced)


if __name__ == "__main__":
    main()
