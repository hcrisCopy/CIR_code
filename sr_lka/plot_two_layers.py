"""Plot paired, full-validation effects of layer-14 versus layer-28 edit readouts."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from metrics import PROTOCOL
from runtime import atomic_file, digest_file, read_json, write_json


DATASETS = {
    "fashioniq": ("FashionIQ", "mean(R@10,R@50)", "Mean of R@10 and R@50"),
    "cirr": ("CIRR", "mean(R@5,Rs@1)", "Mean of R@5 and subset R@1"),
}
MEAN_CONTRASTS = (
    ("only14", "plain28", "Layer-14 edit mean", "Layer-28 edit mean"),
    ("repeat28", "plain28", "Two projected layer-28 blocks", "Layer-28 edit mean"),
    ("concat14", "plain28", "Layer 28 + layer 14", "Layer-28 edit mean"),
    ("innovation", "plain28", "Layer 28 + layer-14 residual", "Layer-28 edit mean"),
    ("innovation", "concat14", "Layer 28 + layer-14 residual", "Layer 28 + layer 14"),
    ("innovation", "shuffled", "Layer 28 + layer-14 residual", "Same head, shuffled residual"),
)
TOKEN_CONTRASTS = (
    ("aligned", "late", "Token weights: aligned layer 14", "Layer 28"),
    ("aligned", "shifted", "Token weights: aligned layer 14", "Shifted layer 14"),
)
CONTRASTS = (*MEAN_CONTRASTS, *TOKEN_CONTRASTS)
BLUE, INK, MUTED = "#0F4D92", "#242D36", "#505E69"
TEAL = "#27645C"


def verify_head_costs(costs, budget, dataset):
    fields = ("trainable_parameters", "epochs", "optimizer_steps", "train_queries", "train_gallery")
    first = costs[0]
    if (budget["limit"] != 0 or budget["seed"] != 42 or first["epochs"] != budget["epochs"]
            or first["trainable_parameters"] < 1 or first["optimizer_steps"] < 1
            or any(cost[k] != first[k] for cost in costs for k in fields)):
        raise ValueError(f"Training parameters or update budgets differ within a comparison family: {dataset}")
    return first


def read_effects(root, dataset):
    main = read_json(root / "math_exploration_1203/two_layers/all" / f"{dataset}.json")
    errors = read_json(root / "two_layers_14_28/errors" / f"{dataset}.json")
    token_file = root / "two_layers_14_28/token_pool/all" / f"{dataset}.json"
    if not token_file.is_file():
        raise FileNotFoundError(f"Missing {token_file}. Train the late, aligned, and shifted arms with "
                                f"sr_lka.train_layer_token_pool, then run python -m sr_lka.train_layer_token_pool "
                                f"--dataset {dataset} --compare before plotting.")
    token = read_json(token_file)
    expected = dict(dataset=dataset, split="val", partial=False, protocol=PROTOCOL, seed=42)
    for key, value in expected.items():
        if any(report[key] != value for report in (main, errors, token)):
            raise ValueError(f"Expected matching full validation reports for {dataset}: {key}")
    full = errors["groups"]["complete_validation"]
    if (main["queries"] != errors["queries"] or main["queries"] != full["queries"]
            or main["scope_sha256"] != errors["scope_sha256"] or not main["scope_sha256"]
            or main["reference_count"] != full["distinct_references"]
            or main["draws"] != errors["bootstrap_draws"] or main["draws"] < 2
            or main["budget"] != errors["training_budget"] or main["budget"]["limit"] != 0):
        raise ValueError(f"Reports disagree in validation population, training budget or bootstrap: {dataset}")
    if (token["scope_sha256"] != main["scope_sha256"] or token["queries"] != main["queries"]
            or token["draws"] != main["draws"] or token["sampling"] != "reference"
            or token["budget"]["train_scope"] != main["budget"]["train_scope"]):
        raise ValueError(f"Per-token comparisons use a different split or bootstrap: {dataset}")
    means = ["only14", "plain28", "repeat28", "concat14", "innovation", "shuffled"]
    verify_head_costs([main["costs"][arm]["head"] for arm in means], main["budget"], dataset)
    timings = [token["readouts"][arm]["timing"] for arm in ("late", "aligned", "shifted")]
    first = verify_head_costs(timings, token["budget"], dataset)
    if (token["budget"]["parameters"] != first["trainable_parameters"]
            or token["budget"]["optimizer_steps"] != first["optimizer_steps"]
            or len({cost["score_parameters"] for cost in timings}) != 1):
        raise ValueError(f"Token-weight scorer parameters or optimizer steps disagree: {dataset}")
    metric = DATASETS[dataset][1]
    rows = []
    for i, (arm, control, _, _) in enumerate(CONTRASTS):
        key = f"{arm}_minus_{control}"
        is_token = i >= len(MEAN_CONTRASTS)
        metrics = token["metrics"] if is_token else main["metrics"]
        sources = (token["comparisons"],) if is_token else (main["comparisons"], full["paired_comparisons"])
        expected_delta = metrics[arm][metric] - metrics[control][metric]
        found = []
        for source in sources:
            if key in source:
                effect = source[key][metric]
                found.append(np.array([effect["delta_pp"], *effect["ci95_pp"]], dtype=float))
        if not found:
            raise ValueError(f"Missing complete paired comparison: {dataset}/{key}")
        point, low, high = found[0]
        if (not np.isfinite(found).all() or low > high or not np.isclose(point, expected_delta, rtol=0, atol=1e-8)
                or any(not np.allclose(found[0], entry, rtol=0, atol=1e-8) for entry in found[1:])):
            raise ValueError(f"Paired interval or point estimate disagrees with its source: {dataset}/{key}")
        rows.append((point, low, high))
    return dict(queries=main["queries"], draws=main["draws"], rows=rows)


def signed(value):
    return f"{value:+.2f}" if abs(value) >= .005 else "0.00"


def draw(results, directory):
    n = len(CONTRASTS)
    draws = {data["draws"] for data in results.values()}
    if len(draws) != 1:
        raise ValueError("Figure panels require the same bootstrap draw count")
    bound = max(abs(value) for result in results.values() for row in result["rows"] for value in row)
    limit = max(0.25, bound * 1.14)
    fig = plt.figure(figsize=(14.2, 8.0), facecolor="white")
    grid = fig.add_gridspec(1, 5, left=.028, right=.986, bottom=.23, top=.80, wspace=.12,
                            width_ratios=(2.7, 1.8, 1.65, 1.8, 1.65))
    labels = fig.add_subplot(grid[0, 0])
    labels.set_ylim(n - .53, -.57)
    labels.set_axis_off()
    fig.text(.028, .944, "Does the layer-14 edit representation improve retrieval?", fontsize=20,
             weight="bold", color=INK, va="center")
    fig.text(.028, .889, "Six contrasts compare edit means. The last two compare token weights in a separate, parameter-matched head.",
             color=MUTED, fontsize=12)
    labels.set_title("Method and comparator", loc="left", pad=12, fontsize=11, color=MUTED)
    labels.axhline(len(MEAN_CONTRASTS)-.5, color="#B8C3C7", lw=.8)
    for i, (_, _, method, control) in enumerate(CONTRASTS):
        labels.text(0, i-.14, method, fontsize=10.4, weight="bold", va="center", color=INK)
        labels.text(0, i+.18, f"vs. {control}", fontsize=9.9, va="center", color=MUTED)
    for j, (dataset, (name, _, score)) in enumerate(DATASETS.items()):
        values = results[dataset]
        ax = fig.add_subplot(grid[0, 1+2*j], sharey=labels)
        table = fig.add_subplot(grid[0, 2+2*j], sharey=labels)
        table.set_axis_off()
        for panel in (ax, table):
            panel.axhline(len(MEAN_CONTRASTS)-.5, color="#B8C3C7", lw=.8, zorder=0)
        ax.axvline(0, color="#747D83", lw=1.1, ls=(0, (3, 3)), zorder=0)
        ax.set(xlim=(-limit, limit), xlabel="Difference (pp)")
        ax.set_title(f"{name}  ·  {values['queries']:,} queries", loc="left", fontsize=12,
                     pad=12, weight="bold", color=INK)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.spines["left"].set_visible(False)
        table.set_title("Difference [95% CI]", loc="left", pad=12, fontsize=10, color=MUTED)
        for i, (point, low, high) in enumerate(values["rows"]):
            color, marker = (BLUE, "o") if i < len(MEAN_CONTRASTS) else (TEAL, "D")
            ax.plot([low, high], [i, i], color=color, lw=2.1, marker="|", ms=8)
            ax.plot(point, i, marker=marker, ms=6.8, markeredgecolor="white", markeredgewidth=.7,
                    color=color, zorder=3)
            table.text(0, i, f"{signed(point)}  [{signed(low)}, {signed(high)}]", fontsize=10.2,
                       color=INK, va="center")
        fig.text(ax.get_position().x0, .125, score, fontsize=10.1, color=INK)
    fig.text(.028, .082, f"Intervals use {next(iter(draws)):,} paired bootstrap resamples of reference images. "
             "Positive values favor the first named method.", fontsize=10, color=MUTED)
    fig.text(.028, .053, "Layer-14 residual = the part of the projected edit features left after predicting them "
             "from the layer-28 query and edit features.", fontsize=10, color=MUTED)
    fig.text(.028, .024, "All three token-pooling arms weight layer-28 values. Shifted layer 14 moves the scoring "
             "features to different positions within the same edit.", fontsize=10, color=MUTED)
    for ext in ("png", "pdf"):
        path = directory / f"full_validation_effects.{ext}"
        with atomic_file(path, "wb") as stream:
            fig.savefig(stream, format=ext, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.12)
        print(f"Wrote {path}", flush=True)
    plt.close(fig)


def querybank_effect(root, dataset):
    from gallery_cache import shard_file, shards
    from sr_lka.probe_pooled_pairs import interval, measures

    source = root / "two_layers_14_28"
    bank = source / "querybank" / dataset
    local = source / "local_pairs" / dataset
    summary_path, biases_path = bank / "summary.json", bank / "candidate_biases.json"
    native_path = local / "summary.json"
    result, records, native = (read_json(p) for p in (summary_path, biases_path, native_path))
    n, draws, seed = 512, 2000, 42
    if (result["dataset"] != dataset or native["dataset"] != dataset or native["split"] != "val"
            or native["limit"] != 0 or native["references"] != n or result["references"] != n
            or result["draws"] != draws or result["seed"] != seed or native["seed"] != seed
            or result["sample_sha256"] != native["sample_sha256"] or result["tau"] != native["tau"]
            or result["tau"] != .1 or result["coefficient"] != 1.
            or result["local_sha256"] != digest_file(native_path)):
        raise ValueError(f"{dataset}: query bank and local scores must use the same 512 validation references")
    instructions = result["bank"]["sample"]
    if len(instructions) != 64 or len({x["reference"] for x in instructions}) != 64:
        raise ValueError(f"{dataset}: expected a bank of 64 distinct training references")
    paths = [shard_file(local / "scores", a, b, "json") for a, b in shards(n, 16)]
    if {p.name: digest_file(p) for p in paths} != result["local_shards_sha256"]:
        raise ValueError(f"{dataset}: native score shards differ from those used for calibration")
    rows = [r for p in paths for r in read_json(p)]
    targets = {t for r in rows for t in r["targets"]}
    biases = {r["image_id"]: r for r in records}
    if (len(rows) != n or len({r["reference"] for r in rows}) != n
            or len({i for r in rows for i in r["ids"]}) != 2*n
            or any(len(r["targets"]) != 2 or r["targets"][0] == r["targets"][1] for r in rows)
            or result["candidates"] != len(records) or len(biases) != len(records) or set(biases) != targets
            or {r["permuted_donor"] for r in records} != targets):
        raise ValueError(f"{dataset}: validation pairs, candidate biases, or shuffled donor IDs do not align")
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=draws) / n
    wins, counts = {}, {}
    for layer in ("l14", "l28"):
        raw = np.asarray([r["scores"][layer + "_local"] for r in rows], dtype=np.float64)
        if raw.shape != (n, 2, 2) or not np.isfinite(raw).all():
            raise ValueError(f"{dataset} {layer}: invalid 2-by-2 score matrices")
        for mode in ("raw", "calibrated", "permuted"):
            scores = raw
            if mode != "raw":
                offsets = [[biases[t if mode == "calibrated" else biases[t]["permuted_donor"]][layer]
                            for t in r["targets"]] for r in rows]
                scores = raw - np.asarray(offsets, dtype=np.float64)[:, None, :]
            if not np.isfinite(scores).all():
                raise ValueError(f"{dataset} {layer}: nonfinite {mode} scores")
            key = f"{layer}_{mode}"
            wins[key] = measures(scores)[0]["both_correct"]
            count = int(wins[key].sum())
            saved = result["methods"][key]
            if (count != saved["both_wins"] or count/n != saved["metrics"]["both_correct"]["mean"]
                    or (mode == "raw" and count != native["methods"][layer + "_local"]["both_wins"])):
                raise ValueError(f"{dataset}: reconstructed wins disagree for {key}")
            counts[key] = dict(both_correct=count, percent=100*count/n)
        for after, before in (("calibrated", "raw"), ("permuted", "raw"), ("calibrated", "permuted")):
            a, b = wins[f"{layer}_{after}"], wins[f"{layer}_{before}"]
            saved = result["comparisons"][f"{layer}_{after}_minus_{before}"]
            if int((a & ~b).sum()) != saved["both_fixed"] or int((~a & b).sum()) != saved["both_broken"]:
                raise ValueError(f"{dataset} {layer}: paired counts disagree for {after} versus {before}")
    a, b = wins["l14_calibrated"], wins["l28_calibrated"]
    delta = a.astype(float) - b.astype(float)
    effect = interval(100*delta, weights)
    fixed = [r["reference"] for r, value in zip(rows, delta, strict=True) if value > 0]
    broken = [r["reference"] for r, value in zip(rows, delta, strict=True) if value < 0]
    if len(fixed) - len(broken) != counts["l14_calibrated"]["both_correct"] - counts["l28_calibrated"]["both_correct"]:
        raise ValueError(f"{dataset}: isolated gains and losses do not reproduce the cross-layer change")
    return dict(references=n, bank_size=len(instructions), seed=seed, draws=draws, methods=counts,
                l14_calibrated_minus_l28_calibrated=dict(delta_pp=effect["mean"], ci95_pp=effect["ci95"],
                    fixed=len(fixed), broken=len(broken), fixed_references=fixed, broken_references=broken),
                sample_sha256=result["sample_sha256"], summary_sha256=digest_file(summary_path),
                candidate_biases_sha256=digest_file(biases_path), local_summary_sha256=result["local_sha256"])


def draw_querybank(results, directory):
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 4.7), sharey=True)
    fig.subplots_adjust(left=.095, right=.99, bottom=.24, top=.69, wspace=.17)
    fig.text(.04, .955, "Two-target diagnostic on paired edit instructions", fontsize=16, weight="bold", color=INK)
    fig.text(.04, .902, "Each dataset contributes 512 validation references. Both edits must select their own target.",
             fontsize=10, color=MUTED)
    styles = (("raw", "Raw", "#D8DFE4", ""), ("calibrated", "Calibrated", BLUE, ""),
              ("permuted", "Shuffled candidate biases", "#FFF4DE", "///"))
    for ax, (ds, result) in zip(axes, results.items(), strict=True):
        for j, (mode, label, fill, hatch) in enumerate(styles):
            values = [result["methods"][f"l{layer}_{mode}"]["percent"] for layer in (14, 28)]
            bars = ax.bar(np.arange(2) + (j-1)*.245, values, .218, label=label,
                          color=fill, edgecolor=INK, linewidth=.7, hatch=hatch)
            ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=9, color=INK)
        ax.set_title(DATASETS[ds][0], loc="left", weight="bold", fontsize=12, pad=5, color=INK)
        ax.set(ylim=(0, 100), xlim=(-.48, 1.48), xticks=[0, 1], xticklabels=["Layer 14", "Layer 28"],
               yticks=[0, 25, 50, 75, 100])
        ax.grid(axis="y", color="#E4E8EB", linewidth=.8)
        ax.set_axisbelow(True)
        e = result["l14_calibrated_minus_l28_calibrated"]
        lo, hi = e["ci95_pp"]
        ax.text(0, -.26, f"Calibrated L14 − L28: {e['delta_pp']:+.1f} pp  [95% CI {lo:+.1f}, {hi:+.1f}]",
                transform=ax.transAxes, fontsize=9.1, color=INK)
        ax.text(0, -.36, f"{e['fixed']} pairs gained  ·  {e['broken']} pairs lost", transform=ax.transAxes,
                fontsize=9.1, color=MUTED)
    axes[0].set_ylabel("Both edits correct (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.032, .878), ncol=3, frameon=False, fontsize=10)
    fig.text(.04, .02, "Calibration uses 64 training instructions. The interval resamples validation references "
             "with the training bank held fixed.", fontsize=9, color=MUTED)
    for ext in ("png", "pdf"):
        path = directory / f"querybank_pair_accuracy.{ext}"
        with atomic_file(path, "wb") as stream:
            fig.savefig(stream, format=ext, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.12)
        print(f"Wrote {path}", flush=True)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--querybank", action="store_true", help="Plot the separate two-target calibration diagnostic")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 1.2, "axes.labelcolor": INK, "xtick.color": INK, "pdf.fonttype": 42})
    if args.querybank:
        directory = args.output_root / "two_layers_14_28/figures"
        results = {ds: querybank_effect(args.output_root, ds) for ds in DATASETS}
        draw_querybank(results, directory)
        path = directory / "querybank_cross_layer.json"
        write_json(path, dict(metric="Both edits must strictly prefer their own annotated target among two candidates.",
                              contrast="Calibrated layer 14 minus calibrated layer 28, per validation reference.",
                              datasets=results))
        print(f"Wrote {path}", flush=True)
        return
    results = {dataset: read_effects(args.output_root, dataset) for dataset in DATASETS}
    draw(results, args.output_root / "two_layers_14_28/figures")


if __name__ == "__main__":
    main()
