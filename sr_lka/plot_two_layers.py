"""Plot paired, full-validation effects of layer-14 versus layer-28 edit readouts."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from metrics import PROTOCOL
from runtime import atomic_file, read_json


DATASETS = {
    "fashioniq": ("FashionIQ", "mean(R@10,R@50)", "Mean of R@10 and R@50"),
    "cirr": ("CIRR", "mean(R@5,Rs@1)", "Mean of R@5 and subset R@1"),
}
CONTRASTS = (
    ("only14", "plain28", "Layer-14 edit mean", "Layer-28 edit mean"),
    ("repeat28", "plain28", "Two projected layer-28 blocks", "Layer-28 edit mean"),
    ("concat14", "plain28", "Layer 28 + layer 14", "Layer-28 edit mean"),
    ("innovation", "plain28", "Layer 28 + layer-14 residual", "Layer-28 edit mean"),
    ("innovation", "concat14", "Layer 28 + layer-14 residual", "Layer 28 + layer 14"),
    ("innovation", "shuffled", "Layer 28 + layer-14 residual", "Same head, shuffled residual"),
)
BLUE, INK, MUTED = "#0F4D92", "#242D36", "#505E69"


def read_effects(root, dataset):
    main = read_json(root / "math_exploration_1203/two_layers/all" / f"{dataset}.json")
    errors = read_json(root / "two_layers_14_28/errors" / f"{dataset}.json")
    expected = dict(dataset=dataset, split="val", partial=False, protocol=PROTOCOL, seed=42)
    for key, value in expected.items():
        if main[key] != value or errors[key] != value:
            raise ValueError(f"Expected matching full validation reports for {dataset}: {key}")
    full = errors["groups"]["complete_validation"]
    if (main["queries"] != errors["queries"] or main["queries"] != full["queries"]
            or main["scope_sha256"] != errors["scope_sha256"] or not main["scope_sha256"]
            or main["reference_count"] != full["distinct_references"]
            or main["draws"] != errors["bootstrap_draws"] or main["draws"] < 2
            or main["budget"] != errors["training_budget"] or main["budget"]["limit"] != 0):
        raise ValueError(f"Reports disagree in validation population, training budget or bootstrap: {dataset}")
    metric = DATASETS[dataset][1]
    rows = []
    for arm, control, _, _ in CONTRASTS:
        key = f"{arm}_minus_{control}"
        expected_delta = main["metrics"][arm][metric] - main["metrics"][control][metric]
        found = []
        for source in (main["comparisons"], full["paired_comparisons"]):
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
    fig = plt.figure(figsize=(14.2, 6.4), facecolor="white")
    grid = fig.add_gridspec(1, 5, left=.028, right=.986, bottom=.235, top=.77, wspace=.12,
                            width_ratios=(2.7, 1.8, 1.65, 1.8, 1.65))
    labels = fig.add_subplot(grid[0, 0])
    labels.set_ylim(n - .53, -.57)
    labels.set_axis_off()
    fig.text(.028, .944, "Does the layer-14 edit representation improve retrieval?", fontsize=20,
             weight="bold", color=INK, va="center")
    fig.text(.028, .875, "Change in the full-validation score when the edit features supplied to the query head change.",
             color=MUTED, fontsize=12)
    labels.set_title("Method and comparator", loc="left", pad=12, fontsize=11, color=MUTED)
    for i, (_, _, method, control) in enumerate(CONTRASTS):
        labels.text(0, i-.14, method, fontsize=10.4, weight="bold", va="center", color=INK)
        labels.text(0, i+.18, f"vs. {control}", fontsize=9.9, va="center", color=MUTED)
    for j, (dataset, (name, _, score)) in enumerate(DATASETS.items()):
        values = results[dataset]
        ax = fig.add_subplot(grid[0, 1+2*j], sharey=labels)
        table = fig.add_subplot(grid[0, 2+2*j], sharey=labels)
        table.set_axis_off()
        ax.axvline(0, color="#747D83", lw=1.1, ls=(0, (3, 3)), zorder=0)
        ax.set(xlim=(-limit, limit), xlabel="Difference (pp)")
        ax.set_title(f"{name}  ·  {values['queries']:,} queries", loc="left", fontsize=12,
                     pad=12, weight="bold", color=INK)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.spines["left"].set_visible(False)
        table.set_title("Difference [95% CI]", loc="left", pad=12, fontsize=10, color=MUTED)
        for i, (point, low, high) in enumerate(values["rows"]):
            ax.plot([low, high], [i, i], color=BLUE, lw=2.1, marker="|", ms=8)
            ax.plot(point, i, marker="o", ms=6.8, markeredgecolor="white", markeredgewidth=.7,
                    color=BLUE, zorder=3)
            table.text(0, i, f"{signed(point)}  [{signed(low)}, {signed(high)}]", fontsize=10.2,
                       color=INK, va="center")
        fig.text(ax.get_position().x0, .125, score, fontsize=10.1, color=INK)
    fig.text(.028, .069, f"Intervals use {next(iter(draws)):,} paired bootstrap resamples of reference images. "
             "Positive values favor the first named method.", fontsize=10, color=MUTED)
    fig.text(.028, .031, "Layer-14 residual = the part of the projected edit features left after predicting them "
             "from the layer-28 query and edit features.", fontsize=10, color=MUTED)
    for ext in ("png", "pdf"):
        path = directory / f"full_validation_effects.{ext}"
        with atomic_file(path, "wb") as stream:
            fig.savefig(stream, format=ext, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.12)
        print(f"Wrote {path}", flush=True)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 1.2, "axes.labelcolor": INK, "xtick.color": INK, "pdf.fonttype": 42})
    results = {dataset: read_effects(args.output_root, dataset) for dataset in DATASETS}
    draw(results, args.output_root / "two_layers_14_28/figures")


if __name__ == "__main__":
    main()
