"""Plot global score fusion and the query-level effects of matching DINO patches."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np


DATASETS = {
    "fashioniq": ("FashionIQ", "mean(R@10,R@50)", "#16568b", "o"),
    "cirr": ("CIRR", "mean(R@5,Rs@1)", "#855389", "s"),
}
CUTOFFS = {"fashioniq": [("R@10", "global_rank@10"), ("R@50", "global_rank@50")],
           "cirr": [("R@1", "global_rank@1"), ("R@5", "global_rank@5"), ("Subset R@1", "subset_rank@1")]}


def read_summary(checks, study, dataset):
    with (checks / study / dataset / "summary.json").open(encoding="utf-8") as handle:
        return json.load(handle)


def load(checks):
    results = {}
    for ds, (_, metric, _, _) in DATASETS.items():
        audit = read_summary(checks, "platonic_scale_audit", ds)
        local = read_summary(checks, "platonic_local_match", ds)
        grid = audit["fixed_global_grid"]
        alpha = np.array([row["alpha"] for row in grid])
        scores = np.array([row["metrics"][metric] for row in grid])
        ceiling = float(audit["label_aware_bounds"]["best_one_global_linear_primary"])
        if (audit["dataset"] != ds or not np.all(np.diff(alpha) > 0) or alpha[0] != 0 or alpha[-1] != 1
                or np.count_nonzero(np.isclose(alpha, .2)) != 1 or not np.isfinite(scores).all()
                or not np.isfinite(ceiling) or local["native"]["queries"] != grid[0]["queries"]
                or not np.isclose(local["native"]["metrics"][metric], scores[0], rtol=0, atol=1.e-4)):
            raise ValueError(f"Inconsistent fusion grid or validation baseline for {ds}")
        changes = local["arms"]["local"]["changes"]
        if any(changes[key][kind] < 0 for _, key in CUTOFFS[ds] for kind in ("gained", "lost")):
            raise ValueError(f"Invalid recall transitions for {ds}")
        results[ds] = alpha, scores, ceiling, changes
    return results


def draw_fusion(ax, results):
    legend = []
    for ds, (label, _, color, marker) in DATASETS.items():
        alpha, scores, ceiling, _ = results[ds]
        fixed = int(np.flatnonzero(np.isclose(alpha, .2))[0])
        line, = ax.plot(alpha, scores, color=color, marker=marker, markersize=5, linewidth=2.1,
                        markerfacecolor="white", markeredgewidth=1.4, label=label, zorder=3)
        legend.append(line)
        ax.scatter(alpha[fixed], scores[fixed], marker="D", s=50, color=color, edgecolors="white",
                   linewidths=.8, zorder=4)
        ax.axhline(ceiling, color=color, linewidth=1.1, linestyle=(0, (2, 3)), alpha=.85)
        ax.annotate(f"{ceiling:.2f}", (1., ceiling), xytext=(-2, 4), textcoords="offset points",
                    ha="right", color=color, fontsize=10, fontweight="semibold")
    legend.append(Line2D([], [], lw=0, marker="D", markersize=6, color="#48505a", label="4:1 fusion"))
    ax.legend(handles=legend, loc="lower left", fontsize=10, frameon=False, borderaxespad=.45,
              labelspacing=.35, handlelength=1.6)
    ax.set_xlim(-.025, 1.025)
    minimum = min(row[1].min() for row in results.values())
    maximum = max(max(row[1].max(), row[2]) for row in results.values())
    ax.set_ylim(np.floor(minimum / 2) * 2 - 1, np.ceil(maximum / 2) * 2 + 2)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set(xlabel=r"DINO share $\alpha$ in the retrieval score", ylabel="Primary validation score (%)")
    ax.yaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.grid(axis="y", color="#e7e9ea", linewidth=.65)


def draw_transitions(ax, results):
    labels, gained, lost, positions = [], [], [], []
    for ds, (dataset, _, _, _) in DATASETS.items():
        rows = results[ds][3]
        for i, (label, key) in enumerate(CUTOFFS[ds]):
            positions.append(len(positions) + (.6 if ds == "cirr" else 0))
            labels.append(f"{dataset}   {label}" if i == 0 else label)
            gained.append(rows[key]["gained"])
            lost.append(rows[key]["lost"])
    lost_bar = ax.barh(positions, -np.asarray(lost), .57, color="#8f625a", label="Lost hits", zorder=2)
    gain_bar = ax.barh(positions, gained, .57, color="#286b62", label="Gained hits", zorder=2)
    for pos, loss, gain in zip(positions, lost, gained, strict=True):
        ax.text(-loss - 3, pos, str(loss), va="center", ha="right", fontsize=10.5, color="#6f463e")
        ax.text(gain + 3, pos, str(gain), va="center", ha="left", fontsize=10.5, color="#21594f")
    extent = 25 * np.ceil((max(lost + gained) + 19) / 25)
    ax.set_xlim(-extent, extent)
    ax.set_ylim(positions[-1] + .65, -.65)
    ax.set_yticks(positions, labels)
    ax.tick_params(axis="y", length=0, pad=6, labelsize=10.5)
    ax.axvline(0, color="#525c60", lw=1)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#e7e9ea", linewidth=.65)
    ax.xaxis.set_major_locator(MaxNLocator(7, integer=True, symmetric=True))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{abs(x):.0f}"))
    ax.set_xlabel("Number of validation queries")
    ax.legend(handles=[lost_bar, gain_bar], loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2,
              fontsize=10, frameon=False, columnspacing=1.5, handlelength=1.15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    args = parser.parse_args()
    checks = args.runs / "_checks"
    results = load(checks)
    out = checks / "platonic_dino/exports/figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 12, "axes.titlesize": 14, "axes.titleweight": "semibold",
                         "axes.labelsize": 12, "axes.labelpad": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 1.25, "axes.axisbelow": True,
                         "axes.edgecolor": "#485154", "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white"})
    fig, axes = plt.subplots(1, 2, figsize=(11.9, 5.3), gridspec_kw={"width_ratios": [1.12, 1]})
    fig.subplots_adjust(left=.08, right=.985, bottom=.30, top=.87, wspace=.39)
    axes[0].set_title("(a)   Changing the global fusion weight", loc="left", pad=14)
    axes[1].set_title("(b)   Local patch matching", loc="left", pad=14)
    draw_fusion(axes[0], results)
    draw_transitions(axes[1], results)
    fig.text(.08, .10, "Dotted lines give the label-aware ceiling for one weight shared by all queries in each dataset.",
             fontsize=10, color="#434c50")
    fig.text(.08, .055, "FashionIQ averages R@10 and R@50 across categories. CIRR averages R@5 and subset R@1. "
             "Patch gains and losses use Qwen-only SR-LKA as the reference.", fontsize=9.5, color="#434c50")
    for suffix in ("pdf", "png"):
        path = out / f"dino_fusion_and_patch_retrieval.{suffix}"
        fig.savefig(path, dpi=360, bbox_inches="tight", pad_inches=.10)
        print(f"Saved {path}", flush=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
