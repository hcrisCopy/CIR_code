"""Draw paired full-validation effects and same-reference edit examples from saved scores."""

import argparse
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from PIL import Image, ImageOps

from data import _dataset_directory, load_split
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, scope_signature
from runtime import atomic_file, read_json


DATASETS = {"fashioniq": ("FashionIQ", "mean(R@10,R@50)"), "cirr": ("CIRR", "mean(R@5,Rs@1)")}
ARMS = (
    ("Conditional edit text", "Shuffled edit text", "real_text", "shuffled_text"),
    ("Predictable directions", "Residual PCA", "predictable_gev", "target_residual_pca"),
    ("Contrastive edit PCA", "Edit PCA", "contrastive_pca", "edit_pca"),
    ("Local reference readout", "Random neighbors", "local_reference", "local_random"),
    ("Spherical transfer", "Chord transfer", "sphere_transfer", "chord_transfer"),
)
BLUE, INK, GRAY = "#0F4D92", "#222E39", "#546472"
GREEN, RED = "#176556", "#9A3E2C"


def save(fig, directory, name):
    for suffix in ("png", "pdf"):
        path = directory / f"{name}.{suffix}"
        with atomic_file(path, "wb") as stream:
            fig.savefig(stream, format=suffix, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.15)
        print(f"Wrote {path}", flush=True)
    plt.close(fig)


def read_effects(root, dataset, bench):
    folder = root / dataset / "main/analysis/sr_lka/math-directions/val-fitall-rank32-ridge1"
    cfg, data = read_json(folder / "config.json"), read_json(folder / "summary.json")
    if (cfg["dataset"] != dataset or cfg["scope"] != "val" or not cfg["fit_all"]
            or cfg["protocol"] != PROTOCOL or cfg["scope_sha256"] != scope_signature(bench)
            or data["scope"] != "val" or data["dataset"] != dataset
            or data["evaluated"] != bench.total_queries or data["nfit"] != cfg["official_train_queries"]):
        raise ValueError(f"Expected the complete validation result after fitting all training queries: {folder}")
    key = DATASETS[dataset][1]
    scores = {name: val["metrics"][key] for name, val in data["metrics"].items()}
    points = []
    for _, _, method, control in ARMS:
        delta = data["comparisons"][f"{method}_minus_{control}"][key]
        lo, hi = delta["ci95_pp"]
        estimate = delta["delta_pp"]
        if not (lo <= hi and np.isfinite([lo, hi, estimate]).all()
                and np.isclose(estimate, scores[method] - scores[control], atol=1e-8)):
            raise ValueError(f"Inconsistent scores or effect in {dataset}/{method}")
        points.append((estimate, lo, hi, scores[method], scores[control]))
    return points, scores


def performance_figure(data, benches, directory):
    fig = plt.figure(figsize=(13.5, 5.8))
    fig.subplots_adjust(left=0.03, right=0.98, top=0.77, bottom=0.25)
    grid = fig.add_gridspec(1, 5, width_ratios=[2.4, 2.35, 1.7, 2.35, 1.7], wspace=0.13)
    labels = fig.add_subplot(grid[0])
    labels.axis("off")
    labels.set_ylim(4.6, -0.65)
    for y, (name, control, _, _) in enumerate(ARMS):
        labels.text(0, y - 0.10, name, fontsize=11, weight="bold", color=INK, va="center")
        labels.text(0, y + 0.20, f"vs. {control}", fontsize=9, color=GRAY, va="center")
    fig.text(0.03, 0.95, "Five mathematical readouts on frozen Base embeddings",
             size=20, color=INK, weight="bold")
    fig.text(0.03, 0.89, "Full validation galleries  •  Positive differences favor the method over its matched control.",
             size=11, color=GRAY)
    bound = max(abs(v) for points, _ in data.values() for row in points for v in row[:3])
    lim = max(0.3, 1.12 * bound)
    for j, (ds, (title, _)) in enumerate(DATASETS.items()):
        points, _ = data[ds]
        forest = fig.add_subplot(grid[2*j + 1], sharey=labels)
        table = fig.add_subplot(grid[2*j + 2], sharey=labels)
        table.axis("off")
        for y, (delta, lo, hi, value, control) in enumerate(points):
            forest.plot([lo, hi], [y, y], color=BLUE, lw=2.0, marker="|", ms=7)
            forest.plot(delta, y, marker="o", markersize=6.5, color=BLUE)
            table.text(0.26, y, f"{value:.2f}", ha="center", va="center", color=INK, fontsize=11)
            table.text(0.78, y, f"{control:.2f}", ha="center", va="center", color=GRAY, fontsize=11)
        forest.axvline(0, ls=(0, (3, 3)), color=GRAY, lw=0.9, zorder=0)
        forest.set(xlim=(-lim, lim), xlabel="Difference (pp)")
        forest.xaxis.set_major_locator(MaxNLocator(nbins=4))
        forest.tick_params(axis="y", left=False, labelleft=False)
        forest.spines["left"].set_visible(False)
        forest.set_title(f"{title}  ·  {benches[ds].total_queries:,} queries", loc="left",
                         color=INK, fontsize=12, fontweight="bold", pad=10)
        for x, heading in [(0.26, "Method"), (0.78, "Control")]:
            table.text(x, 1.01, heading, transform=table.transAxes, fontsize=10, color=GRAY, ha="center")
    fig.text(0.03, 0.148, "Absolute validation scores for reference queries", fontsize=11, weight="bold", color=INK)
    for j, ds in enumerate(DATASETS):
        scores = data[ds][1]
        fig.text(0.03 + 0.50*j, 0.10, f"{DATASETS[ds][0]}    Base  {scores['frozen_base']:.2f}      "
                 f"2q − r  {scores['edit_extrapolation']:.2f}      Query + reference ridge  {scores['query_reference']:.2f}",
                 fontsize=10, color=INK)
    fig.text(0.03, 0.024, "95% percentile intervals from 2,000 paired reference-image resamples.  "
             "Score = mean(R@10, R@50) on FashionIQ, mean(R@5, subset R@1) on CIRR.",
             fontsize=9, color=GRAY)
    save(fig, directory, "math_val_comparison")


def read_cases(root, ds, bench, size):
    path = root / ds / f"lk_paired/analysis/sr_lka/val-edit-pairs-n{size}"
    cfg, stats = read_json(path / "config.json"), read_json(path / "summary.json")
    if (cfg["dataset"], cfg["split"], cfg["protocol"], cfg["scope"]) != (ds, "val", PROTOCOL, scope_signature(bench)):
        raise ValueError(f"Pair scores do not match the local validation split: {path}")
    n = stats["coverage"]["sampled_references"]
    rows = [row for a, b in shards(n, cfg["batch_size"] // 2)
            for row in read_json(shard_file(path / "scores", a, b, "json"))]
    if len(rows) != n or [r["ids"] for r in rows] != cfg["selected"]:
        raise ValueError(f"Missing or reordered case rows in {path}")
    found = {}
    outcomes = stats["comparisons"]["paired_minus_control"]
    for tag, before, after, total_key in (("Corrected", False, True, "fixed_both"), ("Regressed", True, False, "broken_both")):
        pool = [r for r in rows if all(r["correct"]["control"]) == before and all(r["correct"]["paired"]) == after]
        if len(pool) != outcomes[total_key]:
            raise ValueError(f"Counts disagree for {tag} cases in {ds}")
        chosen = min(pool, key=lambda row: tuple(row["ids"])) if pool else None
        found[tag] = (chosen, len(pool), n)
    return found


def raw_captions(data_root, ds, bench, ids):
    query_lookup = {q.key: q for q in bench.queries}
    captions = {}
    if ds == "cirr":
        folder = _dataset_directory(data_root, "CIRR", "cirr_dataset")
        for row in read_json(folder / "cirr/captions/cap.rc2.val.json"):
            key = str(row["pairid"])
            if key in ids:
                if (row["reference"], row["target_hard"]) != (query_lookup[key].reference, query_lookup[key].target):
                    raise ValueError(f"Original annotation IDs disagree for {ds}/{key}")
                captions[key] = row["caption"]
    else:
        folder = _dataset_directory(data_root, "FashionIQ", "fashionIQ_dataset")
        for category in {query_lookup[key].category for key in ids}:
            records = read_json(folder / "captions" / f"cap.{category}.val.json")
            for i, row in enumerate(records):
                key = f"{category}/{i}"
                if key in ids:
                    if (row["candidate"], row["target"]) != (query_lookup[key].reference, query_lookup[key].target):
                        raise ValueError(f"Original annotation IDs disagree for {ds}/{key}")
                    captions[key] = "  /  ".join(row["captions"])
    if captions.keys() != ids:
        raise ValueError(f"Missing original validation captions for {ds}")
    return captions


def case_figure(root, data_root, benches, size, directory):
    selections = {ds: read_cases(root, ds, bench, size) for ds, bench in benches.items()}
    panels = []
    for ds, items in selections.items():
        ids = {key for row, _, _ in items.values() if row for key in row["ids"]}
        original = raw_captions(data_root, ds, benches[ds], ids)
        for label, (row, count, n) in items.items():
            captions = [textwrap.fill(original[key], width=65, break_long_words=False) for key in row["ids"]] if row else []
            lines = sum(txt.count("\n") + 1 for txt in captions)
            panels.append((ds, label, row, count, n, captions, max(1.9, 0.18 * lines + 1.02)))
    heights = [p[-1] for p in panels]
    height = sum(heights) + 1.9
    fig = plt.figure(figsize=(14.4, height))
    grid = fig.add_gridspec(len(panels), 1, height_ratios=heights,
                            top=1-1.08/height, bottom=0.66/height, left=0.025, right=0.985, hspace=0.13)
    fig.text(0.025, 1-0.35/height, "When two edits share a reference image", fontsize=20, weight="bold", color=INK)
    fig.text(0.025, 1-0.66/height, "Each edit chooses between two annotated targets. Margin = cosine to its own target − cosine to the other target.",
             fontsize=11, color=GRAY)
    for i, (ds, label, row, count, n, captions, _) in enumerate(panels):
        sub = grid[i].subgridspec(2, 4, height_ratios=(0.24, 1), width_ratios=(1, 1, 1, 2.85), hspace=0.06, wspace=0.09)
        heading = fig.add_subplot(sub[0, :])
        heading.axis("off")
        title = "Both edits now correct" if label == "Corrected" else "Lost a previously correct pair"
        heading.text(0, 0.56, f"{DATASETS[ds][0]}    {title}", transform=heading.transAxes,
                     color=GREEN if label == "Corrected" else RED, fontsize=12, weight="bold", va="center")
        info = f"{count} of {n} sampled references" + (f"   ·   Query IDs {' and '.join(row['ids'])}" if row else "")
        heading.text(0.999, 0.56, info, transform=heading.transAxes, color=GRAY, fontsize=9, ha="right", va="center")
        if row is None:
            ax = fig.add_subplot(sub[1, :])
            ax.axis("off")
            ax.text(0, 0.65, "No reference met this selection condition.", color=GRAY)
            continue
        for k, (name, image_id) in enumerate(zip(("Reference", "Target A", "Target B"), [row["reference"], *row["targets"]])):
            ax = fig.add_subplot(sub[1, k])
            ax.axis("off")
            with Image.open(benches[ds].image_paths[image_id]) as source:
                tile = ImageOps.pad(ImageOps.exif_transpose(source).convert("RGB"), (500, 350),
                                    method=Image.Resampling.LANCZOS, color="#F4F5F5")
            ax.imshow(tile)
            ax.set_title(name, fontsize=10, loc="left", pad=3, color=GRAY)
        line_counts = [t.count("\n") + 1 for t in captions]
        text_grid = sub[1, 3].subgridspec(2, 1, height_ratios=[v + 1.2 for v in line_counts], hspace=0.03)
        for k, caption in enumerate(captions):
            ax = fig.add_subplot(text_grid[k])
            ax.axis("off")
            old, new = [row["scores"][m][k][k] - row["scores"][m][k][1-k] for m in ("control", "paired")]
            ax.text(0, 1, f"Edit {'AB'[k]}     Control {old:+.4f}   →   Paired {new:+.4f}",
                    va="top", fontsize=10, color=BLUE, weight="bold")
            ax.annotate(caption, xy=(0, 1), xytext=(0, -14), xycoords="axes fraction", textcoords="offset points",
                        va="top", fontsize=9.3, linespacing=1.18, color=INK, parse_math=False)
    fig.text(0.025, 0.23/height, "Paired adds same-reference supervision to the original SR-LKA control.  "
             "First eligible query-ID pair in lexical order per outcome.  Slashes separate original FashionIQ captions.",
             color=GRAY, fontsize=9)
    save(fig, directory, "paired_edit_cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--pair-sample", type=int, default=512)
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": INK, "xtick.color": GRAY, "pdf.fonttype": 42, "svg.fonttype": "none"})
    benches = {ds: load_split(args.data_root, ds, "val") for ds in DATASETS}
    directory = args.output_root / "math_exploration_1203/figures"
    data = {ds: read_effects(args.output_root, ds, bench) for ds, bench in benches.items()}
    performance_figure(data, benches, directory)
    case_figure(args.output_root, args.data_root, benches, args.pair_sample, directory)


if __name__ == "__main__":
    main()
