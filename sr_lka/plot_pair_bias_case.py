"""Illustrate the first fixed Base case with a positive assignment but fewer than two independent wins."""

import argparse
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image, ImageOps

from data import load_split
from metrics import PROTOCOL, scope_signature
from runtime import atomic_file, digest_file, read_json
from sr_lka.analyze_pair_bias import sample_id
from sr_lka.math_val_cache import load_val_features
from sr_lka.plot_math import raw_captions
from sr_lka.probe_pooled_pairs import measures, read_vectors, sample_rows


INK, GRAY, BLUE = "#222C35", "#505D67", "#0F4D92"
DATASETS = {"fashioniq": "FashionIQ", "cirr": "CIRR"}


def load_case(args, dataset):
    root = args.output_root / dataset
    bench = load_split(args.data_root, dataset, "val")
    config = root / "main/analysis/sr_lka/math-val-features/config.json"
    native = read_json(config)
    rows, _, signature = sample_rows(root, bench, native)
    report = read_json(args.output_root / "two_layers_14_28/pair_bias" / f"{dataset}.json")
    if (report["dataset"] != dataset or report["split"] != "val" or report["protocol"] != PROTOCOL
            or report["scope_sha256"] != scope_signature(bench) or report["references"] != len(rows)
            or report["sample_sha256"] != signature or report["source"]["native_sha256"] != digest_file(config)):
        raise ValueError(f"The Base diagnostic and original validation sample disagree for {dataset}")
    keys = [sample_id(dataset, row) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Sample identifiers are not unique")
    stats, _ = measures(np.array([row["scores"]["base"] for row in rows], dtype=np.float64))
    eligible = np.flatnonzero(stats["mean_assignment_correct"] & ~stats["both_correct"])
    group = report["methods"]["base"]["groups"]["assignment_positive_not_both"]
    if len(eligible) != group["count"] or not len(eligible):
        raise ValueError(f"Cannot reproduce the number of eligible Base cases for {dataset}")
    i = min(eligible, key=lambda ix: keys[ix])
    row, example = rows[i], group["examples"][0]
    a, b = float(stats["margin_A"][i]), float(stats["margin_B"][i])
    if (example["pair_id"] != keys[i] or example["edits"] != row["captions"]
            or not np.allclose([a, b, (a+b)/2, (a-b)/2], [example[k] for k in ("a", "b", "u", "v")],
                               atol=1e-12, rtol=0)):
        raise ValueError(f"Selected example differs from its original Base scores for {dataset}")
    annotations = raw_captions(args.data_root, dataset, bench, set(row["ids"]))
    captions = [annotations[k] for k in row["ids"]]
    paths = [bench.image_paths[k] for k in (row["reference"], *row["targets"])]
    head_margins = None
    if args.with_plain28:
        run = "math_layers_plain28"
        identity = report["source"]["scored_validation_heads"][run]
        _, _, images, meta = load_val_features(args.output_root, dataset, bench)
        vectors, adapter = read_vectors(root, bench, run, meta)
        if (adapter != identity["checkpoint_sha256"] or
                digest_file(root / run / "eval/math_head/val/all/metrics.json") != identity["val_metrics_sha256"]):
            raise ValueError("Plain layer-28 head differs from the one used in the paired diagnostic")
        scores = np.stack([vectors[k] for k in row["ids"]]) @ np.stack([images[k].numpy() for k in row["targets"]]).T
        head, _ = measures(scores.astype(np.float64)[None])
        head_margins = [float(head[key][0]) for key in ("margin_A", "margin_B")]
    return keys[i], paths, captions, (a, b), head_margins


def choice(index, margin):
    if margin == 0:
        return "tie"
    return ("A", "B")[index if margin > 0 else 1-index]


def draw(path, dataset, key, paths, captions, margins, head):
    lines = [textwrap.wrap(caption, width=65, break_long_words=True, break_on_hyphens=False)
             for caption in captions]
    # Relative row heights use inches, so long original annotations increase figure height.
    heights = [.88, .28, 2.04, .25, *[max(.98 if head else .87, .42+.22*len(words)) for words in lines], .85]
    fig = plt.figure(figsize=(8.8, sum(heights)+.32), facecolor="white")
    grid = fig.add_gridspec(len(heights), 1, left=.045, right=.955, bottom=.025, top=.985,
                            height_ratios=heights, hspace=.04)
    top = fig.add_subplot(grid[0])
    top.set_axis_off()
    choices = [choice(i, m) for i, m in enumerate(margins)]
    if choices[0] == choices[1]:
        title = f"Base chooses target {choices[0]} for both edits"
    else:
        # A zero margin is possible in the fixed group. Keep its tie explicit.
        title = f"Base chooses target {next(x for x in choices if x != 'tie')} once and ties once"
    top.text(0, .87, f"{DATASETS[dataset]}  ·  Validation pair {key}", va="top", fontsize=10, color=GRAY)
    top.text(0, .50, title, va="top", fontsize=18, weight="bold", color=INK)
    header = grid[1].subgridspec(1, 3, wspace=.045)
    tiles = grid[2].subgridspec(1, 3, wspace=.045)
    for j, (name, image_file) in enumerate(zip(("Reference image", "Target A", "Target B"), paths, strict=True)):
        label, ax = fig.add_subplot(header[0, j]), fig.add_subplot(tiles[0, j])
        label.set_axis_off()
        label.text(.5, .5, name, ha="center", va="center", weight="bold", color=INK, fontsize=12)
        with Image.open(image_file) as im:
            tile = ImageOps.pad(ImageOps.exif_transpose(im).convert("RGB"), (660, 505),
                                method=Image.Resampling.LANCZOS, color="#F3F4F4")
        ax.imshow(tile, aspect="equal")
        ax.set_axis_off()
    for i, words in enumerate(lines):
        area = grid[4+i].subgridspec(1, 2, width_ratios=(3.2, 1.12), wspace=.08)
        words_ax, scores_ax = fig.add_subplot(area[0]), fig.add_subplot(area[1])
        for ax in (words_ax, scores_ax):
            ax.set_axis_off()
        letter = "AB"[i]
        annotation = words_ax.text(0, .95, f"Edit {letter}  ·  annotated target {letter}", va="top",
                                   fontsize=11.4, color=INK, weight="bold")
        words_ax.annotate("\n".join(words), xy=(0, 1), xycoords=annotation, xytext=(0, -18),
                          textcoords="offset points", va="top", fontsize=11, color=INK,
                          linespacing=1.25, parse_math=False)
        score = scores_ax.text(0, .95, "Base", fontsize=10.5, va="top", weight="bold", color=BLUE)
        decision = "tie" if choices[i] == "tie" else f"target {choices[i]}"
        scores_ax.annotate(f"{margins[i]:+.4f}  →  {decision}", xy=(0, 1), xycoords=score, xytext=(0, -18),
                           textcoords="offset points", va="top", fontsize=11.2, color=INK)
        if head is not None:
            head_choice = choice(i, head[i])
            description = "tie" if head_choice == "tie" else f"target {head_choice}"
            scores_ax.annotate(f"L28 head  {head[i]:+.4f}\n→ {description}", xy=(0, 1), xycoords=score,
                               xytext=(0, -36), textcoords="offset points", va="top", fontsize=9.2, color=GRAY)
    foot = fig.add_subplot(grid[-1])
    foot.set_axis_off()
    a, b = margins
    foot.text(0, .93, f"Instruction-dependent shift  {(a+b)/2:+.4f}      "
              f"Shared target preference magnitude  {abs(a-b)/2:.4f}", fontsize=10.5, color=INK, va="top")
    foot.text(0, .53, "Margin = cosine to the annotated target minus cosine to the other target.\n"
              "Each choice compares only the two targets shown.", fontsize=9.5, color=GRAY, va="top", linespacing=1.25)
    with atomic_file(path, "wb") as stream:
        fig.savefig(stream, format="png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.12)
    plt.close(fig)
    print(f"Wrote {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["both", *DATASETS], default="both")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--with-plain28", action="store_true", help="Also show the matched layer-28 trained head")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]})
    for ds in (DATASETS if args.dataset == "both" else (args.dataset,)):
        path = args.output_root / "two_layers_14_28/figures" / f"{ds}_pair_example.png"
        draw(path, ds, *load_case(args, ds))


if __name__ == "__main__":
    main()
