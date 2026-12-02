"""Render fixed validation queries from the same ranking records used for recall."""

from itertools import islice, zip_longest
import random
from textwrap import fill

from PIL import Image, ImageOps

from runtime import atomic_file, read_json


def example_indices(bench):
    """Sample up to six queries, alternating categories before inspecting any scores."""
    rng = random.Random(42)
    groups = []
    for category in bench.galleries:
        indices = [i for i, query in enumerate(bench.queries) if query.category == category]
        groups.append(rng.sample(indices, k=min(6, len(indices))))
    rounds = (idx for group in zip_longest(*groups) for idx in group if idx is not None)
    return list(islice(rounds, 6))


def native_examples(bench, indices, directory):
    """Load only those precomputed native shards containing a displayed query."""
    batch_size = read_json(directory / "config.json")["batch_size"]
    shards = {}
    selected = {}
    for i in indices:
        start = (i // batch_size) * batch_size
        if start not in shards:
            end = min(start + batch_size, len(bench.queries))
            shards[start] = read_json(directory / "rankings" / f"{start:06d}-{end:06d}.json")
        row = shards[start][i - start]
        q = bench.queries[i]
        if (row["key"], row["category"]) != (q.key, q.category):
            raise ValueError(f"Native ranking differs from the validation query {q.key} in {directory}.")
        selected[i] = row
    return selected


def write_retrieval_examples(bench, mode, records, path, native_dir):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    indices = example_indices(bench)
    native = native_examples(bench, indices, native_dir) if native_dir else {}
    columns = 4 if native else 3
    names = {"base": "Native", "lora": "LoRA", "plain_lora": "Plain LoRA", "full": "Full method",
             "frozen_adapter": "Plain adapter", "semantic_change": "Semantic change"}
    captions = []
    heights = []
    for i in indices:
        q = bench.queries[i]
        heading = fill(f"Query {q.key}  ·  {q.caption}", width=27 * columns)
        captions.append(heading)
        heights.extend([0.28 * (heading.count("\n") + 1), 2.35])

    title = f"{bench.dataset.upper() if bench.dataset == 'cirr' else 'FashionIQ'} validation retrieval"
    with plt.rc_context({"font.family": "DejaVu Sans", "text.parse_math": False}):
        fig = plt.figure(figsize=(3.0 * columns, sum(heights) + 1.1), layout="constrained")
        try:
            fig.suptitle(title + "  ·  Full-gallery target ranks", fontsize=15, fontweight="bold")
            grid = fig.add_gridspec(len(heights), columns, height_ratios=heights)
            for n, i in enumerate(indices):
                q = bench.queries[i]
                caption_ax = fig.add_subplot(grid[2 * n, :])
                caption_ax.set_axis_off()
                caption_ax.text(0, 0.5, captions[n], va="center", fontsize=10)
                panels = [("Reference", q.reference), ("Labeled target", q.target)]
                predictions = ([("Native", native[i])] if native else []) + [(names[mode], records[i])]
                for name, row in predictions:
                    panels.append((f"{name} top-1  ·  target #{row['global_rank']}", row["global_top1"]))
                for j, (label, image_id) in enumerate(panels):
                    ax = fig.add_subplot(grid[2 * n + 1, j])
                    with Image.open(bench.image_paths[image_id]) as original:
                        thumbnail = ImageOps.exif_transpose(original).convert("RGB")
                        thumbnail.thumbnail((384, 384), Image.Resampling.LANCZOS)
                        ax.imshow(thumbnail)
                    ax.set_title(f"{label}\n{image_id}", fontsize=9)
                    ax.set_axis_off()
            with atomic_file(path, "wb") as handle:
                fig.savefig(handle, format="png", dpi=125)
        finally:
            plt.close(fig)
    print(f"Validation retrieval examples ({len(indices)} queries): {path}", flush=True)
