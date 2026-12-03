"""Measure how the frozen query changes a fixed reference-selected comparison on full val."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, scope_signature
from runtime import atomic_file, read_json, write_json
from sr_lka.math_val_cache import load_val_features


BINS = ("nonpositive_shift", "helped_but_insufficient", "overcame_appearance")
HEADS = ("math_free_batch", "math_free_gallery", "math_plane_batch", "math_plane_gallery")


def nearest_candidates(bench, images):
    known = defaultdict(set)
    for q in bench.queries:
        known[q.reference].add(q.target)
    selected = {}
    for category, names in bench.galleries.items():
        vectors = np.stack([images[name] for name in names])
        cols = {name: i for i, name in enumerate(names)}
        references = sorted({q.reference for q in bench.queries if q.category == category})
        for a, b in tqdm(list(shards(len(references), 64)), desc=f"Reference neighbors ({category})"):
            batch = references[a:b]
            scores = vectors[[cols[ref] for ref in batch]] @ vectors.T
            for j, ref in enumerate(batch):
                blocked = {ref} | known[ref]
                scores[j, [cols[name] for name in blocked if name in cols]] = -np.inf
                # Break exact ties by the original gallery order.
                col = scores[j].argmax()
                if not np.isfinite(scores[j, col]):
                    raise ValueError(f"No eligible candidate for {category}/{ref}")
                selected[category, ref] = names[col]
    return [selected[q.category, q.reference] for q in bench.queries]


def conditional_rates(queries, challenge, masks):
    # Sample whole references, including all queries in categories sharing the same image.
    _, inverse = np.unique([q.reference for q in queries], return_inverse=True)
    grouped = np.zeros((inverse.max()+1, 1 + len(BINS)), dtype=int)
    np.add.at(grouped, inverse, np.column_stack((challenge, masks)))
    total = grouped.sum(axis=0)
    if total[0] == 0:
        raise ValueError("No queries where the reference ranks the distractor above the target")
    rng = np.random.default_rng(42)
    rates = []
    for _ in range(40):
        indices = rng.integers(0, len(grouped), size=(50, len(grouped)))
        counts = grouped[indices].sum(axis=1)
        if not counts[:, 0].all():
            raise ValueError("Bootstrap sample with no qualifying query")
        rates.append(100 * counts[:, 1:] / counts[:, :1])
    lo, hi = np.quantile(np.concatenate(rates), [0.025, 0.975], axis=0)
    return {label: dict(queries=int(total[i+1]), percent=float(100 * total[i+1] / total[0]),
                        ci95_percent=[float(lo[i]), float(hi[i])]) for i, label in enumerate(BINS)}


def comparison(bench, dataset_root, head, delta, base_margin, challenge, masks, val_identity):
    path = dataset_root / head / "eval/math_head/val/all"
    if not (path / "metrics.json").is_file():
        return dict(state="no_complete_validation"), None
    cfg = read_json(path / "config.json")
    tr = read_json(dataset_root / head / "train/math_head/config.json")
    stats = read_json(path / "metrics.json")
    if (cfg["run"] != head or cfg["dataset"] != bench.dataset or cfg["split"] != "val"
            or cfg["scope_sha256"] != scope_signature(bench) or cfg["val_features"] != val_identity
            or stats["queries"] != bench.total_queries or stats["partial"] or stats["protocol"] != PROTOCOL
            or stats["scope_sha256"] != cfg["scope_sha256"] or tr["limit"] != 0):
        raise ValueError(f"Unmatched full validation, training scope or gallery for {head}")
    margin = np.empty(len(bench.queries), dtype=np.float64)
    for a, b in shards(len(margin), tr["global_batch"]):
        file = shard_file(path / "queries", a, b, "pt")
        part = torch.load(file, weights_only=True, map_location="cpu")
        if part["ids"] != [q.key for q in bench.queries[a:b]] or tuple(part["vectors"].shape) != delta[a:b].shape:
            raise ValueError(f"Validation query shard does not match its annotations: {file}")
        vec = normalized_features(part["vectors"]).astype(np.float64)
        margin[a:b] = np.einsum("ij,ij->i", vec, delta[a:b])
    result = {}
    for label, subset in {"all_val": np.ones_like(challenge), "appearance_preferred": challenge,
                          **{name: masks[:, i] for i, name in enumerate(BINS)}}.items():
        old = base_margin[subset] > 0
        new = margin[subset] > 0
        result[label] = dict(queries=int(subset.sum()), base_correct=int(old.sum()), head_correct=int(new.sum()),
                             fixed=int((~old & new).sum()), broken=int((old & ~new).sum()),
                             median_margin_change=float(np.median(margin[subset] - base_margin[subset])) if len(old) else None)
    return dict(state="complete", adapter=cfg["adapter_sha256"], groups=result), margin


def analyze(args, dataset, directory):
    bench = load_split(args.data_root, dataset, "val")
    q0, _, gallery, meta = load_val_features(args.output_root, dataset, bench)
    images = {key: vec.numpy() for key, vec in gallery.items()}
    candidates = nearest_candidates(bench, images)
    n = len(bench.queries)
    q0 = normalized_features(q0)
    d = np.empty(n)
    e = np.empty(n)
    margin = np.empty(n)
    delta = np.empty(q0.shape, dtype=np.float64)
    for a, b in shards(n, 128):
        rows = bench.queries[a:b]
        r = np.stack([images[q.reference] for q in rows]).astype(np.float64)
        t = np.stack([images[q.target] for q in rows]).astype(np.float64)
        distractor = np.stack([images[name] for name in candidates[a:b]]).astype(np.float64)
        delta[a:b] = t - distractor
        query = q0[a:b].astype(np.float64)
        d[a:b] = -np.einsum("ij,ij->i", r, delta[a:b])
        e[a:b] = np.einsum("ij,ij->i", query-r, delta[a:b])
        margin[a:b] = np.einsum("ij,ij->i", query, delta[a:b])
    reconstruction_error = float(np.max(np.abs((e-d) - margin)))
    if reconstruction_error > 1e-10:
        raise ValueError(f"Failed to reconstruct the Base margin: {reconstruction_error}")
    challenge = d > 0
    masks = challenge[:, None] & np.column_stack((e <= 0, (e > 0) & (e <= d), e > d))
    if not np.array_equal(masks.sum(1), challenge.astype(int)):
        raise ValueError("Response categories do not partition the appearance-preferred queries")
    summary = conditional_rates(bench.queries, challenge, masks)
    heads, margins = {}, {}
    for head in args.heads:
        heads[head], values = comparison(bench, args.output_root / dataset, head, delta,
                                         margin, challenge, masks, meta["config_sha256"])
        if values is not None:
            margins[head] = values
    records = [dict(key=q.key, category=q.category, reference=q.reference, target=q.target, candidate=candidates[i],
                    D=float(d[i]), E=float(e[i]), base_margin=float(margin[i]),
                    head_margins={key: float(values[i]) for key, values in margins.items()})
               for i, q in enumerate(bench.queries)]
    report = dict(dataset=dataset, split="val", protocol=PROTOCOL, scope_sha256=scope_signature(bench),
                  val_cache_sha256=meta["config_sha256"], queries=n, references=len({q.reference for q in bench.queries}),
                  appearance_preferred=int(challenge.sum()), appearance_preferred_percent=float(100*challenge.mean()),
                  reconstruction_error=reconstruction_error, bins=summary, heads=heads, records=records,
                  bootstrap=dict(draws=2000, seed=42, cluster="reference image", weighting="one vote per query"),
                  interpretation="The candidate is the independent reference embedding's nearest eligible neighbor in the official category gallery, excluding the reference and all targets annotated for that reference across validation queries. Validation labels are used only for this diagnostic. D=r·(n−t); E=(q0−r)·(t−n); E−D=q0·(t−n). Percentages are conditional on D>0. Pairwise preference changes are descriptive, not causal instruction effects or full-gallery Recall.")
    write_json(directory / f"{dataset}.json", report)
    print(f"{dataset} | D>0: {int(challenge.sum())}/{n} | "
          + " | ".join(f"{k} {v['percent']:.2f}%" for k, v in summary.items()), flush=True)
    return report


def plot(reports, directory):
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    fig.subplots_adjust(left=0.04, right=0.98, bottom=0.27, top=0.75)
    xs = np.arange(3)
    for i, (r, color, marker) in enumerate(zip(reports, ("#0F4D92", "#A45328"), ("o", "s"))):
        centers = xs + (i - (len(reports)-1)/2)*0.13
        for j, key in enumerate(BINS):
            m = r["bins"][key]
            ax.plot([centers[j]]*2, m["ci95_percent"], lw=2, color=color)
            ax.plot(centers[j], m["percent"], marker=marker, color=color, ms=6)
        name = {"fashioniq": "FashionIQ", "cirr": "CIRR"}[r["dataset"]]
        ax.plot([], [], color=color, marker=marker, label=f"{name} ({r['appearance_preferred']:,}/{r['queries']:,} queries)")
    ax.set(xticks=xs, xticklabels=["No positive shift\nE ≤ 0", "Helpful but insufficient\n0 < E ≤ D", "Target overtakes neighbor\nE > D"],
           ylim=(0, 100), yticks=[0, 25, 50, 75, 100], ylabel="Queries (%)", xlim=(-0.45, 2.45))
    ax.tick_params(axis="x", length=0, pad=6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.28), ncol=2, frameon=False)
    fig.suptitle("When the reference prefers a visual neighbor over the target", x=0.05, ha="left", y=0.98,
                 fontsize=16, fontweight="bold")
    fig.text(0.04, 0.06, "D is the target's initial deficit. E is the change in its pairwise margin after adding the edit.\n"
             "Percentages condition on D > 0. Intervals resample whole reference images (2,000 draws).", fontsize=9, color="#475564")
    for ext in ("pdf", "png"):
        with atomic_file(directory / f"visual_competition.{ext}", "wb") as out:
            fig.savefig(out, format=ext, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=("fashioniq", "cirr"), default=["fashioniq", "cirr"])
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--heads", nargs="*", choices=HEADS, default=list(HEADS))
    args = parser.parse_args()
    if len(set(args.datasets)) != len(args.datasets):
        parser.error("Each dataset may appear only once")
    directory = args.output_root / "math_exploration_1203/visual_competition"
    reports = [analyze(args, ds, directory) for ds in args.datasets]
    plot(reports, directory)
    print(f"Wrote {directory}")


if __name__ == "__main__":
    main()
