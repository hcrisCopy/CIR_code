"""Test whether the composed score misranks candidates the reference image already excludes.

The frozen composed embedding answers "does this image match the edit". Composed image retrieval
additionally requires that the answer is the same object as the reference, edited. The two
requirements are not the same, and a single cosine cannot separate them: a different object that
matches the edit wording can outrank the true edit of the reference.

Inside one reference the answer is always an image much closer to the reference than the rest of
the gallery, so the identity requirement is measurable without any label. This script adds the
frozen image-only cosine as a calibrated prior in log space,

    s'(c) = s_G(c) + beta * <x_c, x_r>        beta fitted on training references

and reports both datasets on the complete gallery. A reference-shuffled arm holds beta fixed and
breaks the pairing, so any gain cannot come from the prior's overall scale.

Outputs (relative to --runs):
    _checks/verify_locality/{dataset}/{split}/summary.json
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import rank_query, summarize
from runtime import digest_file, read_json, write_json
from sr_lka.features import load_tensor


BETAS = (-1.5, -1.0, -0.8, -0.6, -0.4, -0.3, -0.2, -0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.3)
FOLDS = 5


def gallery_matrix(bench, directory):
    """The frozen image-only embeddings, in benchmark image order."""
    # The shared cache nests one hashed directory per encoder identity.
    if not any(directory.glob("*.pt")):
        nested = sorted(path for path in directory.iterdir() if path.is_dir())
        if len(nested) != 1:
            raise FileNotFoundError(f"Expected exactly one gallery identity under {directory}")
        directory = nested[0]
    ids = list(bench.image_paths)
    blocks = []
    for start, end in shards(len(ids), 32):
        part = load_tensor(shard_file(directory, start, end, "pt"))
        if part["ids"] != ids[start:end]:
            raise ValueError(f"Gallery shard identity differs from the benchmark at {start}:{end}")
        blocks.append(part["features"])
    matrix = torch.cat(blocks)[:, :2048].float().numpy()
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def load_scores(args, bench):
    archive = np.load(args.runs / "_checks/verify_scores" / args.dataset / args.split / "scores.npz")
    return {c: archive[f"scores/{c}"].astype(np.float64) for c in bench.galleries}


def build(bench, scores, gallery):
    position = {n: i for i, n in enumerate(bench.image_paths)}
    rows = []
    for i, query in enumerate(tqdm(bench.queries, desc="Index groups", disable=True)):
        names = bench.galleries[query.category]
        index = {n: j for j, n in enumerate(names)}
        reference = gallery[position[query.reference]]
        columns = np.asarray([position[n] for n in names], dtype=np.int64)
        rows.append(dict(category=query.category, index=index, names=names,
                         score=scores[query.category][i], identity=gallery[columns] @ reference))
    return rows


def evaluate_shortlist(bench, rows, beta, depth):
    """Keep the coarse order, then re-score only the first `depth` candidates with the identity term.

    The coarse ranking decides which images are reachable at all; the identity correction only
    reorders candidates the composed score already retrieved, so recall at large cutoffs cannot be
    destroyed by a prior that mainly separates near-duplicates of the reference.
    """
    records = []
    for query, row in zip(bench.queries, rows, strict=True):
        score = row["score"]
        order = np.argsort(-score, kind="stable")[:depth]
        score = score.copy()
        score[order] = score[order] - beta * row["identity"][order]
        records.append(rank_query(query, row["names"], score, row["index"]))
    return summarize(bench.dataset, records)["metrics"]


def query_loading(args, bench, gallery):
    """How much of each composed query is the reference image itself, measured on the native branch."""
    position = {n: i for i, n in enumerate(bench.image_paths)}
    directory = args.runs / "../assets/qwen/native_queries" / args.dataset / "queries"
    width = read_json(directory / "config.json")["batch_size"]
    features = {}
    for start, end in shards(len(bench.queries), width):
        part = load_tensor(shard_file(directory, start, end, "pt"))
        if part["ids"] != [q.key for q in bench.queries[start:end]]:
            raise ValueError(f"Native query shard identity differs at {start}:{end}")
        block = part["features"][:, :2048].float().numpy()
        block = block / np.linalg.norm(block, axis=1, keepdims=True)
        for offset, row in enumerate(block):
            features[(start + offset)] = row
    loading = []
    for i, query in enumerate(bench.queries):
        loading.append(float(features[i] @ gallery[position[query.reference]]))
    return np.asarray(loading)


def evaluate_adaptive(bench, rows, gamma, loading):
    """Scale the identity demotion by the query's own identity loading instead of one global scalar."""
    records = []
    for query, row, weight in zip(bench.queries, rows, loading, strict=True):
        score = row["score"] - gamma * weight * row["identity"]
        records.append(rank_query(query, row["names"], score, row["index"]))
    return summarize(bench.dataset, records)["metrics"]


def evaluate_class(bench, rows, beta, members):
    """Keep the score budget, move it inside each reference's own identity neighbourhood.

    The nearest `members` images to the reference are exactly the ones where "is this the same
    object" is already settled, so the remaining decision is the edit. Their scores are permuted
    among themselves, which leaves the retrieval budget of the whole gallery untouched.
    """
    records = []
    for query, row in zip(bench.queries, rows, strict=True):
        score = row["score"]
        near = np.argsort(-row["identity"], kind="stable")[:members]
        ranked = near[np.argsort(-(score[near] - beta * row["identity"][near]), kind="stable")]
        fixed = score.copy()
        fixed[ranked] = np.sort(score[near])[::-1]
        records.append(rank_query(query, row["names"], fixed, row["index"]))
    return summarize(bench.dataset, records)["metrics"]


def evaluate(bench, rows, beta, shuffle_seed=None):
    """Rank the complete gallery with the identity prior added; shuffling breaks reference pairing."""
    donors = {}
    if shuffle_seed is not None:
        # Permute references inside a category only; galleries of different categories differ in length.
        rng = np.random.default_rng(shuffle_seed)
        by_category = {}
        for query in bench.queries:
            by_category.setdefault(query.category, set()).add(query.reference)
        first = {}
        for query, row in zip(bench.queries, rows, strict=True):
            first.setdefault(query.reference, row["identity"])
        for category, references in sorted(by_category.items()):
            keys = sorted(references)
            for reference, donor in zip(keys, rng.permutation(keys), strict=True):
                donors[reference] = first[donor]
    records = []
    for query, row in zip(bench.queries, rows, strict=True):
        score = row["score"]
        if beta:
            identity = row["identity"] if shuffle_seed is None else donors[query.reference]
            score = score + beta * identity
        records.append(rank_query(query, row["names"], score.copy(), row["index"]))
    return summarize(bench.dataset, records)["metrics"]


def run(args):
    bench = load_split(args.data_root, args.dataset, args.split)
    gallery = gallery_matrix(bench, args.runs / args.dataset / args.gallery)
    rows = build(bench, load_scores(args, bench), gallery)
    baseline = evaluate(bench, rows, 0.0)
    print("baseline", {k: round(v, 3) for k, v in baseline.items()}, flush=True)
    identity_only = evaluate(bench, rows, 1e9)
    print("identity only", {k: round(v, 3) for k, v in identity_only.items()}, flush=True)
    grid = {}
    for beta in BETAS:
        grid[beta] = evaluate(bench, rows, beta)
        print(f"beta={beta:<5}", {k: round(v, 3) for k, v in grid[beta].items()}, flush=True)
    loading = query_loading(args, bench, gallery)
    print(f"identity loading: mean {loading.mean():.3f} sd {loading.std():.3f}", flush=True)
    adaptive = {}
    for gamma in args.gammas:
        adaptive[gamma] = evaluate_adaptive(bench, rows, gamma, loading)
        print(f"adaptive gamma={gamma}", {k: round(v, 3) for k, v in adaptive[gamma].items()}, flush=True)
    classes = {}
    for members in args.members:
        for beta in args.class_betas:
            classes[f"{members}/{beta}"] = evaluate_class(bench, rows, beta, members)
            print(f"identity class members={members} beta={beta}", {k: round(v, 3) for k, v in classes[f"{members}/{beta}"].items()}, flush=True)
    staged = {}
    for depth in args.depths:
        for beta in args.stage_betas:
            staged[f"{depth}/{beta}"] = evaluate_shortlist(bench, rows, beta, depth)
            print(f"shortlist depth={depth} beta={beta}", {k: round(v, 3) for k, v in staged[f"{depth}/{beta}"].items()}, flush=True)
    shuffled = {b: evaluate(bench, rows, b, shuffle_seed=42) for b in args.shuffle}
    for b, value in shuffled.items():
        print(f"shuffled beta={b}", {k: round(v, 3) for k, v in value.items()}, flush=True)
    dest = args.runs / "_checks/verify_locality" / args.dataset / args.split
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "summary.json", dict(
        dataset=args.dataset, split=args.split, queries=len(bench.queries), baseline=baseline,
        identity_only=identity_only, grid={str(b): v for b, v in grid.items()},
        shuffled={str(b): v for b, v in shuffled.items()}, shortlist=staged,
        adaptive={str(g): v for g, v in adaptive.items()}, classes=classes, loading_stats=[float(loading.mean()), float(loading.std())],
        scores=digest_file(args.runs / "_checks/verify_scores" / args.dataset / args.split / "scores.npz"),
        gallery=args.gallery, source=digest_file(Path(__file__))))
    print("saved", dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="cirr", choices=("fashioniq", "cirr"))
    parser.add_argument("--split", default="val", choices=("val",))
    parser.add_argument("--gallery", default="sr_lka_native_location/eval/sr_lka/val/gallery_cache")
    parser.add_argument("--shuffle", type=float, nargs="*", default=[-0.3])
    parser.add_argument("--members", type=int, nargs="*", default=[4, 8, 16, 32])
    parser.add_argument("--class-betas", type=float, nargs="*", default=[0.05, 0.1, 0.2, 0.3])
    parser.add_argument("--gammas", type=float, nargs="*", default=[0.2, 0.3, 0.4, 0.5, 0.7, 1.0])
    parser.add_argument("--depths", type=int, nargs="*", default=[8, 16, 32, 64])
    parser.add_argument("--stage-betas", type=float, nargs="*", default=[0.1, 0.15, 0.2, 0.3, 0.5])
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    run(parser.parse_args())
