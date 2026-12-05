"""Score a shortlist with a frozen joint (reference, edit, candidate) reader and rerank with it.

Motivation under test: every archived score is a function of separately encoded images. A shortlist
reranker sees the reference and the candidate in one forward pass, so it can compare the two states
along the requested edit instead of comparing two summaries. This script measures whether that
extra channel changes the order of near-duplicate candidates, before any training is spent.

Outputs (relative to --runs):
    _checks/verify_teacher/{dataset}/{split}/{tag}/scores/*.pt   teacher scores per query block
    _checks/verify_teacher/{dataset}/{split}/{tag}/summary.json  metrics per arm on the same queries
"""

import argparse
from pathlib import Path
import runpy

import numpy as np
import torch
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import rank_query, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.features import load_tensor


INSTRUCTION = ("The query contains a reference image and a request to change it. Judge whether the "
               "document image is the result of applying the requested change to the reference image.")
PRIMARY = {"fashioniq": "R@10", "cirr": "mean(R@5,Rs@1)"}


def load_base(args):
    source = args.runs / "_checks/verify_scores" / args.dataset / args.split
    report = read_json(source / "metrics.json")
    if not report["released_rankings_exact"] or report["topk"] < args.topk:
        raise ValueError("Run sr_lka.verify.scores first: base scores must replay the released archive")
    return source, report, np.load(source / "scores.npz")


def chosen_queries(args, categories):
    """Deterministic stratified subset; --limit-queries 0 keeps every labelled query."""
    if args.limit_queries <= 0:
        return np.arange(len(categories))
    rng = np.random.default_rng(42)
    picked = []
    for category in sorted(set(categories.tolist())):
        rows = np.flatnonzero(categories == category)
        take = min(len(rows), max(1, round(args.limit_queries * len(rows) / len(categories))))
        picked.extend(rng.permutation(rows)[:take].tolist())
    return np.asarray(sorted(picked))


def shortlists(args, bench, dense, rows, categories):
    """Top-K candidate columns per query, with the reference column removed."""
    tables = {}
    for category in sorted(set(categories.tolist())):
        names = dense[f"names/{category}"].tolist()
        position = {n: i for i, n in enumerate(names)}
        selected = np.asarray([i for i in rows if categories[i] == category])
        score = dense[f"scores/{category}"][selected].astype(np.float32)
        for i, row in enumerate(selected):
            score[i, position[bench.queries[row].reference]] = -np.inf
        order = np.argsort(-score, axis=1, kind="stable")[:, :args.topk]
        tables[category] = dict(rows=selected, score=score, order=order, names=names, position=position)
    return tables


class Reader:
    """Official Qwen3-VL reranker wrapper; local file paths are accepted directly."""

    def __init__(self, path, script, max_pixels):
        spec = runpy.run_path(str(path / script))
        # The official wrapper keeps the checkpoint dtype and pads on the left for terminal-token logits.
        self.rerank = spec["Qwen3VLReranker"](model_name_or_path=str(path), max_length=4096,
                                              max_pixels=max_pixels)

    def __call__(self, bench, query, names, size):
        pairs = [self.rerank.format_mm_instruction(query_text=query.caption,
                                                  query_image=str(bench.image_paths[query.reference]),
                                                  doc_image=str(bench.image_paths[name]),
                                                  instruction=INSTRUCTION) for name in names]
        values = []
        for i, j in shards(len(pairs), size):
            batch = self.rerank.tokenize(pairs[i:j]).to(self.rerank.model.device)
            values.extend(self.rerank.compute_scores(batch))
        return np.asarray(values, dtype=np.float32)


@torch.inference_mode()
def score_shortlists(args, bench, tables, rank, world, device, dest):
    """Teacher relevance for every shortlisted candidate, cached per query block."""
    flat = [int(row) for category in sorted(tables) for row in tables[category]["rows"]]
    flat.sort()
    flat = np.asarray(flat)
    reader = None
    for a, b in tqdm(list(shards(len(flat), args.block, rank, world)),
                     desc="Score shortlists with the frozen joint reader", disable=rank != 0):
        path = shard_file(dest / "scores", a, b, "pt")
        if path.is_file():
            continue
        if reader is None:
            reader = Reader(args.teacher_path, args.teacher_script, args.max_pixels)
        rows, keys, names, values = [], [], [], []
        for row in flat[a:b]:
            query = bench.queries[int(row)]
            table = tables[query.category]
            local = int(np.flatnonzero(table["rows"] == row)[0])
            candidates = [table["names"][j] for j in table["order"][local]]
            rows.append(int(row))
            keys.append(query.key)
            names.append(candidates)
            values.append(reader(bench, query, candidates, args.batch_size))
        save_tensor(path, dict(rows=rows, keys=keys, names=names, values=torch.from_numpy(np.stack(values))))
    synchronize()
    collected = {}
    for a, b in shards(len(flat), args.block):
        part = load_tensor(shard_file(dest / "scores", a, b, "pt"))
        if part["rows"] != flat[a:b].tolist():
            raise ValueError(f"Teacher block {a}:{b} covers different queries")
        collected.update({row: value for row, value in zip(part["rows"], part["values"].numpy(), strict=True)})
    return collected


def standardize(value):
    value = np.asarray(value, dtype=np.float32)
    spread = value.std()
    return (value - value.mean()) / (spread if spread > 1e-6 else 1.0)


def reranked(dense, bench, table, category, row, teacher, lam):
    """Add lam * z(teacher) inside the shortlist and rebuild the official ranking record."""
    query = bench.queries[int(row)]
    score = dense[f"scores/{category}"][int(row)].astype(np.float32).copy()
    if lam > 0:
        score[table["order"][int(np.flatnonzero(table["rows"] == row)[0])]] += lam * standardize(teacher)
    return rank_query(query, table["names"], score, table["position"])


def score_of(dataset, record):
    if dataset == "fashioniq":
        return 100.0 if record["global_rank"] <= 10 else 0.0
    return 50.0 * ((record["global_rank"] <= 5) + (record["subset_rank"] <= 1))


def bootstrap(bench, base, arm, repeats=2000):
    """Paired bootstrap over queries; CIRR resamples whole references to respect group structure."""
    delta = np.asarray([score_of(bench.dataset, a) - score_of(bench.dataset, b)
                        for a, b in zip(arm, base, strict=True)], dtype=np.float64)
    groups = {}
    for i, query in enumerate(bench.queries):
        groups.setdefault(query.reference, []).append(i)
    sums = np.asarray([delta[groups[k]].sum() for k in sorted(groups)])
    counts = np.asarray([len(groups[k]) for k in sorted(groups)], dtype=np.float64)
    rng = np.random.default_rng(42)
    draws = np.empty(repeats)
    for i in range(repeats):
        pick = rng.integers(0, len(sums), len(sums))
        draws[i] = sums[pick].sum() / counts[pick].sum()
    return float(delta.mean()), [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


@torch.inference_mode()
def run(args, rank, world, device):
    bench = load_split(args.data_root, args.dataset, args.split)
    source, report, dense = load_base(args)
    categories = dense["categories"]
    rows = chosen_queries(args, categories)
    tables = shortlists(args, bench, dense, rows, categories)
    args.dest = args.runs / "_checks/verify_teacher" / args.dataset / args.split / args.tag
    setup = dict(dataset=args.dataset, split=args.split, topk=args.topk, block=args.block,
                 queries=int(len(rows)), teacher=digest_file(args.teacher_path / args.teacher_script),
                 instruction=INSTRUCTION, base_scores=report["scores"], source=digest_file(Path(__file__)))
    with stage_directory(args.dest, setup, args.clean, rank):
        teacher = score_shortlists(args, bench, tables, rank, world, device, args.dest)
        if rank != 0:
            return
        print(f"queries={len(rows)} topk={args.topk} base={report['metrics']}", flush=True)
        summary = dict(setup=setup, base={}, arms=[])
        for category in sorted(tables):
            table = tables[category]
            base = [reranked(dense, bench, table, category, row, np.zeros(args.topk), 0.0) for row in table["rows"]]
            base_metrics = summarize(args.dataset, base)["metrics"]
            summary["base"][category] = base_metrics
            print(f"base {category:>8} n={len(base):>5}  " +
                  "  ".join(f"{k}={v:.2f}" for k, v in base_metrics.items()), flush=True)
            if len(base) < 40:
                continue
            for lam in args.lambdas:
                arm = [reranked(dense, bench, table, category, row, teacher[int(row)], lam) for row in table["rows"]]
                metrics = summarize(args.dataset, arm)["metrics"]
                mean, interval = bootstrap(bench, base, arm)
                summary["arms"].append(dict(category=category, lam=lam, metrics=metrics,
                                            paired=dict(mean=mean, interval=interval)))
                print(f"lam={lam:>8g} {category:>8}  " + "  ".join(f"{k}={v:.2f}" for k, v in metrics.items())
                      + f"   d{PRIMARY[args.dataset]}={mean:+.2f} [{interval[0]:+.2f},{interval[1]:+.2f}]",
                      flush=True)
        write_json(args.dest / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--split", default="val", choices=("val",))
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--limit-queries", type=int, default=0, help="0 keeps every query; small values are pilots.")
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0, 1e6])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--block", type=int, default=32, help="Queries per cached teacher shard.")
    parser.add_argument("--max-pixels", type=int, default=600 * 32 ** 2)
    parser.add_argument("--tag", default="reranker")
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--teacher-path", type=Path, default=Path("../Qwen/Qwen3-VL-Reranker-2B"))
    parser.add_argument("--teacher-script", default="src/models/qwen3_vl_reranker.py")
    parser.add_argument("--clean", action="store_true")
    cli = parser.parse_args()
    with distributed() as runtime:
        run(cli, *runtime)
