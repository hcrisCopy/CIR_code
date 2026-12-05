"""Reproduce the archived short-instruction scores and export full candidate score matrices.

The archived short readout blends three terms with two scalars fitted on training references:

    score(q, c) = (1 - w) * <nq, x_c> + w * <tq, tg_c> + alpha * w * <dq, x_c[:2048]>
    dq          = (short_q - long_q) / ||long_q||

`nq` is the native adapter query, `tq`/`tg` the task-instruction word head on both sides, and
`short_q`/`long_q` the terminal vectors under the short and the detailed prompt. This module
rebuilds every term from the packaged weights, asserts the per-query rankings match the released
archive, and writes the candidate scores so later stages can rerank a shortlist without touching
the frozen backbones again.

Outputs (relative to --runs):
    _checks/verify_scores/{dataset}/{split}/scores.npz    per-category dense score matrices
    _checks/verify_scores/{dataset}/{split}/topk.pt       top-K candidates and their base scores
    _checks/verify_scores/{dataset}/{split}/metrics.json  reproduced metrics and parity receipt
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import normalized_features, rank_query, summarize
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.features import load_tensor
from sr_lka.platonic import dual_inference as dual, dual_readout, short_inference as si
from sr_lka.platonic.assignment_inference import prepare_native
from sr_lka.platonic.raw_verify import official_gallery
from sr_lka.platonic.transfer import native_stage


RUN = "sr_lka_short_readout"
TOPK = 64


@torch.inference_mode()
def native_parts(args, bench, rank, world, device):
    """Reuse the published native query shards; keep every guard except the recorded GPU name."""
    stage = native_stage(args)
    formal, cfg, _ = prepare_native(args, bench, stage, rank, world, device)
    adapter = stage / "adapter.pt"
    width = load_tensor(adapter)["model_args"]["rank"]
    gallery = official_gallery(bench, formal.parent / "gallery_cache", cfg, 2048 + width + 1)
    cache = args.runs / "../assets/qwen/native_queries" / args.dataset / "queries"
    cached = read_json(cache / "config.json")
    if rank == 0:
        # `query_cache` also pins the device name, which changes with the rented GPU and does not
        # affect the frozen forward. Everything that identifies the model, inputs or rows stays.
        if (cached["dataset"] != args.dataset or cached["adapter"] != cfg["adapter_sha256"]
                or cached["base_model"] != cfg["base_model"] or cached["batch_size"] != cfg["batch_size"]
                or cached["inputs"] != cfg["inputs"]):
            raise ValueError("Published native query shards were produced by a different model or input set")
    batch = cfg["batch_size"]
    for a, b in shards(len(bench.queries), batch):
        if not shard_file(cache, a, b, "pt").is_file():
            raise FileNotFoundError(f"Missing published native query shard {a}:{b} under {cache}")
        if load_tensor(shard_file(cache, a, b, "pt"))["ids"] != [q.key for q in bench.queries[a:b]]:
            raise ValueError(f"Published native query rows differ at {a}:{b}")
    return formal, cfg, gallery, cache


@torch.inference_mode()
def branches(args, run_dir, bench, rank, world, device):
    """Rebuild the three frozen scoring branches exactly as the released inference does."""
    weights, manifest = si.package(args, run_dir, rank)
    parent = manifest["parent"]
    formal, cfg, gallery, cache = native_parts(args, bench, rank, world, device)
    tokens, long, _ = dual.terminal_evidence(args, bench, cfg, parent, rank, world, device)
    images = F.normalize(gallery[:, :2048].to(device), dim=1)
    visual = si.dino(args, bench, images, parent["dino"], rank, world, device)
    by_name = {n: i for i, n in enumerate(bench.image_paths)}
    refs = torch.tensor([by_name[q.reference] for q in bench.queries], device=device)
    data = SimpleNamespace(gallery=(images, visual), refs=refs)
    task_q, task_g = dual_readout.task_vectors(weights, data, long, tokens,
                                               torch.arange(len(refs), device=device),
                                               torch.arange(parent["train_rows"]), "full_fit")
    if all(v == 0 for v in parent["task_scales"].values()):
        task_g = gallery[:, :2048]
    short, short_sha = si.short_queries(args, run_dir, manifest, bench, rank, world)
    return dict(weights=weights, manifest=manifest, native_dir=formal, config=cfg, cache=cache,
                gallery=gallery, task_q=task_q.cpu(), task_g=task_g.cpu(), short=short,
                long=long.cpu(), short_sha=short_sha)


def category_tables(bench, gallery, task_g):
    position = {n: i for i, n in enumerate(bench.image_paths)}
    tables = {}
    for category, names in bench.galleries.items():
        columns = [position[n] for n in names]
        tables[category] = (normalized_features(gallery[columns]), normalized_features(task_g[columns]),
                            {n: i for i, n in enumerate(names)})
    return tables


def score_matrix(args, bench, parts, rank, world):
    """Return per-category dense scores, ranking records and how many released rows were replayed."""
    manifest, parent = parts["manifest"], parts["manifest"]["parent"]
    w, alpha = parent["task_weight"], manifest["short_fraction"]
    tables = category_tables(bench, parts["gallery"], parts["task_g"])
    # Mirror the released NumPy FP32 norm, batching and multiplication order.
    norm = np.asarray([np.linalg.norm(q) for q in parts["task_q"].numpy()], dtype=np.float32)[:, None]
    dq = (parts["short"] - parts["long"]).numpy() / norm
    if not np.isfinite(dq).all():
        raise ValueError("Invalid normalized short-minus-long correction")
    released = args.runs / args.dataset / RUN / "eval/short_readout" / args.split / "all/rankings"
    batch = parts["config"]["batch_size"]
    dense = {c: np.zeros((len(bench.queries), len(names)), dtype=np.float32)
             for c, names in bench.galleries.items()}
    records, matched = [None] * len(bench.queries), 0
    for a, b in tqdm(list(shards(len(bench.queries), batch, rank, world)),
                     desc="Rebuild short-readout scores", disable=rank != 0):
        queries = bench.queries[a:b]
        native = load_tensor(shard_file(parts["cache"], a, b, "pt"))
        if native["ids"] != [q.key for q in queries]:
            raise ValueError("Native query identity differs from the input query order")
        nq, tq = normalized_features(native["features"]), normalized_features(parts["task_q"][a:b])
        archive = None
        path = shard_file(released, a, b, "json")
        if released.is_dir() and path.is_file():
            archive = read_json(path)
        for category in dict.fromkeys(q.category for q in queries):
            rows = [i for i, q in enumerate(queries) if q.category == category]
            n, t, index = tables[category]
            left, right = nq[rows] @ n.T, tq[rows] @ t.T
            base = left if w == 0 else right if w == 1 else np.float32(1 - w) * left + np.float32(w) * right
            final = base if alpha * w == 0 else base + np.float32(alpha * w) * (dq[a:b][rows] @ t[:, :2048].T)
            dense[category][np.ix_(np.asarray(rows) + a, np.arange(len(index)))] = final
            for j, i in enumerate(rows):
                record = rank_query(queries[i], bench.galleries[category], final[j], index)
                records[a + i] = record
                if archive is not None:
                    if record != archive[i]:
                        raise ValueError(f"Rebuilt ranking differs from the released archive for {queries[i].key}")
                    matched += 1
    synchronize()
    return dense, records, matched


def export(args, dest, bench, dense, parts, records, matched, rank):
    if rank != 0:
        return
    keys = [q.key for q in bench.queries]
    payload = {f"names/{c}": np.asarray(names) for c, names in bench.galleries.items()}
    payload.update({f"scores/{c}": dense[c].astype(np.float16) for c in bench.galleries})
    payload["keys"] = np.asarray(keys)
    payload["categories"] = np.asarray([q.category for q in bench.queries])
    np.savez_compressed(dest / "scores.npz", **payload)
    topk = {}
    for category, names in bench.galleries.items():
        rows = np.flatnonzero(payload["categories"] == category)
        value = dense[category][rows].copy()
        index = {n: i for i, n in enumerate(names)}
        # Hide the reference image: the official protocol never returns it.
        for i, row in enumerate(rows):
            value[i, index[bench.queries[row].reference]] = -np.inf
        order = np.argsort(-value, axis=1, kind="stable")[:, :TOPK]
        topk[f"index/{category}"] = torch.from_numpy(order.astype(np.int32))
        topk[f"value/{category}"] = torch.from_numpy(np.take_along_axis(value, order, axis=1).astype(np.float32))
        topk[f"rows/{category}"] = torch.from_numpy(rows.astype(np.int64))
    save_tensor(dest / "topk.pt", topk)
    metrics = summarize(args.dataset, records)["metrics"]
    report = dict(dataset=args.dataset, split=args.split, queries=len(records), metrics=metrics,
                  task_weight=parts["manifest"]["parent"]["task_weight"],
                  short_fraction=parts["manifest"]["short_fraction"], topk=TOPK,
                  released_rows_checked=matched,
                  released_rankings_exact=bool(matched == len(records)),
                  weights=digest_file(parts["weights"] / "manifest.json"),
                  scores=digest_file(dest / "scores.npz"), source=digest_file(Path(__file__)))
    write_json(dest / "metrics.json", report)
    print(report, flush=True)


@torch.inference_mode()
def run(args, rank, world, device):
    args.output_root, args.run = args.runs, RUN
    bench = load_split(args.data_root, args.dataset, args.split)
    run_dir = args.runs / args.dataset / RUN
    dest = args.runs / "_checks/verify_scores" / args.dataset / args.split
    parts = branches(args, run_dir, bench, rank, world, device)
    setup = dict(dataset=args.dataset, split=args.split, weights=digest_file(parts["weights"] / "manifest.json"),
                 source=digest_file(Path(__file__)), topk=TOPK)
    with stage_directory(dest, setup, args.clean, rank):
        dense, records, matched = score_matrix(args, bench, parts, rank, world)
        export(args, dest, bench, dense, parts, records, matched, rank)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--split", default="val", choices=("val",))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--dino-model", type=Path, default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--clean", action="store_true")
    parser.set_defaults(clean_queries=False)
    cli = parser.parse_args()
    with distributed() as runtime:
        run(cli, *runtime)
