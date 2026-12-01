"""Evaluate a trained TIP26 COMBINER checkpoint with the published gallery protocol."""

import argparse
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from data import load_split
import metrics
from report import comparison, saved_official
from runtime import (atomic_file, digest_file, distributed, inputs_signature, save_tensor, stage_directory,
                     synchronize, write_json)
from .engine import Images, author_module, create_model
from .prepare import REVISION


@torch.inference_mode()
def encode(model, dataset, role, path, batch, workers, rank, world):
    blocks = list(range(0, len(dataset), batch))
    owned = [i for i in range(rank, len(blocks), world) if not (path / f"{i}.pt").exists()]
    ids = [j for i in owned for j in range(blocks[i], min(blocks[i] + batch, len(dataset)))]
    loader = DataLoader(Subset(dataset, ids), batch_size=batch, num_workers=workers, pin_memory=True)
    for i, data in zip(owned, tqdm(loader, desc=f"Encode {role}", disable=rank != 0), strict=True):
        if role == "query":
            images, captions = data
            values = model.extract_retrieval_compose(images.cuda(non_blocking=True), list(captions))
        else:
            values = model.extract_retrieval_target(data.cuda(non_blocking=True))
        save_tensor(path / f"{i}.pt", values.detach().cpu().float())
    synchronize()
    if rank != 0:
        return None
    vectors = torch.cat([torch.load(path / f"{i}.pt", weights_only=True, map_location="cpu")
                         for i in range(len(blocks))])
    if vectors.shape != (len(dataset), 1024) or not torch.isfinite(vectors).all():
        raise ValueError(f"Invalid {role} embeddings: {vectors.shape}")
    return vectors


class EncodedRetrieval:
    """Pass the actual encoded vectors through the authors' unmodified scorer."""

    def eval(self):
        return self

    def extract_retrieval_compose(self, images, captions):
        return images

    def extract_retrieval_target(self, images):
        return images


def verify_author_metrics(bench, qvec, gvec, image_index, measured, batch):
    source = author_module("test")
    payload = SimpleNamespace()
    verified = {}
    for category, gallery in bench.galleries.items():
        lookup = {name: i for i, name in enumerate(gallery)}
        queries = []
        for i, q in enumerate(bench.queries):
            if q.category != category:
                continue
            queries.append(dict(source_img_id=lookup[q.reference], target_img_id=lookup[q.target],
                                subset_id=[lookup[name] for name in q.group],
                                source_img_data=qvec[i], mod={"str": q.caption}))
        if not queries:
            continue
        targets = [dict(target_img_id=i, target_img_data=gvec[image_index[name]])
                   for i, name in enumerate(gallery)]
        options = SimpleNamespace(batch_size=batch, dataset=bench.dataset)
        # Upstream prints an additional progress meter for already-encoded rows.
        with contextlib.redirect_stderr(io.StringIO()):
            if category == "cirr":
                payload.val_queries, payload.val_targets = queries, targets
                result = dict(source.test_cirr_valset(options, EncodedRetrieval(), payload))
                expected = {f"cirr_r{k}": measured["metrics"][f"R@{k}"] for k in (1, 5, 10, 50)}
                expected.update({f"cirr_subset_r{k}": measured["metrics"][f"Rs@{k}"] for k in (1, 2, 3)})
            else:
                setattr(payload, f"test_queries_{category}", queries)
                setattr(payload, f"test_targets_{category}", targets)
                result = dict(source.test(options, EncodedRetrieval(), payload, category))
                expected = {f"{category}_r{k}": measured["categories"][category][f"R@{k}"] for k in (1, 10, 50)}
        for k, score in expected.items():
            if not np.isclose(score, result[k], rtol=0, atol=1e-9):
                raise ValueError(f"Published COMBINER scorer differs for {k}: {result[k]} versus {score}")
        verified.update(result)
    return verified


def evaluate(model, transform, bench, dest, config, batch, workers, rank, world, *, clean=False):
    with stage_directory(dest, config, clean, rank):
        model.eval()
        ids = list(dict.fromkeys(name for group in bench.galleries.values() for name in group))
        image_index = {name: i for i, name in enumerate(ids)}
        if rank == 0:
            print(f"{bench.dataset}/{bench.split} | {len(bench.queries)}/{bench.total_queries} queries | "
                  f"galleries={ {key:len(v) for key,v in bench.galleries.items()} }", flush=True)
        g = encode(model, Images(bench, ids, transform, "gallery"), "gallery", dest / "gallery",
                   batch, workers, rank, world)
        q = encode(model, Images(bench, bench.queries, transform, "query"), "query", dest / "queries",
                   batch, workers, rank, world)
        if rank != 0:
            return None
        records = {}
        qnorm, gnorm = metrics.normalized_features(q), metrics.normalized_features(g)
        for category, gallery in bench.galleries.items():
            loc = [i for i, row in enumerate(bench.queries) if row.category == category]
            positions = {name: i for i, name in enumerate(gallery)}
            scores = qnorm[loc] @ gnorm[[image_index[k] for k in gallery]].T
            for i, row_scores in zip(loc, scores, strict=True):
                records[i] = metrics.rank_query(bench.queries[i], gallery, row_scores, positions)
        ordered = [records[i] for i in range(len(bench.queries))]
        sampled = len(ordered) != bench.total_queries
        identity = dict(dataset=bench.dataset, split=bench.split, protocol=metrics.PROTOCOL,
                        scope_sha256=metrics.scope_signature(bench), method="COMBINER")
        if bench.split == "test1":
            general, subset = metrics.cirr_submission(ordered)
            prefix = "sampled_" if sampled else ""
            global_name, subset_name = f"{prefix}recall.json", f"{prefix}recall_subset.json"
            write_json(dest / global_name, general)
            write_json(dest / subset_name, subset)
            write_json(dest / "report_context.json", dict(identity, partial=sampled, queries=len(ordered),
                       global_file=global_name, subset_file=subset_name, method_label="COMBINER"))
            print(f"CIRR test1 | {len(ordered)} ranked pairs | {dest/global_name} | {dest/subset_name}", flush=True)
            result = saved_official(dest)
        else:
            result = dict(metrics.summarize(bench.dataset, ordered), **identity)
            result["upstream_metrics"] = verify_author_metrics(bench, q, g, image_index, result, batch)
            write_json(dest / "metrics.json", result)
            write_json(dest / "report_context.json", dict(identity, partial=sampled,
                       queries=len(ordered), method_label="COMBINER"))
            print(f"Verified all recalls against upstream/test.py | {dest/'metrics.json'}", flush=True)
        table = comparison(bench.dataset, bench.split, result, "COMBINER", sampled)
        with atomic_file(dest / "comparison.md", "w") as handle:
            handle.write(table)
        print(table, flush=True)
        return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", choices=["cirr", "fashioniq"], required=True)
    cli.add_argument("--split", choices=["val", "test1"], required=True)
    cli.add_argument("--clip-path", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--data-root", type=Path, required=True)
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--batch-size", type=int, default=16)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--limit", type=int, default=0)
    cli.add_argument("--clean", action="store_true")
    args = cli.parse_args()
    with distributed() as (rank, world, device):
        checkpoint_data = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if (checkpoint_data["dataset"], checkpoint_data["source"]) != (args.dataset, REVISION):
            raise ValueError("Checkpoint dataset or COMBINER source revision does not match")
        model, _, transform = create_model(args.clip_path, **checkpoint_data["architecture"])
        model.load_state_dict(checkpoint_data["model"], strict=True)
        del checkpoint_data
        model.to(device)
        bench = load_split(args.data_root, args.dataset, args.split, args.limit, rank == 0)
        config = dict(dataset=args.dataset, split=args.split, protocol=metrics.PROTOCOL,
                      scope=metrics.scope_signature(bench), inputs=inputs_signature(args, bench) if rank==0 else "",
                      source=REVISION, checkpoint=digest_file(args.checkpoint) if rank==0 else "",
                      batch_size=args.batch_size)
        evaluate(model, transform, bench, args.output_dir, config, args.batch_size,
                 args.workers, rank, world, clean=args.clean)


if __name__ == "__main__":
    main()
