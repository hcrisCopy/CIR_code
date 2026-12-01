"""Rank original CIR benchmark galleries with native or fine-tuned Qwen embeddings."""

import hashlib
import io

import torch
from tqdm import tqdm

from data import load_split
from metrics import cirr_submission, rank_query, summarize
from model import CIRModel
from report import CIRR_COUNTS, comparison, matching_native, saved_official
from runtime import (arguments, atomic_file, distributed, experiment_dir, read_json, run_config,
                     save_tensor, stage_directory, synchronize, write_json)
from visualize_retrieval import write_retrieval_examples


LABELS = {"base": "Qwen3-VL-Embedding-2B", "lora": "Qwen3-VL-Embedding-2B + LoRA",
          "full": "Ours (Qwen3-VL-Embedding-2B)"}


def shards(count, width, rank=0, world=1):
    """Stable global boundaries; rank ownership may change between launches."""
    for start in range(rank * width, count, world * width):
        yield start, min(start + width, count)


def shard_file(directory, start, end, extension):
    return directory / f"{start:06d}-{end:06d}.{extension}"


@torch.inference_mode()
def gallery_features(bench, model, device, directory, batch, rank, world):
    ids = list(bench.image_paths)
    # Keep storage chunks large enough for a shared filesystem while using the requested GPU batch.
    width = max(32, batch)
    local = list(shards(len(ids), width, rank, world))
    with tqdm(total=sum(end - start for start, end in local), desc="Gallery (rank 0 share)",
              unit="img", disable=rank != 0) as bar:
        for start, end in local:
            path = shard_file(directory, start, end, "pt")
            if not path.exists():
                parts = []
                for offset in range(start, end, batch):
                    names = ids[offset:min(offset + batch, end)]
                    features = model.encode_gallery([bench.image_paths[name] for name in names])
                    parts.append(features.float().cpu())
                save_tensor(path, {"ids": ids[start:end], "features": torch.cat(parts)})
            bar.update(end - start)
    synchronize()
    # Every query rank needs all candidates, including those encoded by other ranks.
    parts = []
    for start, end in shards(len(ids), width):
        path = shard_file(directory, start, end, "pt")
        item = torch.load(path, weights_only=True, map_location="cpu")
        features = item["features"]
        if (item["ids"] != ids[start:end] or features.shape != (end - start, model.hidden_size)
                or features.dtype != torch.float32 or not torch.isfinite(features).all()):
            raise ValueError(f"Invalid gallery shard {path}. Rebuild this stage with --clean.")
        parts.append(features)
    matrix = torch.cat(parts).to(device)
    locations = {name: i for i, name in enumerate(ids)}
    galleries = {}
    for category, names in bench.galleries.items():
        if names == ids:
            galleries[category] = matrix
        else:
            indices = torch.tensor([locations[name] for name in names], device=device)
            galleries[category] = matrix.index_select(0, indices)
    return galleries


@torch.inference_mode()
def query_rankings(bench, model, galleries, directory, batch, rank, world):
    indices = {c: {name: i for i, name in enumerate(names)} for c, names in bench.galleries.items()}
    local = list(shards(len(bench.queries), batch, rank, world))
    with tqdm(total=sum(end - start for start, end in local), desc="Queries (rank 0 share)",
              unit="query", disable=rank != 0) as bar:
        for start, end in local:
            path = shard_file(directory, start, end, "json")
            if not path.exists():
                rows = bench.queries[start:end]
                vectors = model.encode_query([bench.image_paths[q.reference] for q in rows],
                                             [q.caption for q in rows])
                records = [None] * len(rows)
                for category in dict.fromkeys(q.category for q in rows):
                    which = [i for i, q in enumerate(rows) if q.category == category]
                    scores = (vectors[which].float() @ galleries[category].T).cpu()
                    for i, score in zip(which, scores):
                        records[i] = rank_query(rows[i], bench.galleries[category], score, indices[category])
                write_json(path, records)
            bar.update(end - start)
    synchronize()
    if rank != 0:
        return None
    records = []
    for start, end in shards(len(bench.queries), batch):
        path = shard_file(directory, start, end, "json")
        part = read_json(path)
        expected = [(q.key, q.category) for q in bench.queries[start:end]]
        if [(r["key"], r["category"]) for r in part] != expected:
            raise ValueError(f"Query identities differ in {path}. Rebuild this stage with --clean.")
        records.extend(part)
    return records


def write_results(bench, mode, records, path):
    partial = len(records) < bench.total_queries
    label = LABELS[mode]
    if bench.split == "val":
        metrics = summarize(bench.dataset, records)
        write_json(path / "metrics.json", metrics)
    else:
        if not partial and len(records) != CIRR_COUNTS["test1"]:
            raise ValueError(f"Full rc2 test1 requires {CIRR_COUNTS['test1']} pairs, got {len(records)}.")
        global_predictions, subset_predictions = cirr_submission(records)
        prefix = "sampled_" if partial else ""
        global_file, subset_file = f"{prefix}recall.json", f"{prefix}recall_subset.json"
        for filename, payload in ((global_file, global_predictions), (subset_file, subset_predictions)):
            dest = path / filename
            write_json(dest, payload)
            if dest.stat().st_size > 5 * 1024 ** 2:
                raise ValueError(f"CIRR submission exceeds the official 5 MiB limit: {dest}")
        write_json(path / "report_context.json", {"dataset": bench.dataset, "split": bench.split,
                   "partial": partial, "method_label": label, "queries": len(records),
                   "global_file": global_file, "subset_file": subset_file})
        metrics = saved_official(path)
        if not partial:
            print(f"CIRR submissions: {path / global_file} and {path / subset_file}", flush=True)
            print(f"Record server percentages using python report.py --run-dir {path} "
                  "--global-recall R1 R5 R10 R50 --subset-recall RS1 RS2 RS3", flush=True)
    native = matching_native(path)
    table = comparison(bench.dataset, bench.split, metrics, label, partial, native=native)
    with atomic_file(path / "comparison.md", "w") as handle:
        handle.write(table)
    print(table, flush=True)
    if bench.split == "val":
        native_dir = path.parents[2] / "base" / bench.split / path.name if native is not None else None
        write_retrieval_examples(bench, mode, records, path / "retrieval_examples.png", native_dir)


def evaluate(args, rank, world, device):
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")
    bench = load_split(args.data_root, args.dataset, args.split, args.limit, rank == 0)
    experiment = experiment_dir(args)
    scope = f"first-{args.limit}" if args.limit else "all"
    path = experiment / "eval" / args.mode / args.split / scope
    config = run_config(args, bench, rank, ("evaluate.py", "model.py", "method.py", "data.py",
                                            "metrics.py", "report.py", "runtime.py", "visualize_retrieval.py"))
    adapter = None
    model_args = {"mode": args.mode}
    if args.mode != "base":
        checkpoint = experiment / "train" / args.mode / "adapter.pt"
        # Hash exactly the bytes loaded, even if another process publishes a new checkpoint.
        payload = checkpoint.read_bytes()
        config["adapter_sha256"] = hashlib.sha256(payload).hexdigest()
        adapter = torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu")
        del payload
        model_args = adapter["model_args"]
        if (adapter["dataset"], model_args["mode"]) != (args.dataset, args.mode):
            raise ValueError(f"Adapter dataset/mode differs from the requested run: {checkpoint}")
        if rank == 0 and adapter["base_model"] != config["base_model"]:
            raise ValueError(f"Base model files differ from those used to train {checkpoint}.")
    with stage_directory(path, config, args.clean, rank):
        if adapter and read_json(path / "config.json")["adapter_sha256"] != config["adapter_sha256"]:
            raise ValueError("Workers loaded different adapter revisions. Relaunch with a stable checkpoint.")
        model = CIRModel(args.model_path, **model_args)
        if adapter:
            model.load_adapter_state(adapter["weights"])
            del adapter
        model.to(device).eval()
        if rank == 0:
            query_count = len(bench.queries)
            subset = "sampled" if query_count < bench.total_queries else "full"
            sizes = ", ".join(f"{c}={len(names)}" for c, names in bench.galleries.items())
            print(model.describe(), flush=True)
            print(f"Evaluation | {bench.dataset}/{bench.split} | {subset}: {query_count}/{bench.total_queries} "
                  f"queries | full galleries: {sizes} | {world} GPU(s) | {path}", flush=True)
        galleries = gallery_features(bench, model, device, path / "gallery", args.batch_size, rank, world)
        records = query_rankings(bench, model, galleries, path / "rankings", args.batch_size, rank, world)
        if rank == 0:
            write_results(bench, args.mode, records, path)


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--mode", choices=("base", "lora", "full"), default="base")
    parser.add_argument("--split", choices=("val", "test1"), default="val")
    parser.add_argument("--batch-size", type=int, default=8, help="Number of examples per GPU forward.")
    args = parser.parse_args()
    with distributed() as runtime:
        evaluate(args, *runtime)
