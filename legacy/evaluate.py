"""Rank original CIR benchmark galleries with native or fine-tuned Qwen embeddings."""

import hashlib
import io
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist
from tqdm import tqdm

from data import load_split
from gallery_cache import gallery_config, gallery_inputs, shard_file, shards, shared_gallery
from metrics import PROTOCOL, cirr_submission, normalized_features, rank_query, scope_signature, summarize
from model import CIRModel
from plain_lora import PlainLoRA, adapter_stage, add_lora_targets
from report import (CIRR_COUNTS, SR_LKA_LABELS, matched_combiner, matching_native,
                    render_report, same_retrieval_source)
from runtime import (arguments, distributed, experiment_dir, read_json, run_config,
                     stage_directory, synchronize, write_json)
from visualize_retrieval import write_retrieval_examples


# Only the two modes whose code still lives in this repository. The SR-LKA and visual-edit
# checkpoints are gone; passing them would fail on a missing package, so they are not offered.
LABELS = {"base": "Qwen3-VL-Embedding-2B", "plain_lora": "Plain LoRA + InfoNCE"}


def frozen_gallery_root(experiment, split, identity, clean, rank, world):
    """Reuse an existing main-run native gallery across experiments with the exact same inputs."""
    local = experiment / "eval" / "base" / split / "gallery_cache"
    if experiment.name == "main" or clean:
        return local
    main = experiment.parent / "main" / "eval" / "base" / split / "gallery_cache"
    reuse = [False]
    if rank == 0:
        reuse[0] = any(read_json(path) == identity for path in main.glob("*/config.json"))
    if world > 1:
        dist.broadcast_object_list(reuse, src=0)
    return main if reuse[0] else local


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
                vectors = normalized_features(model.encode_query([bench.image_paths[q.reference] for q in rows],
                                                                 [q.caption for q in rows]))
                records = [None] * len(rows)
                for category in dict.fromkeys(q.category for q in rows):
                    which = [i for i, q in enumerate(rows) if q.category == category]
                    scores = vectors[which] @ galleries[category].T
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


def write_results(bench, mode, records, path, context, reproduced):
    if len(records) != context["queries"]:
        raise ValueError(f"Expected {context['queries']} query rankings, got {len(records)}.")
    partial = context["partial"]
    if bench.split == "val":
        metrics = {**context, **summarize(bench.dataset, records)}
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
        context.update(global_file=global_file, subset_file=subset_file)
        if not partial:
            print(f"CIRR submissions: {path / global_file} and {path / subset_file}", flush=True)
            print(f"Record server percentages using python report.py --run-dir {path} "
                  "--global-recall R1 R5 R10 R50 --subset-recall RS1 RS2 RS3", flush=True)
    write_json(path / "report_context.json", context)
    native = matching_native(path)
    render_report(path, context, native, reproduced)
    if bench.split == "val":
        native_dir = path.parents[2] / "base" / bench.split / path.name if native is not None else None
        write_retrieval_examples(bench, mode, records, path / "retrieval_examples.png", native_dir)


def evaluate(args, rank, world, device):
    stage = adapter_stage(args)
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")
    bench = load_split(args.data_root, args.dataset, args.split, args.limit, rank == 0)
    experiment = experiment_dir(args)
    scope = f"first-{args.limit}" if args.limit else "all"
    stage_dir = experiment / "eval" / stage / args.split
    path = stage_dir / scope
    if rank == 0:
        label = LABELS[args.mode]
        if args.mode == "plain_lora" and args.lora_targets == "all-linear":
            label += " (all-linear)"
        context = {"dataset": bench.dataset, "split": bench.split, "method_label": label,
                   "partial": len(bench.queries) < bench.total_queries, "protocol": PROTOCOL,
                   "scope_sha256": scope_signature(bench), "queries": len(bench.queries)}
        reproduced = matched_combiner(args.combiner_metrics, context, path)
    sources = ("evaluate.py", "model.py", "method.py", "data.py", "gallery_cache.py",
               "metrics.py", "report.py", "runtime.py", "visualize_retrieval.py")
    if args.mode == "plain_lora":
        sources += ("plain_lora.py",)
    config = run_config(args, bench, rank, sources)
    clean_gallery = config.pop("clean_gallery", False)
    config.pop("combiner_metrics", None)  # A report input does not alter embeddings or rankings.
    config["protocol"] = PROTOCOL
    # Use the complete image split as the reusable feature index. FashionIQ scores
    # only the official COMBINER candidate subset of those rows, in its original order.
    feature_bench = replace(bench, galleries=bench.index_galleries or bench.galleries)
    adapter = None
    model_args = {"mode": args.mode}
    if args.mode != "base":
        checkpoint = experiment / "train" / stage / "adapter.pt"
        # Hash exactly the bytes loaded, even if another process publishes a new checkpoint.
        payload = checkpoint.read_bytes()
        config["adapter_sha256"] = hashlib.sha256(payload).hexdigest()
        adapter = torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu")
        del payload
        model_args = adapter["model_args"]
        if (adapter["dataset"], model_args["mode"]) != (args.dataset, args.mode):
            raise ValueError(f"Adapter dataset/mode differs from the requested run: {checkpoint}")
        if args.mode == "plain_lora":
            # The original plain_lora checkpoints used attention projections exclusively.
            targets = model_args.setdefault("lora_targets", "attention")
            if targets != args.lora_targets:
                raise ValueError(f"{checkpoint} uses {targets!r} projections, requested {args.lora_targets!r}.")
        if rank == 0 and adapter["base_model"] != config["base_model"]:
            raise ValueError(f"Base model files differ from those used to train {checkpoint}.")
    architecture = model_args.get("architecture")
    learned_gallery = architecture in {"joint_visual", "dual_view", "target_location", "vision_retrieval"}
    if rank == 0:
        if args.mode in SR_LKA_LABELS:
            from sr_lka.provenance import package_sources
            modules = ["encoder.py", "model.py"]
            if architecture == "joint_visual":
                modules.extend(["joint.py", "visual_cache.py"])
                context["method_label"] = "SR-LKA (joint visual)"
            elif architecture == "dual_view":
                modules.append("dual_view.py")
                context["method_label"] = "SR-LKA (dual view)"
            elif architecture == "target_location":
                modules.extend(["dual_view.py", "location.py"])
                context["method_label"] = f"SR-LKA (target location, {model_args['variant']})"
            elif architecture == "vision_retrieval":
                modules.append("vision_retrieval.py")
                context["method_label"] = f"SR-LKA (visual retrieval, {model_args['view']})"
            config["source"].update(package_sources(*modules))
        image_signature = gallery_inputs(feature_bench, args.data_root)
        # Scope comparisons also include pixel bytes if an image was replaced with identical file metadata.
        config["inputs"] = hashlib.sha256((config["inputs"] + image_signature).encode()).hexdigest()
        manifest = path / "config.json"
        if manifest.is_file() and not (args.clean or clean_gallery):
            saved = read_json(manifest)
            old_attention = (args.mode == "plain_lora" and args.lora_targets == "attention"
                             and "lora_targets" not in saved)
            if same_retrieval_source(saved.get("source"), config["source"], old_attention=old_attention):
                # Resumed shards retain the source recorded when they were computed.
                config["source"] = saved["source"]
                if old_attention:
                    del config["lora_targets"]
        config["gallery"] = gallery_config(config, image_signature, device)
        if args.mode == "plain_lora":
            config["gallery"]["source"]["plain_lora.py"] = config["source"]["plain_lora.py"]
        elif learned_gallery:
            config["gallery"]["source"].update({k: v for k, v in config["source"].items()
                                                if k.startswith("sr_lka/")})
        elif args.mode in SR_LKA_LABELS:
            config["gallery"].update(mode="base", adapter_sha256=None)
    with stage_directory(path, config, args.clean or clean_gallery, rank):
        settings = read_json(path / "config.json")
        if adapter and settings["adapter_sha256"] != config["adapter_sha256"]:
            raise ValueError("Workers loaded different adapter revisions. Relaunch with a stable checkpoint.")
        if architecture == "target_location":
            from sr_lka.location import LocationEncoder
            encoder = LocationEncoder
        elif architecture == "vision_retrieval":
            from sr_lka.vision_retrieval import VisionRetrievalEncoder
            encoder = VisionRetrievalEncoder
        elif architecture == "dual_view":
            from sr_lka.dual_view import DualViewEncoder
            encoder = DualViewEncoder
        elif args.mode in SR_LKA_LABELS:
            from sr_lka.encoder import SRLKAEncoder
            encoder = SRLKAEncoder
        else:
            encoder = PlainLoRA if args.mode == "plain_lora" else CIRModel
        model = encoder(args.model_path, **model_args)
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
        gallery_root = stage_dir / "gallery_cache"
        if args.mode in SR_LKA_LABELS and not learned_gallery:
            gallery_root = frozen_gallery_root(experiment, args.split, settings["gallery"],
                                              clean_gallery, rank, world)
        indexed = shared_gallery(feature_bench, model, device, gallery_root, settings["gallery"],
                                 clean_gallery, rank, world)
        galleries = {}
        for category, names in bench.galleries.items():
            matrix = indexed[category]
            if names != feature_bench.galleries[category]:
                locations = {name: i for i, name in enumerate(feature_bench.galleries[category])}
                matrix = matrix[[locations[name] for name in names]]
            galleries[category] = normalized_features(matrix)
        records = query_rankings(bench, model, galleries, path / "rankings", args.batch_size, rank, world)
        if rank == 0:
            write_results(bench, args.mode, records, path, context, reproduced)


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--mode", choices=tuple(LABELS), default="base")
    add_lora_targets(parser)
    parser.add_argument("--split", choices=("val", "test1"), default="val")
    parser.add_argument("--batch-size", type=int, default=8, help="Number of examples per GPU forward.")
    parser.add_argument("--combiner-metrics", type=Path,
                        help="COMBINER validation metrics or official test1 scores for these same queries.")
    parser.add_argument("--clean-gallery", action="store_true",
                        help="Rebuild the matching shared gallery and this query scope.")
    args = parser.parse_args()
    with distributed() as runtime:
        evaluate(args, *runtime)
