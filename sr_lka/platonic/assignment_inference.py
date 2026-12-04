"""Run the fitted edit-assignment head through the original val or CIRR test1 ranking pipeline."""

import argparse
import hashlib
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from data import load_split
from evaluate import evaluate, query_rankings, write_results
from gallery_cache import gallery_inputs, shard_file, shards
from metrics import PROTOCOL, normalized_features, scope_signature, summarize
from runtime import (digest_file, distributed, inputs_signature, model_signature, read_json,
                     save_tensor, stage_directory, synchronize, write_json)
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import load_tensor
from sr_lka.location import LocationEncoder
from sr_lka.platonic import edit_assignment, extract
from sr_lka.platonic.edit_assignment import AssignmentWeights, project
from sr_lka.platonic.raw_verify import official_gallery, query_cache
from sr_lka.platonic.transfer import dino_cache, load_dino, load_native, native_stage


def prepare_dino(args, rank, world, device):
    path = dino_cache(args, args.split)
    train = read_json(dino_cache(args, "train").parent / "config.json")
    if not (path.parent / "complete.json").is_file():
        checkpoint = model_signature(args.dino_model) if rank == 0 else None
        if rank == 0 and checkpoint != train["model"]:
            raise ValueError("DINO weights or processor files differ from the training archive")
        processor = AutoImageProcessor.from_pretrained(args.dino_model, local_files_only=True, use_fast=True)
        model = AutoModel.from_pretrained(args.dino_model, local_files_only=True, dtype=torch.float32,
                                          attn_implementation="sdpa").to(device).eval()
        if (model.config.model_type, model.config.hidden_size, model.config.patch_size) != ("dinov3_vit", 1024, 16):
            raise ValueError("Expected DINOv3 ViT-L/16")
        options = SimpleNamespace(dataset=args.dataset, data_root=args.data_root, output_root=path.parents[2],
                                  batch_size=train["batch_size"], workers=args.workers, limit_images=0, clean=False)
        extract.extract(options, args.split, rank, world, device, checkpoint, processor, model)
    config = read_json(path.parent / "config.json")
    if any(config[k] != train[k] for k in ("model", "source", "precision", "packages")):
        raise ValueError("Inference and training DINO caches use different encoders")


def prepare_native(args, bench, stage, rank, world, device):
    formal = stage.parents[1] / "eval/sr_lka" / args.split / "all"
    if not (formal / "report_context.json").is_file():
        batch = read_json(formal / "config.json")["batch_size"] if (formal / "config.json").is_file() else 8
        options = SimpleNamespace(dataset=args.dataset, data_root=args.data_root, model_path=args.model_path,
                                  output_root=args.runs, run="sr_lka_native_location", limit=0, clean=False,
                                  mode="sr_lka", split=args.split, batch_size=batch, combiner_metrics=None,
                                  clean_gallery=False)
        evaluate(options, rank, world, device)
    config, context = read_json(formal / "config.json"), read_json(formal / "report_context.json")
    if (context["partial"] or context["scope_sha256"] != scope_signature(bench)
            or context["queries"] != len(bench.queries) or context["protocol"] != PROTOCOL
            or (config["dataset"], config["mode"], config["split"]) != (bench.dataset, "sr_lka", bench.split)):
        raise ValueError("Native evaluation covers another protocol or scope")
    if rank == 0:
        image_sig = gallery_inputs(replace(bench, galleries=bench.index_galleries or bench.galleries), args.data_root)
        sig = hashlib.sha256((inputs_signature(args, bench) + image_sig).encode()).hexdigest()
        if (image_sig != config["gallery"]["images"] or sig != config["inputs"]
                or model_signature(args.model_path) != config["base_model"]
                or digest_file(stage / "adapter.pt") != config["adapter_sha256"]):
            raise ValueError("The original evaluation has different pixels, annotations, or Qwen weights")
    synchronize()
    return formal, config, context


def assignment_coordinates(features, frame, side, device):
    pca = frame["word_pca" if side == "query" else "image_pca"]
    raw = project(tuple(x.to(device) for x in features), pca) @ frame[f"{side}_axes"].to(device)
    return F.normalize(raw, dim=1)


def stage_queries(args, bench, official, stage, output, frame, head, rank, world, device):
    batch = official["batch_size"]
    archive = args.runs / "_checks/platonic_raw" / args.dataset / "queries"
    if args.cached_edits:
        query_cache(SimpleNamespace(**vars(args), clean_queries=False), bench, official,
                    stage / "adapter.pt", archive, rank, world, device)
    needed = [(a, b) for a, b in shards(len(bench.queries), batch, rank, world)
              if not shard_file(output, a, b, "pt").is_file()]
    if not needed:
        return
    if args.cached_edits:
        cached = load_native(args, "val")
    else:
        ckpt = load_tensor(stage / "adapter.pt")
        model = LocationEncoder(args.model_path, **ckpt["model_args"])
        model.load_adapter_state(ckpt["weights"])
        model.to(device).eval()
        captures = {}
        # The location head receives unit words, while the assignment PCA was fitted on raw pooled edits.
        def capture_edit(_module, inputs):
            captures["edit"] = inputs[2]

        def capture_text(_module, inputs):
            captures["text"] = inputs[1]

        model.global_head.plane.register_forward_pre_hook(capture_edit)
        model.location_head.register_forward_pre_hook(capture_text)
    for a, b in tqdm(needed, desc="Read assignment inputs", disable=rank != 0):
        rows = bench.queries[a:b]
        ids = [q.key for q in rows]
        if args.cached_edits:
            shard = load_tensor(shard_file(archive, a, b, "pt"))
            if shard["ids"] != ids or [q.key for q in cached.replay.bench.queries[a:b]] != ids:
                raise ValueError(f"Cached query identities disagree at {a}")
            native, text, edit = shard["features"], cached.text[a:b], cached.replay.edit[a:b]
        else:
            captures.clear()
            native = model.encode_query([bench.image_paths[q.reference] for q in rows], [q.caption for q in rows])
            text, edit = captures["text"], captures["edit"]
        extra = head(assignment_coordinates((text, edit), frame, "query", device))
        if not extra.isfinite().all() or not native.isfinite().all() or native[:, -1].ne(0).any():
            raise ValueError(f"Invalid assignment query features at {a}")
        save_tensor(shard_file(output, a, b, "pt"), dict(ids=ids, features=native.float().cpu(), extra=extra.cpu()))


class QueryShards:
    """Supply cached vectors to the unchanged official per-rank/per-batch query loop."""

    def __init__(self, bench, cache, path, batch, rank, world, enhanced):
        self.bench, self.cache, self.enhanced = bench, cache, enhanced
        self.pending = iter([(a, b) for a, b in shards(len(bench.queries), batch, rank, world)
                             if not shard_file(path, a, b, "json").is_file()])

    def encode_query(self, paths, edits):
        a, b = next(self.pending)
        rows = self.bench.queries[a:b]
        part = load_tensor(shard_file(self.cache, a, b, "pt"))
        if (part["ids"] != [q.key for q in rows] or edits != [q.caption for q in rows]
                or paths != [self.bench.image_paths[q.reference] for q in rows]):
            raise ValueError(f"Original query batch order changed at {a}")
        return torch.cat((part["features"], part["extra"]), 1) if self.enhanced else part["features"]


@torch.inference_mode()
def run(args, rank, world, device):
    bench = load_split(args.data_root, args.dataset, args.split, show_progress=rank == 0)
    stage = native_stage(args)
    weights = args.runs / "_checks/platonic_edit_assignment" / args.dataset
    prepare_dino(args, rank, world, device)
    formal, official, original = prepare_native(args, bench, stage, rank, world, device)
    variant = "sr_lka_edit_assignment_cached" if args.cached_edits else "sr_lka_edit_assignment"
    dest = args.runs / args.dataset / variant / "eval/sr_lka" / args.split / "all"
    config = {}
    if rank == 0:
        fit = read_json(weights / "config.json")
        cache = dino_cache(args, args.split)
        if (fit["dataset"] != bench.dataset or fit["protocol"] != PROTOCOL
                or fit["adapter"] != official["adapter_sha256"] or fit["source"] != digest_file(Path(edit_assignment.__file__))
                or fit["dino"]["train"] != read_json(dino_cache(args, "train").parent / "complete.json")["sha256"]
                or (bench.split == "val" and fit["dino"]["val"] != read_json(cache.parent / "complete.json")["sha256"])):
            raise ValueError("Assignment weights do not match the original training run or image caches")
        config = dict(dataset=bench.dataset, split=bench.split, mode="edit_assignment", protocol=PROTOCOL,
                      scope=original["scope_sha256"], official=digest_file(formal / "config.json"),
                      query_source="cached pooled edits" if args.cached_edits else "raw images",
                      dino=digest_file(cache), axes=digest_file(weights / "axes.pt"), head=digest_file(weights / "head.pt"),
                      source=digest_file(Path(__file__)), trained_source=fit["source"])
    with stage_directory(dest, config, args.clean, rank):
        if (dest / "complete.json").is_file():
            if rank == 0:
                print(dest, read_json(dest / "complete.json"), flush=True)
            return
        frame = load_tensor(weights / "axes.pt")
        head = AssignmentWeights(frame["query_axes"].shape[1]).to(device).eval()
        head.load_state_dict(load_tensor(weights / "head.pt")["scales"])
        ckpt = load_tensor(stage / "adapter.pt")
        p = ckpt["model_args"]
        image_width = frame["image_pca"][0][0].numel()
        if (p["architecture"], p["variant"]) != ("target_location", "native"):
            raise ValueError("Expected the original native target-location checkpoint")
        gallery = official_gallery(bench, formal.parent / "gallery_cache", official, image_width + p["rank"] + 1)
        names = list(bench.image_paths)
        dino = load_dino(args, args.split, SimpleNamespace(bench=bench, names=names, images=gallery))
        added = assignment_coordinates((F.normalize(gallery[:, :image_width], dim=1), dino), frame, "image", device).cpu()
        if not ((gallery.norm(dim=1) - math.sqrt(2)).abs() < 2e-5).all() or not ((added.norm(dim=1) - 1).abs() < 2e-5).all():
            raise ValueError("Gallery rows must have equal norm for the assignment inner product")
        # Appending the two coordinates reproduces native_score + head(h) @ g.T. The official
        # normalization divides by a common gallery norm and a per-query constant, preserving rank.
        merged = torch.cat((gallery, added), dim=1)
        positions = {n: i for i, n in enumerate(names)}
        columns = {c: [positions[n] for n in ids] for c, ids in bench.galleries.items()}
        batch = official["batch_size"]
        query_dir = dest / "query_features"
        stage_queries(args, bench, official, stage, query_dir, frame, head, rank, world, device)
        synchronize()
        def ranks(features, enhanced, folder):
            encoder = QueryShards(bench, query_dir, folder, batch, rank, world, enhanced)
            return query_rankings(bench, encoder, {c: normalized_features(features[ix]) for c, ix in columns.items()},
                                  folder, batch, rank, world)

        native = ranks(gallery, False, dest / "native_rankings") if bench.split == "val" else None
        results = ranks(merged, True, dest / "rankings")
        if rank == 0:
            context = {k: original[k] for k in ("dataset", "split", "partial", "protocol", "scope_sha256", "queries")}
            context["method_label"] = "SR-LKA + edit assignment" + (" (cached edit features)" if args.cached_edits else "")
            summary = dict(queries=len(bench.queries), scope=context["scope_sha256"])
            if bench.split == "val":
                published = [row for a, b in shards(len(bench.queries), batch)
                             for row in read_json(shard_file(formal / "rankings", a, b, "json"))]
                if native != published or summarize(bench.dataset, native)["metrics"] != read_json(formal / "metrics.json")["metrics"]:
                    mismatched = [q.key for q, x, y in zip(bench.queries, native, published, strict=True) if x != y]
                    write_json(dest / "parity_differences.json", mismatched)
                    raise ValueError(f"Original raw rankings failed parity: {len(mismatched)} query rows differ")
                summary.update(metrics=summarize(bench.dataset, results)["metrics"], native=summarize(bench.dataset, native)["metrics"],
                               paired=effects(bench, results, native), cutoffs=paired_cutoffs(bench.dataset, native, results))
                write_json(dest / "paired_queries.json", [dict(key=q.key, reference=q.reference, category=q.category,
                           native=old, assignment=new) for q, old, new in zip(bench.queries, native, results, strict=True)])
            write_results(bench, "sr_lka", results, dest, context, None)
            write_json(dest / "complete.json", summary)
            print(dest, summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    parser.add_argument("--split", choices=("val", "test1"), default="val")
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--dino-model", type=Path, default=Path("../DINO/dinov3-vitl16-pretrain-lvd1689m"))
    parser.add_argument("--dino-root", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cached-edits", action="store_true", help="Val only: formal queries and archived edit/text features.")
    parser.add_argument("--clean", action="store_true", help="Rebuild this assignment evaluation only.")
    args = parser.parse_args()
    if args.workers < 0 or (args.split == "test1" and (args.dataset != "cirr" or args.cached_edits)):
        parser.error("test1 requires CIRR raw inference; workers must be nonnegative")
    with distributed() as runtime:
        run(args, *runtime)
