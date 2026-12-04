"""Append frozen Qwen reranker logits for labeled training queries and their mined candidates."""

import argparse
from dataclasses import replace
import importlib.util
from importlib.metadata import version
from pathlib import Path

import torch
from tqdm import tqdm

from data import load_split
from gallery_cache import shards
from metrics import scope_signature
from runtime import digest_file, distributed, inputs_signature, model_signature, save_tensor, stage_directory, synchronize, write_json
from sr_lka.experiments.token_evidence import candidate_lists
from sr_lka.features import image_names, load_tensor
from sr_lka.platonic.transfer import load_native, native_stage


INSTRUCTION = ("The query contains a reference image and a request to change it. Judge whether the document "
               "image shows the requested result while preserving the relevant content of the reference.")
SHARD_ROWS = 16


def cache_dir(args):
    return args.runs / "_checks/platonic_teacher" / args.dataset / "train"


def snapshot_path(directory, size):
    return directory / f"train-{size}.pt"


@torch.no_grad()
def make_plan(args, bench):
    frozen = load_native(args, "train")
    replay = frozen.replay
    query = torch.cat((frozen.base_query, frozen.location), 1)
    gallery = torch.cat((frozen.base_gallery, frozen.coords), 1)
    # The existing miner excludes the reference and any other known targets of this reference.
    ids, fixed = candidate_lists(replace(replay, queries=query, images=gallery), hard=2, uniform=1)
    if replay.names != image_names(bench.queries) or not torch.equal(ids[:, 0], replay.objective.target):
        raise ValueError("Native training gallery or target order changed")
    order = torch.randperm(len(bench.queries), generator=torch.Generator().manual_seed(42))
    return dict(rows=order, candidate=ids.cpu()[order], native=fixed.cpu()[order], names=replay.names,
                scope=scope_signature(bench))


def official_model(root):
    path = root / "scripts/qwen3_vl_reranker.py"
    spec = importlib.util.spec_from_file_location("cir_official_qwen_reranker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Qwen3VLReranker(model_name_or_path=str(root), torch_dtype=torch.bfloat16,
                                  attn_implementation="sdpa", local_files_only=True)


@torch.inference_mode()
def score_pairs(teacher, pairs):
    # Use the official formatter, resizing policy, tokenizer and binary LM head.
    # The upstream tokenizer silently substitutes NULL on a vision error. Validate both images explicitly.
    model_inputs = teacher.tokenize(pairs)
    ids = model_inputs["input_ids"]
    cfg = teacher.model.config
    if "image_grid_thw" not in model_inputs or model_inputs["image_grid_thw"].shape != (2 * len(pairs), 3):
        raise ValueError("Reranker did not receive two images per query-document pair")
    grid = model_inputs["image_grid_thw"].cpu().reshape(len(pairs), 2, 3)
    counts = grid.prod(-1) // cfg.vision_config.spatial_merge_size**2
    for tokens, expected in zip(ids, counts, strict=True):
        starts = (tokens == cfg.vision_start_token_id).nonzero().flatten()
        ends = (tokens == cfg.vision_end_token_id).nonzero().flatten()
        if (len(starts) != 2 or len(ends) != 2 or not torch.equal(ends - starts - 1, expected)
                or not all(tokens[a+1:b].eq(cfg.image_token_id).all() for a, b in zip(starts, ends, strict=True))):
            raise ValueError("Reranker image tokens do not match the two input images")
    if not model_inputs["attention_mask"][:, -1].all():
        raise ValueError("The official last-token scorer requires left padding")
    output = teacher.model(**model_inputs.to(teacher.model.device), use_cache=False)
    logits = output.last_hidden_state[:, -1].float() @ teacher.score_linear.weight[0].float()
    if logits.shape != (len(pairs),) or not logits.isfinite().all():
        raise ValueError("Nonfinite or missing teacher logits")
    return logits.cpu()


def segment_path(directory, start):
    return directory / "logits" / f"{start:06d}.pt"


def read_segment(directory, plan, start):
    file = segment_path(directory, start)
    if not file.exists():
        return torch.empty((0, 4))
    part = load_tensor(file)
    logits = part["logits"]
    end = start + len(logits)
    if (logits.ndim != 2 or not 0 < len(logits) <= SHARD_ROWS or logits.size(1) != 4
            or not logits.isfinite().all() or not torch.equal(part["rows"], plan["rows"][start:end])
            or not torch.equal(part["candidate"], plan["candidate"][start:end])):
        raise ValueError(f"Teacher cache and training identities disagree in {file}")
    return logits


def fill(args, directory, bench, plan, size, rank, world):
    teacher = None
    for start, end in tqdm(list(shards(size, SHARD_ROWS, rank, world)), desc="Score training candidate lists",
                           disable=rank != 0):
        previous = read_segment(directory, plan, start)
        if len(previous) >= end - start:
            continue
        if teacher is None:
            teacher = official_model(args.teacher_path)
        pairs = []
        for pos in range(start + len(previous), end):
            row = bench.queries[int(plan["rows"][pos])]
            reference = str(bench.image_paths[row.reference].resolve())
            for column in plan["candidate"][pos].tolist():
                candidate = str(bench.image_paths[plan["names"][column]].resolve())
                pairs.append(teacher.format_mm_instruction(row.caption, reference, None, None, candidate, None,
                                                            instruction=INSTRUCTION))
        new = [score_pairs(teacher, pairs[a:b]) for a, b in shards(len(pairs), args.pair_batch)]
        scores = torch.cat((previous, torch.cat(new).reshape(-1, 4)), 0)
        save_tensor(segment_path(directory, start), dict(rows=plan["rows"][start:end].clone(),
                    candidate=plan["candidate"][start:end].clone(), logits=scores))


def run(args, rank, world):
    bench = load_split(args.data_root, args.dataset, "train")
    size = args.limit or len(bench.queries)
    if size > len(bench.queries):
        raise ValueError(f"Training set contains only {len(bench.queries)} queries")
    directory = cache_dir(args)
    config = {}
    if rank == 0:
        config = dict(dataset=args.dataset, split="train", scope=scope_signature(bench), inputs=inputs_signature(args, bench),
                      seed=42, teacher=model_signature(args.teacher_path), source=digest_file(Path(__file__)),
                      official=digest_file(args.teacher_path / "scripts/qwen3_vl_reranker.py"),
                      adapter=digest_file(native_stage(args) / "adapter.pt"), prompt=INSTRUCTION,
                      candidates=["target", "hard1", "hard2", "uniform"], batch=args.pair_batch,
                      packages={k: version(k) for k in ("torch", "transformers", "qwen-vl-utils", "Pillow")})
    with stage_directory(directory, config, args.clean, rank):
        output = snapshot_path(directory, size)
        if output.exists() and output.with_suffix(".json").exists():
            return
        plan_path = directory / "plan.pt"
        if rank == 0 and not plan_path.exists():
            save_tensor(plan_path, make_plan(args, bench))
        synchronize()
        plan = load_tensor(plan_path)
        if (plan["scope"] != scope_signature(bench) or plan["names"] != image_names(bench.queries)
                or sorted(plan["rows"].tolist()) != list(range(len(bench.queries)))):
            raise ValueError("Teacher mining plan disagrees with the training set")
        fill(args, directory, bench, plan, size, rank, world)
        synchronize()
        if rank == 0:
            logits = torch.cat([read_segment(directory, plan, a)[:b-a] for a, b in shards(size, SHARD_ROWS)])
            if logits.shape != (size, 4):
                raise ValueError("Incomplete reranker snapshot")
            rows = plan["rows"][:size].clone()
            native = plan["native"][:size].clone()
            snapshot = dict(dataset=args.dataset, scope=plan["scope"], rows=rows, keys=[bench.queries[i].key for i in rows.tolist()],
                            candidate=plan["candidate"][:size].clone(), native=native, logits=logits,
                            config_sha=digest_file(directory / "config.json"))
            save_tensor(output, snapshot)
            teacher_hit = logits[:, 0] > logits[:, 1:].amax(1)
            native_hit = native[:, 0] > native[:, 1:].amax(1)
            stats = dict(training_queries=size, teacher_pairs=4 * size, native_strict_top1=int(native_hit.sum()),
                         teacher_strict_top1=int(teacher_hit.sum()), gained=int((teacher_hit & ~native_hit).sum()),
                         lost=int((native_hit & ~teacher_hit).sum()), sha256=digest_file(output))
            write_json(output.with_suffix(".json"), stats)
            print(args.dataset, stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("cirr", "fashioniq"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--teacher-path", type=Path, default=Path("../Qwen/Qwen3-VL-Reranker-2B"))
    parser.add_argument("--limit", type=int, default=1024, help="Prefix in a seeded random training order; zero uses all.")
    parser.add_argument("--pair-batch", type=int, default=4)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if args.limit < 0 or args.pair_batch < 1:
        parser.error("Expected a nonnegative training query limit and positive pair batch size")
    with distributed() as (rank, world, _):
        run(args, rank, world)
