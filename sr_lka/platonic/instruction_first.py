"""Cache a frozen Qwen query view with the same edit before and after its reference image."""

import argparse
import hashlib
import math
from importlib.metadata import version
from pathlib import Path

import torch
from qwen_vl_utils import process_vision_info
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import scope_signature
from model import CIRModel, INSTRUCTION, MAX_PIXELS, MIN_PIXELS
from runtime import (digest_file, distributed, inputs_signature, model_signature, read_json, save_tensor,
                     stage_directory, synchronize, write_json)
from sr_lka.features import load_tensor
from sr_lka.platonic.extract import remove_packed_shards


HIDDEN, WIDTH, GRID, SHARD_ROWS = 2048, 192, 4, 64


def patch_projection():
    """Deterministic signed subsampled Hadamard transform with orthonormal columns."""
    rng = torch.Generator().manual_seed(42)
    signs = (2 * torch.randint(2, (HIDDEN, 1), generator=rng) - 1).float()
    columns = torch.randperm(HIDDEN, generator=rng)[:WIDTH]
    hadamard = torch.ones(1, 1)
    while hadamard.size(0) < HIDDEN:
        top = torch.cat((hadamard, hadamard), dim=1)
        bottom = torch.cat((hadamard, -hadamard), dim=1)
        hadamard = torch.cat((top, bottom))
    return (signs * hadamard[:, columns] / math.sqrt(HIDDEN)).contiguous()


def echo_inputs(model, paths, edits):
    # Abhinandan et al., Ask Twice, Look Twice (https://arxiv.org/abs/2607.15565).
    # Keep the project's Qwen image processor, prompt and resolution; echo only the actual edit.
    chats = []
    for path, edit in zip(paths, edits, strict=True):
        content = [{"type": "text", "text": edit},
                   {"type": "image", "image": str(path), "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS},
                   {"type": "text", "text": edit}]
        chats.append([{"role": "system", "content": [{"type": "text", "text": INSTRUCTION}]},
                      {"role": "user", "content": content}])
    proc = model.processor
    prompts = proc.apply_chat_template(chats, tokenize=False, add_generation_prompt=True)
    images, _ = process_vision_info(chats, image_patch_size=16)
    inputs = proc(text=prompts, images=images, do_resize=False, padding=True, truncation=False, return_tensors="pt")
    if inputs.input_ids.size(1) > 8192:
        raise ValueError("Echoed query exceeds the Qwen embedding model's 8192-token limit")
    if inputs.image_grid_thw.shape != (len(chats), 3):
        raise ValueError("Expected a single original reference-image grid per echoed query")
    cfg = model.backbone.config
    merge = cfg.vision_config.spatial_merge_size
    spans = []
    for i, (prompt, edit, grid) in enumerate(zip(prompts, edits, inputs.image_grid_thw.tolist(), strict=True)):
        prefix, marker, suffix = prompt.partition("<|vision_start|><|image_pad|><|vision_end|>")
        before = prefix.partition("<|im_start|>user\n")
        after = suffix.partition("<|im_end|>")
        if (not marker or not before[1] or not after[1] or before[2].strip() != edit.strip()
                or after[0].strip() != edit.strip()):
            raise ValueError(f"Rendered user turn does not contain exactly edit/image/edit for row {i}")
        ids = inputs.input_ids[i]
        mask = inputs.attention_mask[i].bool()
        valid = int(mask.sum())
        start, end = (ids[:valid].eq(v).nonzero().flatten() for v in (cfg.vision_start_token_id, cfg.vision_end_token_id))
        if len(start) != 1 or len(end) != 1 or not mask[:valid].all():
            raise ValueError("Expected one image block and contiguous right padding")
        a, b = int(start[0]), int(end[0])
        t, h, w = grid
        # Check the actual model input IDs on both sides, not just the Python chat content.
        template_ids = proc.tokenizer.encode(prompt, add_special_tokens=True)
        marker_start = template_ids.index(cfg.vision_start_token_id)
        marker_end = template_ids.index(cfg.vision_end_token_id)
        if (t != 1 or h % merge or w % merge or b - a - 1 != (h // merge) * (w // merge)
                or not ids[a+1:b].eq(cfg.image_token_id).all()
                or ids[:a].tolist() != template_ids[:marker_start]
                or ids[b+1:valid].tolist() != template_ids[marker_end+1:]):
            raise ValueError(f"Tokenized query disagrees with the echoed edits or its reference grid at row {i}")
        spans.append((a+1, b, h // merge, w // merge, valid-1))
    return inputs.to(model.backbone.device), spans


@torch.inference_mode()
def encode(model, projection, paths, edits):
    inputs, spans = echo_inputs(model, paths, edits)
    final = model.backbone(**inputs, use_cache=False, return_dict=True).last_hidden_state
    if final.size(-1) != HIDDEN or final.dtype != torch.bfloat16:
        raise ValueError("Expected native Qwen-2B block-28 final RMSNorm output")
    pooled, terminals, grids = [], [], []
    for i, (a, b, h, w, last) in enumerate(spans):
        grid = F.normalize(final[i, a:b].float(), dim=-1).view(h, w, HIDDEN).permute(2, 0, 1)
        mean = F.adaptive_avg_pool2d(grid, (GRID, GRID)).flatten(1).T
        pooled.append(F.normalize(mean @ projection, dim=-1))
        terminals.append(F.normalize(final[i, last].float(), dim=0))
        grids.append((h, w))
    return torch.stack(pooled).half().cpu(), torch.stack(terminals).cpu(), torch.tensor(grids, dtype=torch.int32)


def load_instruction_first(directory, query_keys, device="cpu"):
    """Return unit regions [N,16,192] and terminal vectors [N,2048] in requested query-key order."""
    directory, query_keys = Path(directory), list(query_keys)
    path = directory / "features.pt"
    published = read_json(directory / "complete.json")
    if published["sha256"] != digest_file(path) or published["config_sha256"] != digest_file(directory / "config.json"):
        raise ValueError(f"Echoed query cache or its configuration changed in {directory}")
    data = load_tensor(path)
    keys = data["keys"]
    if (len(keys) != published["queries"] or len(keys) != len(set(keys))
            or data["regions"].shape != (len(keys), GRID**2, WIDTH) or data["regions"].dtype != torch.float16
            or data["terminal"].shape != (len(keys), HIDDEN) or data["terminal"].dtype != torch.float32):
        raise ValueError(f"Malformed echoed query archive {path}")
    if query_keys == keys:
        return data["regions"].to(device), data["terminal"].to(device)
    position = {k: i for i, k in enumerate(keys)}
    ix = torch.tensor([position[k] for k in query_keys], dtype=torch.long)
    return data["regions"][ix].to(device), data["terminal"][ix].to(device)


def publish(directory, rows):
    keys = [q.key for q in rows]
    regions = torch.empty(len(rows), GRID**2, WIDTH, dtype=torch.float16)
    terminal = torch.empty(len(rows), HIDDEN, dtype=torch.float32)
    grids = torch.empty(len(rows), 2, dtype=torch.int32)
    for a, b in tqdm(shards(len(rows), SHARD_ROWS), desc="Verify echoed query shards"):
        part = load_tensor(shard_file(directory / "parts", a, b, "pt"))
        if (part["keys"] != keys[a:b] or part["references"] != [q.reference for q in rows[a:b]]
                or part["grid_hw"].shape != (b-a, 2) or part["grid_hw"].dtype != torch.int32
                or not part["grid_hw"].gt(0).all()):
            raise ValueError(f"Echoed query identities or original grids disagree at row {a}")
        for name, dest in (("regions", regions), ("terminal", terminal)):
            x = part[name]
            if (x.shape != dest[a:b].shape or x.dtype != dest.dtype
                    or not (x.float().norm(dim=-1) - 1).abs().lt(.002).all()):
                raise ValueError(f"Invalid echoed query {name} at rows [{a}, {b})")
            dest[a:b] = x
        grids[a:b] = part["grid_hw"]
    path = directory / "features.pt"
    save_tensor(path, dict(keys=keys, references=[q.reference for q in rows], regions=regions,
                           terminal=terminal, grid_hw=grids))
    write_json(directory / "complete.json", dict(queries=len(rows), sha256=digest_file(path),
                                                config_sha256=digest_file(directory / "config.json")))


@torch.inference_mode()
def run(args, rank, world, device):
    basis = patch_projection()
    base = {}
    if rank == 0:
        base = dict(model=model_signature(args.model_path), source=digest_file(Path(__file__)),
                    wrapper=digest_file(Path(__file__).resolve().parents[2] / "model.py"),
                    order="edit/image/edit", prompt=INSTRUCTION, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS,
                    projection=hashlib.sha256(basis.numpy().tobytes()).hexdigest(), seed=42, layer=28,
                    grid=GRID, width=WIDTH, batch_size=args.batch_size, torch=str(torch.__version__),
                    packages={k: version(k) for k in ("transformers", "qwen-vl-utils", "torchvision", "Pillow")},
                    gpu=torch.cuda.get_device_name(device))
    basis, model = basis.to(device), None
    root = args.output_root / args.dataset
    if args.limit:
        root = root / f"first-{args.limit}"
    for split in args.split:
        bench = load_split(args.data_root, args.dataset, split, limit=args.limit)
        config = dict(base, dataset=args.dataset, split=split, limit=args.limit, rows=len(bench.queries),
                      scope=scope_signature(bench), inputs=inputs_signature(args, bench) if rank == 0 else None)
        directory = root / split
        with stage_directory(directory, config, args.clean, rank):
            if (directory / "complete.json").is_file():
                if rank == 0:
                    load_instruction_first(directory, [q.key for q in bench.queries])
                    remove_packed_shards(directory, len(bench.queries), SHARD_ROWS)
                continue
            for a, b in tqdm(list(shards(len(bench.queries), SHARD_ROWS, rank, world)), disable=rank != 0,
                             desc=f"Echoed query view {args.dataset}/{split} (rank 0 share)"):
                path = shard_file(directory / "parts", a, b, "pt")
                if path.is_file():
                    continue
                if model is None:
                    model = CIRModel(args.model_path, mode="base").to(device).eval()
                    if model.depth != 28 or model.hidden_size != HIDDEN:
                        raise ValueError("Expected frozen Qwen3-VL-Embedding-2B with 28 language blocks")
                rows = bench.queries[a:b]
                parts = []
                for lo, hi in shards(len(rows), args.batch_size):
                    batch = rows[lo:hi]
                    parts.append(encode(model, basis, [bench.image_paths[q.reference] for q in batch],
                                        [q.caption for q in batch]))
                regions, terminal, grids = [torch.cat(field) for field in zip(*parts, strict=True)]
                save_tensor(path, dict(keys=[q.key for q in rows], references=[q.reference for q in rows],
                                       regions=regions, terminal=terminal, grid_hw=grids))
            synchronize()
            if rank == 0:
                publish(directory, bench.queries)
                remove_packed_shards(directory, len(bench.queries), SHARD_ROWS)
                print(f"Saved {len(bench.queries)} echoed queries to {directory}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--split", nargs="+", choices=("train", "val", "test1"), default=("train", "val"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs/_checks/platonic_instruction_first"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.limit < 0 or (args.dataset == "fashioniq" and "test1" in args.split):
        parser.error("Invalid batch size, query limit, or split for this dataset")
    with distributed() as (rank, world, device):
        run(args, rank, world, device)
