"""Cache paired L14/L28 edit tokens from the exact frozen target-intent query forward."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
from pathlib import Path
import runpy

import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shards
from metrics import scope_signature
from runtime import (digest_file, distributed, inputs_signature, model_signature, read_json,
                     save_tensor, stage_directory, synchronize, write_json)
from sr_lka.features import Features, load_tensor
from sr_lka.platonic import instruction_first, target_intent
from sr_lka.platonic.intent_examples import read_train_intent, train_directory


WIDTH, HIDDEN = instruction_first.WIDTH, instruction_first.HIDDEN
MIN_COSINE, MAX_ABS = .9999, .012
# This predecessor used identical forwards and serialized tensors; only its post-run audit was shorter.
INITIAL_EXTRACTOR = "d73b098905651561561cca401e07a67ef1d91c559efd1c52d40561aea02088d9"


@dataclass
class TaskEditTokens:
    early: torch.Tensor
    late: torch.Tensor
    offsets: torch.Tensor
    token_ids: torch.Tensor
    positions: torch.Tensor
    terminal: torch.Tensor
    projection_sha256: str

    def batch(self, rows):
        """Return FP16 L28, L14 and a boolean mask; an empty edit has no valid positions."""
        rows = torch.as_tensor(rows, device=self.offsets.device, dtype=torch.long)
        late, early, valid = Features.batch(self, rows)
        return late.masked_fill(~valid[..., None], 0), early.masked_fill(~valid[..., None], 0), valid


def load_task_edit_tokens(directory, query_keys, device="cpu"):
    """Return packed projected tokens and FP32 terminal embeddings in the requested query order."""
    directory, keys = Path(directory), list(query_keys)
    cfg_path, packed = directory / "config.json", directory / "packed.pt"
    cfg, stamp = read_json(cfg_path), read_json(directory / "complete.json")
    if (stamp["sha256"] != digest_file(packed) or stamp["config_sha256"] != digest_file(cfg_path)
            or cfg["prompt"] != target_intent.PROMPT or cfg["layers"] != [14, 28] or cfg["width"] != WIDTH):
        raise ValueError(f"Invalid task-conditioned edit cache: {directory}")
    data = load_tensor(packed)
    old = data["keys"]
    if (len(old) != stamp["queries"] or len(set(old)) != len(old) or len(set(keys)) != len(keys)
            or data["projection_sha256"] != cfg["projection_sha256"] or len(data["token_ids"]) != stamp["tokens"]):
        raise ValueError(f"Invalid query or projection identities: {directory}")
    fields = ("early", "late", "token_ids", "positions")
    if keys == old:
        values = {k: data[k].to(device) for k in (*fields, "offsets", "terminal")}
    else:
        lookup = {k: i for i, k in enumerate(old)}
        rows = torch.tensor([lookup[k] for k in keys], dtype=torch.long)
        source = data["offsets"]
        lengths = source[rows + 1] - source[rows]
        offsets = F.pad(lengths.cumsum(0), (1, 0))
        order = torch.arange(int(offsets[-1])) + (source[rows] - offsets[:-1]).repeat_interleave(lengths)
        values = {k: data[k][order].to(device) for k in fields}
        values.update(offsets=offsets.to(device), terminal=data["terminal"][rows].to(device))
    return TaskEditTokens(**values, projection_sha256=cfg["projection_sha256"])


def project(x, projection):
    return F.normalize(F.normalize(x.float(), dim=-1) @ projection, dim=-1).half().cpu()


@torch.inference_mode()
def encode_batch(wrapper, bench, rows, projection):
    """Observe the original encoder at its actual model inputs, layer-15 input and final RMSNorm."""
    language = wrapper.model.language_model
    if len(language.layers) != 28 or language.config.hidden_size != HIDDEN:
        raise ValueError("Expected 28 language layers and a 2048-dimensional hidden state")
    state = {}

    def find_edit(_model, _args, kwargs):
        ids = kwargs["input_ids"].detach().cpu()
        attention = kwargs["attention_mask"].detach().cpu().bool()
        tokenizer = wrapper.processor.tokenizer
        end_image = wrapper.model.config.vision_end_token_id
        end_turn = tokenizer.convert_tokens_to_ids("<|im_end|>")
        row_idx, columns, counts, actual, positions = [], [], [], [], []
        for i, q in enumerate(rows):
            visible = attention[i].nonzero().flatten()
            seq = ids[i, visible]
            marker = seq.eq(end_image).nonzero().flatten()
            if marker.numel() != 1:
                raise ValueError(f"Expected one reference-image boundary in {q.key}")
            first = int(marker[0]) + 1
            endings = seq[first:].eq(end_turn).nonzero().flatten()
            if endings.numel() != 1:
                raise ValueError(f"Expected the original user-turn terminator after the image for {q.key}")
            stop = first + int(endings[0])
            words = seq[first:stop]
            # These positions come from the padded multimodal forward; the independent text tokenization
            # checks that no visual markers, template separators or assistant tokens entered the span.
            requested = tokenizer.encode(q.caption, add_special_tokens=False) if q.caption.strip() else []
            if words.tolist() != requested:
                raise ValueError(f"The contextual user span does not match the whole benchmark edit for {q.key}")
            actual.append(words.to(torch.int32))
            positions.append(torch.arange(first, stop, dtype=torch.int32))
            counts.append(len(words))
            row_idx.append(torch.full((len(words),), i, dtype=torch.long))
            columns.append(visible[first:stop])
        state.update(rows=torch.cat(row_idx).to(projection.device), cols=torch.cat(columns).to(projection.device),
                     counts=torch.tensor(counts), token_ids=torch.cat(actual), positions=torch.cat(positions))

    def capture_middle(_block, args):
        if "early" in state:
            raise ValueError("Layer 14 executed more than once for this input")
        h = args[0]
        if h.dtype != torch.bfloat16:
            raise TypeError("Expected BF16 language activations")
        state["early"] = project(h[state["rows"], state["cols"]], projection)

    def capture_final(_model, _args, out):
        h = out.last_hidden_state
        if h.dtype != torch.bfloat16 or "late" in state:
            raise ValueError("Expected one native BF16 final-layer output")
        state["late"] = project(h[state["rows"], state["cols"]], projection)

    with ExitStack() as handles:
        handles.enter_context(wrapper.model.register_forward_pre_hook(find_edit, with_kwargs=True))
        handles.enter_context(language.layers[14].register_forward_pre_hook(capture_middle))
        handles.enter_context(wrapper.model.register_forward_hook(capture_final))
        terminal = target_intent.encode(wrapper, bench, rows)
    return dict(terminal=terminal, **{k: state[k] for k in ("early", "late", "counts", "token_ids", "positions")})


def scheduled_batches(bench, chunk, limit):
    """Preserve the historical microbatches, including the separate 2,048-reference training pass."""
    all_rows = list(range(len(bench.queries)))
    first = target_intent.selected_indices(bench, 2048) if bench.split == "train" else all_rows
    jobs = [first[a:b][lo:hi] for a, b in shards(len(first), target_intent.FILE_ROWS)
            for lo, hi in shards(b-a, chunk)]
    if bench.split == "train":
        existing = set(first)
        missing = [i for i in all_rows if i not in existing]
        jobs.extend(missing[a:b] for a, b in shards(len(missing), chunk))
    # Forward any unselected companions in a partial batch so matched rows retain their certified context.
    return [j for j in jobs if min(j) < limit]


def verify_part(part, ids, bench):
    counts = part["counts"]
    n = int(counts.sum())
    if (part["rows"] != ids or part["keys"] != [bench.queries[i].key for i in ids]
            or counts.dtype != torch.int64 or counts.shape != (len(ids),) or counts.lt(0).any()
            or counts.gt(0).tolist() != [bool(bench.queries[i].caption.strip()) for i in ids]
            or part["token_ids"].shape != (n,) or part["token_ids"].dtype != torch.int32
            or part["token_ids"].lt(0).any() or part["positions"].shape != (n,)
            or part["positions"].dtype != torch.int32 or part["positions"].lt(0).any()):
        raise ValueError(f"Invalid edit span or changed query identity in rows {ids[:3]}")
    for field, count, width, dtype, tol in (("early", n, WIDTH, torch.float16, .002),
                 ("late", n, WIDTH, torch.float16, .002), ("terminal", len(ids), HIDDEN, torch.float32, 1e-5)):
        x = part[field]
        if x.shape != (count, width) or x.dtype != dtype or not (x.float().norm(dim=-1) - 1).abs().lt(tol).all():
            raise ValueError(f"Invalid {field} for query rows {ids[:3]}")
    for span in part["positions"].split(counts.tolist()):
        if not span.diff().eq(1).all():
            raise ValueError(f"Non-consecutive edit positions for query rows {ids[:3]}")


def audit(actual, original):
    if actual.shape != original.shape or actual.ndim != 2 or not len(actual):
        raise ValueError("A terminal audit needs matching, nonempty sets of query rows")
    cosine = F.cosine_similarity(actual, original, dim=1)
    max_abs = float((actual - original).abs().max())
    if not torch.isfinite(cosine).all() or cosine.min() < MIN_COSINE or max_abs > MAX_ABS:
        raise ValueError(f"Task terminal differs from original cache: min cosine {cosine.min()}, max abs {max_abs}")
    return dict(exact_rows=int(actual.eq(original).all(1).sum()), min_cosine=float(cosine.min()), max_abs=max_abs)


def candidate_reference(args, bench):
    root = args.runs / "_checks/platonic_target_intent" / args.dataset
    full = train_directory(args.runs, args.dataset)
    if bench.split == "train" and (full / "complete.json").exists():
        return full, list(range(len(bench.queries))), read_train_intent(args.runs, bench)
    source = root / ("train-2048-references" if bench.split == "train" else bench.split)
    if bench.split == "test1" and not (source / "complete.json").exists():
        return None, [], None
    ids = target_intent.selected_indices(bench, 2048)
    return source, ids, target_intent.read_vectors(source, bench, ids)


def part_path(dest, job):
    return dest / "parts" / f"{job:05d}.pt"


def publish(args, dest, bench, groups, limit, projection_id, model, independent):
    # Keep the sole published archive in benchmark order, even when extraction replays the pilot batches first.
    counts = torch.full((limit,), -1, dtype=torch.long)
    for job, batches in enumerate(groups):
        path = part_path(dest, job)
        part = load_tensor(path)
        ids = [i for batch in batches for i in batch]
        verify_part(part, ids, bench)
        for i, n in zip(ids, part["counts"].tolist(), strict=True):
            if i < limit:
                if counts[i] >= 0:
                    raise ValueError(f"Duplicate extracted query {i}")
                counts[i] = n
    if counts.lt(0).any():
        raise ValueError("Missing paired activations for some queries")
    offsets = F.pad(counts.cumsum(0), (1, 0))
    n = int(offsets[-1])
    packed = dict(early=torch.empty(n, WIDTH, dtype=torch.float16), late=torch.empty(n, WIDTH, dtype=torch.float16),
                  token_ids=torch.empty(n, dtype=torch.int32), positions=torch.empty(n, dtype=torch.int32),
                  terminal=torch.empty(limit, HIDDEN), offsets=offsets, keys=[q.key for q in bench.queries[:limit]],
                  projection_sha256=projection_id)
    for job in tqdm(range(len(groups)), desc="Pack paired task-conditioned tokens"):
        part = load_tensor(part_path(dest, job))
        src = F.pad(part["counts"].cumsum(0), (1, 0)).tolist()
        for j, i in enumerate(part["rows"]):
            if i < limit:
                lo, hi = int(offsets[i]), int(offsets[i+1])
                for k in ("early", "late", "token_ids", "positions"):
                    packed[k][lo:hi] = part[k][src[j]:src[j+1]]
                packed["terminal"][i] = part["terminal"][j]
    source, ids, known = candidate_reference(args, bench)
    ix = [k for k, i in enumerate(ids) if i < limit]
    if source and ix:
        check = audit(packed["terminal"][[ids[k] for k in ix]], known[ix])
    else:
        check = dict(exact_rows=0, min_cosine=None, max_abs=None)
    if source and not ix and bench.split == "train":
        # Tiny first-N subsets can contain no pilot query. Audit one *actual* pilot microbatch independently.
        q = target_intent.selected_indices(bench, 2048)[:min(args.encoder_batch, target_intent.FILE_ROWS)]
        witness = encode_batch(model(), bench, [bench.queries[i] for i in q], independent["projection"])["terminal"]
        lookup = {row: j for j, row in enumerate(ids)}
        check.update(pilot_check=audit(witness, known[[lookup[i] for i in q]]))
    check.update(published_rows=len(ix), source=source.name if source else None,
                 standalone_rows=independent["check"]["rows"], standalone=independent["check"],
                 required_min_cosine=MIN_COSINE, required_max_abs=MAX_ABS)
    path = dest / "packed.pt"
    save_tensor(path, packed)
    write_json(dest / "complete.json", dict(queries=limit, tokens=n, sha256=digest_file(path),
               config_sha256=digest_file(dest / "config.json"), terminal_check=check))
    print(f"{bench.dataset}/{bench.split}: {limit} queries, {n} paired edit tokens; terminal check {check}", flush=True)


def discard_parts(dest, size):
    parts = dest / "parts"
    if parts.is_dir():
        for j in range(size):
            part_path(dest, j).unlink(missing_ok=True)
        parts.rmdir()


@torch.inference_mode()
def run(args, rank, world, device):
    matrix = instruction_first.patch_projection()
    projection_id = hashlib.sha256(matrix.numpy().tobytes()).hexdigest()
    matrix = matrix.to(device)
    script = args.model_path / "scripts/qwen3_vl_embedding.py"
    weights = model_signature(args.model_path) if rank == 0 else None
    wrapper = None
    def get_model():
        nonlocal wrapper
        if wrapper is None:
            cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
            wrapper = cls(str(args.model_path), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
        return wrapper

    reference_root = args.runs / "_checks/platonic_target_intent" / args.dataset
    for split in args.split:
        bench = load_split(args.data_root, args.dataset, split, show_progress=rank == 0)
        count = args.limit or len(bench.queries)
        if not 0 < count <= len(bench.queries):
            raise ValueError(f"Requested {count} of {len(bench.queries)} {split} queries")
        anchor = reference_root / ("train-2048-references" if split == "train" else split)
        # A blind test split may have no published task vectors yet. Keep the model and batch
        # settings from validation and independently re-run the uninstrumented encoder on a witness batch.
        cfg_path = anchor / "config.json"
        certifying_split = split
        if split == "test1" and not cfg_path.is_file():
            cfg_path, certifying_split = reference_root / "val/config.json", "val"
        original = read_json(cfg_path)
        args.encoder_batch = original["batch"]
        if args.batch_size is not None and args.batch_size != args.encoder_batch:
            raise ValueError(f"Native terminal parity requires the original microbatch size {args.encoder_batch}")
        jobs = scheduled_batches(bench, args.encoder_batch, count)
        groups = [jobs[a:b] for a, b in shards(len(jobs), 8)]
        dest = args.runs / "_checks/platonic_task_edit_tokens" / args.dataset
        if args.limit:
            dest = dest / f"first-{args.limit}"
        dest = dest / split
        config = {}
        if rank == 0:
            sig = inputs_signature(args, bench)
            scope = scope_signature(bench)
            if (original["prompt"] != target_intent.PROMPT or original["model"] != weights
                    or original["official_wrapper"] != digest_file(script)
                    or (original["dataset"], original["split"]) != (args.dataset, certifying_split)
                    or (certifying_split == split and (original["inputs"] != sig or original["scope"] != scope))):
                raise ValueError(f"Frozen task encoder, exact retrieval instruction or benchmark changed in {cfg_path}")
            config = dict(dataset=args.dataset, split=split, scope=scope, inputs=sig, model=weights,
                          limit=args.limit, queries=count, prompt=target_intent.PROMPT, width=WIDTH, layers=[14, 28],
                          seed=42, projection_sha256=projection_id, projection="shared signed subsampled Hadamard; unit in/out",
                          output_dtype="float16", positions="zero-based position in non-padding multimodal tokens",
                          intermediate="input to block 15", final="last hidden state after final RMSNorm",
                          anchor=digest_file(cfg_path), wrapper=digest_file(script), microbatch=args.encoder_batch,
                          gpu=torch.cuda.get_device_name(device), source={f.__name__:digest_file(Path(f.__file__))
                          for f in (target_intent, instruction_first)}, extractor=digest_file(Path(__file__)),
                          packages={p:version(p) for p in ("torch", "transformers", "qwen-vl-utils", "Pillow")})
            if not args.clean and (dest / "config.json").is_file():
                previous = read_json(dest / "config.json")
                if previous.get("extractor") == INITIAL_EXTRACTOR:
                    config["extractor"] = INITIAL_EXTRACTOR
        with stage_directory(dest, config, args.clean, rank):
            if (dest / "complete.json").exists():
                if rank == 0:
                    restored = load_task_edit_tokens(dest, [q.key for q in bench.queries[:count]])
                    receipt = read_json(dest / "complete.json")
                    # A previous run may have finished before the independent full-train terminal archive.
                    if (split == "train" and receipt["terminal_check"]["published_rows"] < count
                            and (train_directory(args.runs, args.dataset) / "complete.json").is_file()):
                        all_vectors = read_train_intent(args.runs, bench)
                        receipt["terminal_check"].update(audit(restored.terminal, all_vectors[:count]),
                                                         source="train-all", published_rows=count)
                        write_json(dest / "complete.json", receipt)
                    discard_parts(dest, len(groups))
                    print(f"Verified {dest}", flush=True)
                continue
            for j in tqdm(range(rank, len(groups), world), desc=f"Paired L14/L28 edits {args.dataset}/{split}",
                          disable=rank != 0):
                path = part_path(dest, j)
                if path.exists():
                    continue
                batches = groups[j]
                ids = [i for batch in batches for i in batch]
                views = [encode_batch(get_model(), bench, [bench.queries[i] for i in batch], matrix)
                         for batch in batches]
                merged = {k: torch.cat([p[k] for p in views]) for k in views[0]}
                merged.update(rows=ids, keys=[bench.queries[i].key for i in ids])
                verify_part(merged, ids, bench)
                save_tensor(path, merged)
            synchronize()
            if rank == 0:
                first = groups[0][0]
                untouched = target_intent.encode(get_model(), bench, [bench.queries[i] for i in first])
                witness = load_tensor(part_path(dest, 0))["terminal"][:len(first)]
                independent = dict(projection=matrix, check=dict(rows=len(first), **audit(witness, untouched)))
                publish(args, dest, bench, groups, count, projection_id, get_model, independent)
                discard_parts(dest, len(groups))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    cli.add_argument("--split", nargs="+", choices=("train", "val", "test1"), default=("train", "val"))
    cli.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    cli.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    cli.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    cli.add_argument("--limit", type=int, default=0, help="First N original queries per split; zero caches all")
    cli.add_argument("--batch-size", type=int, help="Must match the published target-intent microbatch size")
    cli.add_argument("--clean", action="store_true")
    args = cli.parse_args()
    if (args.limit < 0 or (args.batch_size is not None and args.batch_size < 1)
            or (args.dataset == "fashioniq" and "test1" in args.split)):
        cli.error("Invalid query limit, microbatch size or dataset split")
    with distributed() as runtime:
        run(args, *runtime)
