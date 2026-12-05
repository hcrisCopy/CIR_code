"""Fit a train-only correction from Qwen's retrieval-instruction query embedding."""

import argparse
from collections import defaultdict
from importlib.metadata import version
import math
from pathlib import Path
import runpy
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, rank_query, scope_signature, summarize
from runtime import (digest_file, distributed, inputs_signature, model_signature, read_json,
                     save_tensor, stage_directory, synchronize, write_json)
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.experiments.text_view import native_terminals
from sr_lka.features import load_tensor
from sr_lka.platonic.full_gallery import complete_query
from sr_lka.platonic.raw_verify import official_gallery
from sr_lka.platonic.transfer import dino_cache, load_dino, load_native, native_stage


PROMPT = ("Retrieve a target image that shows the result of applying the requested change to the reference image. "
          "Preserve the visual details of the reference that the request leaves unchanged.")
FILE_ROWS = 32


def selected_indices(bench, count):
    if bench.split != "train":
        return list(range(len(bench.queries)))
    groups = defaultdict(list)
    for i, query in enumerate(bench.queries):
        groups[query.reference].append(i)
    rng = torch.Generator().manual_seed(42)
    names = sorted(groups)
    chosen = torch.randperm(len(names), generator=rng)[:count].tolist()
    return sorted(groups[names[i]][int(torch.randint(len(groups[names[i]]), (), generator=rng))] for i in chosen)


def cache_dir(args, split):
    return args.runs / "../assets/qwen/task_intent" / args.dataset / (
        f"train-{args.train_references}-references" if split == "train" else split)


@torch.inference_mode()
def encode(model, bench, rows):
    # Official embedding interface uses a system instruction and puts the image before the text:
    # https://github.com/QwenLM/Qwen3-VL-Embedding/blob/main/src/models/qwen3_vl_embedding.py
    chats = [model.format_model_input(image=str(bench.image_paths[q.reference].resolve()),
                                      text=q.caption if q.caption.strip() else None, instruction=PROMPT) for q in rows]
    for chat, q in zip(chats, rows, strict=True):
        user = chat[1]["content"]
        if (chat[0]["content"][0]["text"] != PROMPT or user[0]["type"] != "image"
                or [x["text"] for x in user[1:]] != ([q.caption] if q.caption.strip() else [])):
            raise ValueError("Official formatter changed the system instruction, image order, or edit")
    inputs = model._preprocess_inputs(chats)
    if "image_grid_thw" not in inputs or inputs.image_grid_thw.shape != (len(rows), 3):
        raise ValueError("Official Qwen formatter dropped reference images")
    cfg = model.model.config
    expected = inputs.image_grid_thw.prod(1) // cfg.vision_config.spatial_merge_size**2
    if not torch.equal(inputs.input_ids.eq(cfg.image_token_id).sum(1), expected):
        raise ValueError("Image token counts differ from the reference grids")
    rendered = model.processor.apply_chat_template(chats, tokenize=False, add_generation_prompt=True)
    # The official processor truncates at max_length. Verify that every trailing edit and assistant
    # prefix reached the model, including the whitespace-only edit in the original CIRR test set.
    for i, s in enumerate(rendered):
        ids = inputs.input_ids[i, inputs.attention_mask[i].bool()]
        ends = ids.eq(cfg.vision_end_token_id).nonzero().flatten()
        before, marker, tail = s.partition("<|vision_end|>")
        template_ids = model.processor.tokenizer.encode(s, add_special_tokens=True)
        template_end = template_ids.index(cfg.vision_end_token_id)
        if (not marker or len(ends) != 1 or PROMPT not in before
                or ids[int(ends[0])+1:].tolist() != template_ids[template_end+1:]):
            raise ValueError("Qwen input lost the complete post-image edit or assistant prefix")
    batch = inputs.to(model.model.device)
    output = model.forward(batch)
    pooled = model._pooling_last(output["last_hidden_state"], output["attention_mask"])
    return F.normalize(F.normalize(pooled, dim=-1).float(), dim=-1).cpu()


def cache(args, rank, world, device):
    root = args.model_path
    script = root / "scripts/qwen3_vl_embedding.py"
    signature = model_signature(root) if rank == 0 else {}
    model = None
    for split in args.split:
        bench = load_split(args.data_root, args.dataset, split)
        selected = selected_indices(bench, args.train_references)
        directory = cache_dir(args, split)
        config = {}
        if rank == 0:
            config = dict(dataset=args.dataset, split=split, scope=scope_signature(bench), seed=42,
                          inputs=inputs_signature(args, bench), selection=selected if split == "train" else "all",
                          model=signature, official_wrapper=digest_file(script), source=digest_file(Path(__file__)),
                          prompt=PROMPT, batch=args.batch_size, gpu=torch.cuda.get_device_name(device),
                          packages={p: version(p) for p in ("torch", "transformers", "qwen-vl-utils", "Pillow")})
        with stage_directory(directory, config, args.clean, rank):
            if (directory / "complete.json").is_file():
                if rank == 0:
                    read_vectors(directory, bench, selected)
                continue
            for a, b in tqdm(list(shards(len(selected), FILE_ROWS, rank, world)), disable=rank != 0,
                             desc=f"Task-conditioned Qwen {args.dataset}/{split} (rank 0 share)"):
                path = shard_file(directory / "parts", a, b, "pt")
                if path.exists():
                    continue
                if model is None:
                    cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
                    model = cls(str(root), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
                rows = [bench.queries[i] for i in selected[a:b]]
                vectors = torch.cat([encode(model, bench, rows[u:v]) for u, v in shards(len(rows), args.batch_size)])
                save_tensor(path, dict(keys=[r.key for r in rows], vectors=vectors))
            synchronize()
            if rank == 0:
                files, vectors = [], []
                for a, b in shards(len(selected), FILE_ROWS):
                    path = shard_file(directory / "parts", a, b, "pt")
                    part = load_tensor(path)
                    x = part["vectors"]
                    if (part["keys"] != [bench.queries[i].key for i in selected[a:b]]
                            or x.shape != (b-a, 2048) or x.dtype != torch.float32
                            or not (x.norm(dim=1) - 1).abs().lt(1e-5).all()):
                        raise ValueError(f"Invalid target-intent shard at {path}")
                    vectors.append(x)
                    files.append(path)
                path = directory / "vectors.pt"
                save_tensor(path, dict(rows=selected, keys=[bench.queries[i].key for i in selected],
                                       vectors=torch.cat(vectors)))
                write_json(directory / "complete.json", dict(rows=len(selected), sha256=digest_file(path)))
                for part in files:
                    part.unlink()
                (directory / "parts").rmdir()


def read_vectors(directory, bench, indices):
    path = directory / "vectors.pt"
    if read_json(directory / "complete.json") != dict(rows=len(indices), sha256=digest_file(path)):
        raise ValueError(f"Incomplete prompted query cache in {directory}")
    data = load_tensor(path)
    if data["rows"] != indices or data["keys"] != [bench.queries[i].key for i in indices]:
        raise ValueError(f"Prompted query IDs differ from the active split in {directory}")
    return data["vectors"]


@torch.no_grad()
def calibrate(args, folder, maps, device):
    native = load_native(args, "train")
    replay = native.replay
    selected = selected_indices(replay.bench, args.train_references)
    task = read_vectors(cache_dir(args, "train"), replay.bench, selected).to(device)
    original = native_terminals(args.runs / args.dataset, replay)[selected]
    delta = task - original
    basis = {k: v.to(device) for k, v in load_tensor(native_stage(args) / "adapter.pt")["weights"]["basis"].items()}
    raw, _ = complete_query(native, basis)
    raw = F.normalize(raw[selected], dim=1)
    visual = load_dino(args, "train", replay) - maps["dcenter"].to(device)
    scale = .25 * float(maps["ridge_gain"]) / math.sqrt(2)
    ridge = maps["ridge"].to(device)
    # This is algebraically the raw_verify 4:1 score index, excluding its query-zero padding channel.
    gallery = native.base_gallery / math.sqrt(2) + scale * (visual @ ridge)
    obj = replay.objective
    fixed, signal = [], []
    for a, b in shards(len(selected), 128):
        ix = selected[a:b]
        allowed = obj.allowed[obj.category[ix]]
        block = obj.blocked[ix]
        r, c = torch.where(block >= 0)
        allowed[r, block[r, c]] = False
        fixed.append(((raw[a:b] @ gallery.T) / args.temperature).masked_fill(~allowed, -torch.inf))
        signal.append((delta[a:b] @ gallery[:, :2048].T) / args.temperature)
    target = obj.target[selected]
    def mean_loss_slope(alpha):
        loss, derivative, start = 0., 0., 0
        for base, extra in zip(fixed, signal, strict=True):
            gt = target[start:start+len(base), None]
            logits = base + alpha * extra
            loss += (logits.logsumexp(1) - logits.gather(1, gt).flatten()).sum()
            derivative += ((logits.softmax(1) * extra).sum(1) - extra.gather(1, gt).flatten()).sum()
            start += len(base)
        return float(loss / len(target)), float(derivative / len(target))
    baseline_loss, left = mean_loss_slope(0.)
    _, right = mean_loss_slope(1.)
    if not math.isfinite(left + right):
        raise ValueError("Non-finite calibration derivative")
    if left >= 0:
        alpha = 0.
    elif right <= 0:
        alpha = 1.
    else:
        lo, hi = 0., 1.
        for _ in range(18):
            mid = (lo + hi) / 2
            if mean_loss_slope(mid)[1] > 0:
                hi = mid
            else:
                lo = mid
        alpha = (lo + hi) / 2
    loss, _ = mean_loss_slope(alpha)
    write_json(folder / "calibration.json", dict(alpha=alpha, train_queries=len(selected), baseline_nll=baseline_loss,
               calibrated_nll=loss, gradient_at_zero=left, gradient_at_one=right,
               mean_prompt_cosine=float((task * original).sum(1).mean()), temperature=args.temperature))


@torch.no_grad()
def evaluate(args, folder, maps, device, official, reference):
    bench = load_split(args.data_root, args.dataset, "val")
    ds = args.dataset
    names = list(bench.image_paths)
    idx = {s: i for i, s in enumerate(names)}
    run = native_stage(args).parents[1] / "eval/sr_lka/val/all"
    raw = args.runs / "../assets/qwen/native_queries" / ds
    published = read_json(run / "metrics.json")
    fixed_ranks = read_json(reference / "ranks_ridge.json")
    if (published["protocol"] != PROTOCOL or published["partial"] or published["scope_sha256"] != scope_signature(bench)
            or [r["key"] for r in fixed_ranks] != [q.key for q in bench.queries]):
        raise ValueError("Published raw-image baseline and validation scope differ")
    ridge = maps["ridge"].to(device)
    gain = .25 * float(maps["ridge_gain"]) / math.sqrt(2)
    gallery = official_gallery(bench, run.parent / "gallery_cache", official, ridge.size(1) + 1)
    dino = load_dino(args, "val", SimpleNamespace(bench=bench, names=names, images=gallery)) - maps["dcenter"]
    task = read_vectors(cache_dir(args, "val"), bench, list(range(len(bench.queries))))
    original = native_terminals(args.runs / ds, SimpleNamespace(bench=bench, queries=task))
    change = task - original
    alpha = read_json(folder / "calibration.json")["alpha"]
    slices = {c: [idx[n] for n in keys] for c, keys in bench.galleries.items()}
    tables = {c: (normalized_features(gallery[ix]), dino[ix].numpy()) for c, ix in slices.items()}
    positions = {c: {n: i for i, n in enumerate(keys)} for c, keys in bench.galleries.items()}
    old_ranks, new_ranks = [], []
    for a, b in tqdm(list(shards(len(bench.queries), official["batch_size"])), desc="Rank full raw-image validation"):
        path = shard_file(folder / "ranks", a, b, "json")
        rows = bench.queries[a:b]
        if not path.exists():
            part = load_tensor(shard_file(raw / "queries", a, b, "pt"))
            if (part["ids"] != [q.key for q in rows] or part["features"].shape != (len(rows), gallery.size(1))
                    or part["features"][:, -1].ne(0).any()):
                raise ValueError(f"Incorrect native query identities or padding at row {a}")
            q = normalized_features(part["features"])
            dq = (torch.from_numpy(q[:, :-1]).to(device) @ ridge.T).cpu().numpy()
            delta = change[a:b].numpy()
            dv = (change[a:b].to(device) @ ridge[:, :2048].T).cpu().numpy()
            old, new = [None] * len(rows), [None] * len(rows)
            for cat in dict.fromkeys(q.category for q in rows):
                g, v = tables[cat]
                which = [i for i, item in enumerate(rows) if item.category == cat]
                base = q[which] @ g.T + gain * (dq[which] @ v.T)
                extra = delta[which] @ g[:, :2048].T + gain * (dv[which] @ v.T)
                for j, i in enumerate(which):
                    old[i] = rank_query(rows[i], bench.galleries[cat], base[j], positions[cat])
                    new[i] = rank_query(rows[i], bench.galleries[cat], base[j] + alpha * extra[j], positions[cat])
            write_json(path, dict(ridge=old, intent=new))
        part = read_json(path)
        if any([r["key"] for r in part[k]] != [r.key for r in rows] for k in ("ridge", "intent")):
            raise ValueError(f"Unexpected rank records in {path}")
        old_ranks.extend(part["ridge"])
        new_ranks.extend(part["intent"])
    differences = [dict(archived=x, current=y) for x, y in zip(fixed_ranks, old_ranks, strict=True) if x != y]
    write_json(folder / "parity_differences.json", differences)
    result = dict(protocol=PROTOCOL, native=published["metrics"], fixed_ridge=summarize(ds, old_ranks),
                  target_intent=summarize(ds, new_ranks), paired=effects(bench, new_ranks, old_ranks),
                  changes=paired_cutoffs(ds, old_ranks, new_ranks), parity_mismatches=len(differences),
                  calibration=read_json(folder / "calibration.json"),
                  mean_val_prompt_cosine=float((task * original).sum(1).mean()))
    write_json(folder / "summary.json", result)
    print(result, flush=True)


def fit_and_score(args, device):
    stage = native_stage(args)
    raw = args.runs / "../assets/qwen/native_queries" / args.dataset
    maps_dir = args.runs / "_checks/platonic_full_gallery" / args.dataset
    reference = raw / "fixed_ridge"
    metric = stage.parents[1] / "eval/sr_lka/val/all/metrics.json"
    official = read_json(metric.parent / "config.json")
    base = read_json(reference / "config.json")
    mc = read_json(maps_dir / "config.json")
    qc = read_json(raw / "queries/config.json")
    if (base["official"] != digest_file(metric) or base["query_cache"] != digest_file(raw / "queries/config.json")
            or base["maps"] != digest_file(maps_dir / "maps.pt") or base["dino_weight"] != .25
            or mc["ridge_penalty"] != .1 or mc["adapter"] != digest_file(stage / "adapter.pt")
            or qc["adapter"] != mc["adapter"] or qc["inputs"] != official["inputs"]
            or base["dino"] != {s: digest_file(dino_cache(args, s)) for s in ("train", "val")}):
        raise ValueError("The raw-image 4:1 control and its encoder or gallery maps differ")
    folder = cache_dir(args, "train").parent / f"calibrated-{args.train_references}"
    config = dict(dataset=args.dataset, protocol=PROTOCOL, source=digest_file(Path(__file__)), temperature=args.temperature,
                  fixed_ridge=base, prompt=PROMPT, features={s: digest_file(cache_dir(args, s) / "complete.json")
                  for s in ("train", "val")}, fixed_ranks=digest_file(reference / "ranks_ridge.json"))
    with stage_directory(folder, config, args.clean, 0):
        if (folder / "summary.json").exists():
            print(read_json(folder / "summary.json"), flush=True)
            return
        maps = load_tensor(maps_dir / "maps.pt")
        if not (folder / "calibration.json").is_file():
            calibrate(args, folder, maps, device)
        evaluate(args, folder, maps, device, official, reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    parser.add_argument("--split", nargs="+", choices=("train", "val", "test1"), default=("train", "val"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--dino-root", type=Path)
    parser.add_argument("--train-references", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=.05)
    parser.add_argument("--cache-only", action="store_true", help="Extract the requested splits without validation.")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if (min(args.batch_size, args.temperature, args.train_references) <= 0 or
            (args.dataset == "fashioniq" and "test1" in args.split)):
        parser.error("Invalid calibration settings or split for this dataset")
    with distributed() as (rank, world, device):
        cache(args, rank, world, device)
    if rank == 0 and not args.cache_only:
        fit_and_score(args, device)
