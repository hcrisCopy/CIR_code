"""Estimate a single convex combination of two fixed CIR prompts from held-out training references."""

import argparse
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from evaluate import query_rankings
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, scope_signature, summarize
from runtime import (atomic_file, digest_file, distributed, inputs_signature, model_signature, read_json,
                     save_tensor, stage_directory, synchronize, write_json)
from sr_lka.features import image_names, load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic import target_intent
from sr_lka.platonic.intent_composer import ComposerQueries
from sr_lka.platonic.intent_examples import check_vectors
from sr_lka.platonic.kernel_target import group_folds
from sr_lka.platonic.raw_verify import official_gallery


SHORT = "Given an image, find a similar image with the described changes."
PILOT = 2048
HARD = 16
TEMP = .05


def paths(args, ds, split):
    root = args.runs / "_checks/platonic_prompt_agreement"
    scope = f"references-{args.references}" if split == "train" else "val"
    long = args.runs / "_checks/platonic_target_intent" / ds / ("train-2048-references" if split == "train" else "val")
    return long, root / "short_queries" / ds / scope, root / "pilot" / ds / f"references-{args.references}"


def selection(bench, count):
    all_rows = target_intent.selected_indices(bench, PILOT)
    if bench.split != "train":
        return all_rows, list(range(len(all_rows)))
    if len(all_rows) != PILOT or len({bench.queries[i].reference for i in all_rows}) != PILOT:
        raise ValueError("The original fixed pilot must contain 2,048 distinct training references")
    ids = sorted(torch.randperm(PILOT, generator=torch.Generator().manual_seed(42))[:count].tolist())
    return all_rows, ids


def encode_short(model, bench, rows):
    # The official MMEB retrieval instruction is generalized once for both benchmarks.
    # Follow the same image-before-edit formatter and BF16 terminal pooling as target_intent.encode.
    chats = [model.format_model_input(image=str(bench.image_paths[q.reference].resolve()),
             text=q.caption if q.caption.strip() else None, instruction=SHORT) for q in rows]
    for chat, q in zip(chats, rows, strict=True):
        user = chat[1]["content"]
        if (chat[0]["content"][0]["text"] != SHORT or user[0]["type"] != "image"
                or [v["text"] for v in user[1:]] != ([q.caption] if q.caption.strip() else [])):
            raise ValueError("The short prompt or image/edit order changed")
    inputs = model._preprocess_inputs(chats)
    cfg = model.model.config
    grid = inputs.image_grid_thw
    if (grid.shape != (len(rows), 3) or not torch.equal(inputs.input_ids.eq(cfg.image_token_id).sum(1),
            grid.prod(1) // cfg.vision_config.spatial_merge_size**2)):
        raise ValueError("Official model input lost an original reference image")
    rendered = model.processor.apply_chat_template(chats, tokenize=False, add_generation_prompt=True)
    for i, text in enumerate(rendered):
        unpadded = inputs.input_ids[i, inputs.attention_mask[i].bool()].tolist()
        tokens = model.processor.tokenizer.encode(text, add_special_tokens=True)
        end = cfg.vision_end_token_id
        if (unpadded.count(end) != 1 or tokens.count(end) != 1 or SHORT not in text.partition("<|vision_end|>")[0]
                or unpadded[unpadded.index(end)+1:] != tokens[tokens.index(end)+1:]):
            raise ValueError("Short-prompt input was truncated after the reference")
    out = model.forward(inputs.to(model.model.device))
    terminal = model._pooling_last(out["last_hidden_state"], out["attention_mask"])
    return F.normalize(F.normalize(terminal, dim=-1).float(), dim=-1).cpu()


def cache(args, bench, rank, world):
    long, short, _ = paths(args, bench.dataset, bench.split)
    source = read_json(long / "config.json")
    all_rows, positions = selection(bench, args.references)
    selected = [all_rows[k] for k in positions]
    script = args.model_path / "scripts/qwen3_vl_embedding.py"
    cfg = {}
    if rank == 0:
        if (source["model"] != model_signature(args.model_path) or source["official_wrapper"] != digest_file(script)
                or source["scope"] != scope_signature(bench) or source["inputs"] != inputs_signature(args, bench)
                or source["dataset"] != bench.dataset or source["split"] != bench.split
                or source["prompt"] != target_intent.PROMPT
                or source["selection"] != (all_rows if bench.split == "train" else "all")):
            raise ValueError("The two prompt measurements must share the exact model, scope, pixels and queries")
        cfg = dict(prompt=SHORT, original=source, rows=selected, code=digest_file(Path(__file__)), seed=42)
    with stage_directory(short, cfg, args.clean, rank):
        if not (short / "complete.json").exists():
            model = None
            for a, b in tqdm(list(shards(len(selected), 32, rank, world)), desc=f"Paired short prompt {bench.split}",
                             disable=rank != 0):
                path = shard_file(short / "parts", a, b, "pt")
                if path.exists():
                    continue
                if model is None:
                    cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
                    model = cls(str(args.model_path), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
                rows = [bench.queries[i] for i in selected[a:b]]
                x = torch.cat([encode_short(model, bench, rows[s:e]) for s, e in shards(len(rows), source["batch"])])
                save_tensor(path, dict(keys=[q.key for q in rows], vectors=x))
            synchronize()
            if rank == 0:
                keys = [bench.queries[i].key for i in selected]
                pieces = []
                for a, b in shards(len(keys), 32):
                    path = shard_file(short / "parts", a, b, "pt")
                    part = load_tensor(path)
                    if part["keys"] != keys[a:b]:
                        raise ValueError(f"Prompt query IDs differ in {path}")
                    check_vectors(part["vectors"], b-a, path)
                    pieces.append(part["vectors"])
                path = short / "vectors.pt"
                save_tensor(path, dict(rows=selected, keys=keys, vectors=torch.cat(pieces)))
                write_json(short / "complete.json", dict(rows=len(keys), sha256=digest_file(path)))
        synchronize()
        if rank == 0 and (short / "parts").is_dir():
            for a, b in shards(len(selected), 32):
                shard_file(short / "parts", a, b, "pt").unlink(missing_ok=True)
            (short / "parts").rmdir()
    left = target_intent.read_vectors(long, bench, all_rows)[positions]
    right = target_intent.read_vectors(short, bench, selected)
    check_vectors(left, len(selected), long)
    check_vectors(right, len(selected), short)
    return selected, left, right


def fit_weight(margins, keep):
    # Exact convex likelihood on the union of the two prompts' 16 hardest legal negatives,
    # with duplicate candidates counted once. Every query shares the same alpha.
    long, short, mask = (x[keep].double() if x.dtype != torch.bool else x[keep] for x in margins)
    delta = short - long
    trace = []
    def at(alpha):
        logits = (long + alpha * delta).masked_fill(~mask, -torch.inf)
        loss = logits.logsumexp(1).mean()
        derivative = (logits.softmax(1) * delta).sum(1).mean()
        trace.append((alpha, float(loss)))
        return float(derivative)
    l, r = at(0.), at(1.)
    if abs(l) + abs(r) < 1.e-12:
        return .5, trace
    if l >= 0 or r <= 0:
        return (0. if l >= 0 else 1.), trace
    a, b = 0., 1.
    for _ in range(20):
        mid = (a + b) / 2
        if at(mid) < 0:
            a = mid
        else:
            b = mid
    return (a + b) / 2, trace


def legal_rows(obj, ids):
    allowed = obj.allowed[obj.category[ids]]
    blocked = obj.blocked[ids]
    row, col = torch.where(blocked >= 0)
    allowed[row, blocked[row, col]] = False
    return allowed


def training_margins(obj, lq, sq, image):
    records = []
    for ids in tqdm(torch.arange(len(lq), device=image.device).split(64), desc="Paired legal candidate margins"):
        left, right = lq[ids] @ image.T, sq[ids] @ image.T
        keep = legal_rows(obj, ids)
        gt = obj.target[ids, None]
        keep.scatter_(1, gt, False)
        if not keep.sum(1).ge(HARD).all():
            raise ValueError("Fewer than 16 legal training negatives")
        choices = torch.cat([x.masked_fill(~keep, -torch.inf).topk(HARD, dim=1).indices
                             for x in (left, right)], 1).sort(1).values
        unique = F.pad(choices[:, 1:] != choices[:, :-1], (1, 0), value=True)
        records.append(tuple([F.pad((x.gather(1, choices) - x.gather(1, gt)) / TEMP, (1, 0)).cpu()
                              for x in (left, right)] + [F.pad(unique, (1, 0), value=True).cpu()]))
    return tuple(torch.cat(xs) for xs in zip(*records, strict=True))


def train_ranks(bench, rows, names, obj, image, lq, sq, weights):
    idx = {n: i for i, n in enumerate(names)}
    order = {c: np.array([idx[n] for n in group if n in idx], dtype=np.int64) for c, group in bench.galleries.items()}
    keys = ("long", "short", "cross_fitted")
    ranks = {k: [] for k in keys}
    counts = []
    for ids in tqdm(torch.arange(len(rows), device=image.device).split(64), desc="Rank complete legal training pools"):
        valid = legal_rows(obj, ids).cpu().numpy()
        scores = [(q @ image.T).cpu().numpy() for q in (lq[ids], sq[ids], torch.lerp(lq[ids], sq[ids], weights[ids, None]))]
        for j, i in enumerate(ids.tolist()):
            row = rows[i]
            candidates = order[row.category]
            candidates = candidates[valid[j, candidates]]
            counts.append(len(candidates))
            target = idx[row.target]
            group = [idx[n] for n in row.group if n != row.reference and n in idx]
            complete = bool(row.group) and len(group) == len(row.group)-1
            for k, s in zip(keys, scores, strict=True):
                # Genuine per-query target ranks, with deterministic gallery-order tie breaking.
                ranked = candidates[np.argsort(-s[j, candidates], kind="stable")]
                rec = dict(key=row.key, category=row.category, global_rank=int(np.flatnonzero(ranked == target)[0])+1)
                if complete:
                    subset = np.asarray(group)[np.argsort(-s[j, group], kind="stable")]
                    rec["subset_rank"] = int(np.flatnonzero(subset == target)[0])+1
                ranks[k].append(rec)
    scale = {c: dict(original=len(bench.galleries[c]), endpoints=len(names_c),
                      missing_original=len(bench.galleries[c])-len(names_c)) for c, names_c in order.items()}
    return ranks, dict(by_category=scale, legal_min=min(counts), legal_max=max(counts),
                       unique_training_endpoints=len(names), excluded="reference and other known targets of the same reference")


def pilot_metrics(ds, rows):
    if ds == "fashioniq":
        return summarize(ds, rows)
    def recalls(group, field, ks, name):
        return {f"{name}@{k}":100 * sum(r[field] <= k for r in group)/len(group) for k in ks} if group else {}
    complete = [r for r in rows if "subset_rank" in r]
    return dict(queries=len(rows), metrics=recalls(rows, "global_rank", (1, 5, 10, 50), "R"),
                complete_groups=len(complete), complete_group_coverage=len(complete)/len(rows),
                complete_group_metrics=recalls(complete, "subset_rank", (1, 2, 3), "Rs"))


def pilot(args, bench, selected, lq, sq, folder, device):
    long, _, _ = paths(args, bench.dataset, "train")
    source = read_json(long / "config.json")
    root = args.runs / bench.dataset / "main/cache"
    raw = root / "sr_lka/layer-28/all/config.json"
    pooled = load_tensor(root / "math-head/layer28-train-means.pt")
    cfg = read_json(raw)
    if (cfg["base_model"] != source["model"] or cfg["inputs"] != source["inputs"]
            or pooled["identity"]["scope"] != source["scope"] or pooled["identity"]["raw_config"] != digest_file(raw)):
        raise ValueError("The native training image cache disagrees with the frozen query encoder or original data")
    names = image_names(bench.queries)
    image = F.normalize(pooled["images"].to(device).float(), dim=1)
    check_vectors(image, len(names), raw)
    rows = [bench.queries[i] for i in selected]
    obj = GalleryObjective(bench, rows, names, image)
    lq, sq = lq.to(device), sq.to(device)
    margins = training_margins(obj, lq, sq, image)
    folds = group_folds(obj.ref).cpu()
    mix = torch.empty(len(rows))
    fold_weights = []
    for k in range(3):
        w, _ = fit_weight(margins, folds != k)
        mix[folds == k] = w
        fold_weights.append(w)
    final, trace = fit_weight(margins, torch.ones_like(folds, dtype=torch.bool))
    ranks, pools = train_ranks(bench, rows, names, obj, image, lq, sq, mix.to(device))
    reports = {k:pilot_metrics(bench.dataset, v) for k, v in ranks.items()}
    metric = "mean(R@10,R@50)" if bench.dataset == "fashioniq" else "R@1"
    gain = reports["cross_fitted"]["metrics"][metric] - reports["long"]["metrics"][metric]
    left, right, valid = margins
    def nll(values):
        return float(values.masked_fill(~valid, -torch.inf).logsumexp(1).mean())
    ce = dict(long=nll(left), short=nll(right), cross_fitted=nll(torch.lerp(left, right, mix[:, None])))
    advance = gain > 0 and ce["cross_fitted"] <= ce["long"]
    result = dict(dataset=bench.dataset, split="train", reference_count=len(rows), seed=42, folds=3,
                  fit="one convex scalar fitted independently per dataset, 3-fold out-of-fold diagnostics",
                  ranking="legal training candidates only; training diagnostic", metrics=reports, pools=pools,
                  short_weight=final, fold_short_weights=fold_weights, candidate_nll=ce, primary=metric,
                  gain_vs_long=gain, gain_vs_short=reports["cross_fitted"]["metrics"][metric]-reports["short"]["metrics"][metric],
                  advance=advance, advance_rule="OOF primary recall strictly above long and OOF candidate NLL at most long")
    write_json(folder / "training_ranks.json", dict(keys=[q.key for q in rows], folds=folds.tolist(), ranks=ranks))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
    x, y = zip(*sorted(trace))
    ax.plot(x, y, ".-")
    ax.set(xlabel="Short-prompt weight", ylabel="Training candidate NLL")
    with atomic_file(folder / "calibration.png", "wb") as f:
        fig.savefig(f, format="png", dpi=150)
    plt.close(fig)
    write_json(folder / "summary.json", result)
    print(bench.dataset, metric, {k:v["metrics"][metric] for k,v in reports.items()}, "short weight", final,
          "advance", advance, flush=True)


def with_residual(args, bench, lq, mixed, image, parent, device):
    # Preserve the existing long-prompt head's calibrated residual, changing only the raw query prior.
    from sr_lka.platonic.task_edit_head import EditReadout, correction, load_inputs, locations
    data, original, tokens = load_inputs(args, "val", device)
    if data.names != list(bench.image_paths) or not torch.equal(original.cpu(), lq):
        raise ValueError("The frozen word head and two-prompt scorer use different query or gallery rows")
    data.gallery = (F.normalize(image.to(device), dim=1), data.gallery[1])
    frame = load_tensor(parent / "gallery.pt")
    if frame["projection"] != tokens.projection_sha256:
        raise ValueError("The original word head was fitted in another token projection")
    coords = locations(data.gallery, frame["pca"])
    state = load_tensor(parent / "full_fit/head.pt")
    head = EditReadout(*state["spec"]).to(device).eval()
    head.load_state_dict(state["weights"])
    scale = read_json(parent / "calibration.json")
    qw, zw = scale["qwen"], scale["location"]
    if qw == 0 and zw == 0:
        return mixed, image
    queries = []
    for ix in torch.arange(len(mixed), device=device).split(128):
        dq, dz = correction(head, original, tokens, data, coords, ix)
        queries.append(torch.cat((mixed[ix.cpu()].to(device) + qw * dq, zw * dz), 1).cpu())
    return torch.cat(queries), torch.cat((data.gallery[0], coords), 1).cpu()


def validate(args, bench, lq, sq, folder, calibration, rank, world, device):
    root = args.runs / args.dataset / "main/eval/base/val"
    cfg, context = read_json(root / "all/config.json"), read_json(root / "all/report_context.json")
    long, _, _ = paths(args, args.dataset, "val")
    if (cfg["mode"] != "base" or cfg["base_model"] != read_json(long / "config.json")["model"]
            or context["partial"] or context["protocol"] != PROTOCOL or context["scope_sha256"] != scope_signature(bench)
            or context["queries"] != len(lq) or len(lq) != bench.total_queries):
        raise ValueError("The original full validation protocol or frozen gallery differs from the query cache")
    images = official_gallery(bench, root / "gallery_cache", cfg, 2048)
    mixed = torch.lerp(lq, sq, calibration["short_weight"])
    if args.residual == "task-edit":
        parent = args.runs / "_checks/platonic_task_edit_head" / args.dataset
        mixed, images = with_residual(args, bench, lq, mixed, images, parent, device)
    pos = {name:i for i,name in enumerate(bench.image_paths)}
    pools = {c: normalized_features(images[[pos[n] for n in group]]) for c, group in bench.galleries.items()}
    output, batch = folder / "rankings", cfg["batch_size"]
    encoder = ComposerQueries(bench, mixed, output, batch, rank, world)
    result = query_rankings(bench, encoder, pools, output, batch, rank, world)
    if rank == 0:
        report = dict(dataset=args.dataset, split="val", protocol=PROTOCOL, scope=context["scope_sha256"],
                      short_weight=calibration["short_weight"], residual=args.residual, **summarize(args.dataset, result))
        write_json(folder / "summary.json", report)
        print(report, flush=True)


@torch.inference_mode()
def run(args, rank, world, device):
    split = "train" if args.stage == "pilot" else "val"
    root = args.runs / "_checks/platonic_prompt_agreement"
    long, short, training = paths(args, args.dataset, split)
    gates = {}
    if split == "val":
        for ds in ("fashioniq","cirr"):
            path = paths(args, ds, "train")[2] / "summary.json"
            if not path.exists():
                raise FileNotFoundError(f"Complete both independent training pilots first: {path}")
            result = read_json(path)
            if (result["dataset"], result["split"], result["reference_count"]) != (ds, "train", args.references):
                raise ValueError("Mismatched training pilot")
            gates[ds] = result
        if not all(report["advance"] for report in gates.values()):
            if rank == 0:
                print("Validation skipped; training gates:", {d:r["advance"] for d,r in gates.items()}, flush=True)
            return
    bench = load_split(args.data_root, args.dataset, split, show_progress=rank == 0)
    selected, lq, sq = cache(args, bench, rank, world)
    folder = training if split == "train" else root / "val" / args.dataset / f"references-{args.references}" / args.residual
    setup = {}
    if rank == 0:
        setup = dict(dataset=args.dataset, split=split, seed=42, scope=scope_signature(bench), protocol=PROTOCOL,
                     references=args.references, temperature=TEMP, negatives_per_view=HARD, code=digest_file(Path(__file__)),
                     long=digest_file(long / "complete.json"), short=digest_file(short / "complete.json"))
        if split == "train":
            pooled = args.runs / args.dataset / "main/cache/math-head/layer28-train-means.pt"
            setup["frozen_gallery"] = digest_file(pooled)
        else:
            setup["calibration"] = {d:digest_file(paths(args,d,"train")[2]/"summary.json") for d in gates}
            setup["base_gallery"] = digest_file(args.runs / args.dataset / "main/eval/base/val/all/config.json")
            if args.residual == "task-edit":
                p = args.runs / "_checks/platonic_task_edit_head" / args.dataset
                setup["residual"] = {k:digest_file(p / k) for k in ("config.json","gallery.pt","full_fit/head.pt","calibration.json")}
    with stage_directory(folder, setup, args.clean, rank):
        if (folder / "summary.json").is_file():
            if rank == 0:
                print(read_json(folder / "summary.json"), flush=True)
        elif split == "train":
            if rank == 0:
                pilot(args, bench, selected, lq, sq, folder, device)
        else:
            validate(args, bench, lq, sq, folder, gates[args.dataset], rank, world, device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", choices=("fashioniq", "cirr"), required=True)
    cli.add_argument("--stage", choices=("pilot", "val"), default="pilot")
    cli.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    cli.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    cli.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    cli.add_argument("--references", type=int, default=PILOT, help="Number of distinct training references; max 2048")
    cli.add_argument("--residual", choices=("none", "task-edit"), default="none", help="Frozen residual to include during validation")
    cli.add_argument("--clean", action="store_true")
    args = cli.parse_args()
    if not 3 <= args.references <= PILOT or (args.stage == "pilot" and args.residual != "none"):
        cli.error("Expected 3–2048 references and a residual option only for validation")
    with distributed() as runtime:
        run(args, *runtime)
