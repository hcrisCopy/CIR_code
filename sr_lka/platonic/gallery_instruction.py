"""Training-only pilot of a fixed image instruction on frozen Qwen's hardest training candidates."""

import argparse
from importlib.metadata import version
from pathlib import Path
import runpy

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import scope_signature
from model import INSTRUCTION
from runtime import (atomic_file, digest_file, distributed, inputs_signature, model_signature,
                     read_json, save_tensor, stage_directory, synchronize, write_json)
from sr_lka.features import image_names, load_tensor
from sr_lka.gallery_objective import GalleryObjective
from sr_lka.platonic.intent_examples import check_vectors
from sr_lka.platonic.kernel_target import group_folds
from sr_lka.platonic.prompt_agreement import TEMP, fit_weight, legal_rows, selection
from sr_lka.platonic.target_intent import PROMPT as QUERY_INSTRUCTION, read_vectors


# E5-V reads different image semantics with language: https://github.com/kongds/E5-V
# Qwen's image-only document uses no user text: https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B
DETAIL = "Represent the visible details that distinguish this image from other images with a similar overall appearance."
HARD = 4


def plan_pilot(bench, rows, query, images):
    names = image_names(bench.queries)
    examples = [bench.queries[i] for i in rows]
    check_vectors(images, len(names), "default training image cache")
    check_vectors(query, len(rows), "long instruction")
    obj = GalleryObjective(bench, examples, names, images)
    if len({q.reference for q in examples}) != len(rows):
        raise ValueError("Each sampled reference must occur exactly once")
    # Match the training category membership and exclude the reference and all known same-reference targets.
    # Resolve exact score ties by the original category gallery order.
    pos = {n: i for i, n in enumerate(names)}
    order = {c: torch.tensor([pos[n] for n in ids if n in pos], device=images.device)
             for c, ids in bench.galleries.items()}
    chosen, priorities = [], []
    for a, b in shards(len(rows), 64):
        ids = torch.arange(a, b, device=images.device)
        allowed = legal_rows(obj, ids)
        target = obj.target[ids]
        if not allowed.gather(1, target[:, None]).all():
            raise ValueError("A sampled training target is not legal")
        allowed.scatter_(1, target[:, None], False)
        scores = (query[ids] @ images.T).masked_fill(~allowed, -torch.inf)
        for j, q in enumerate(examples[a:b]):
            index = order[q.category]
            s = scores[j, index]
            neighbors = s.argsort(descending=True, stable=True)[:HARD]
            if len(neighbors) != HARD or not s[neighbors].isfinite().all():
                raise ValueError(f"Insufficient legal training candidates for {q.key}")
            chosen.append(torch.cat([target[j:j+1], index[neighbors]]))
            priorities.append(torch.cat([torch.where(index == target[j])[0], neighbors]))
    unique, indices = torch.stack(chosen).cpu().unique(sorted=True, return_inverse=True)
    return dict(keys=[q.key for q in examples], references=[q.reference for q in examples],
                targets=[q.target for q in examples], ids=[names[i] for i in unique.tolist()],
                candidates=indices, ties=torch.stack(priorities).cpu(), queries=query.cpu(),
                default=images[unique.to(images.device)].cpu(), folds=group_folds(obj.ref).cpu())


def encode(model, bench, names, prompt):
    # Mirror the official .process while detecting its NULL-image fallback before forward.
    chats = [model.format_model_input(image=str(bench.image_paths[n].resolve()), instruction=prompt) for n in names]
    for chat in chats:
        if (chat[0]["content"][0]["text"] != (prompt or INSTRUCTION)
                or [c["type"] for c in chat[1]["content"]] != ["image"]):
            raise ValueError("A gallery input must contain its system instruction and one image")
    batch = model._preprocess_inputs(chats)
    cfg = model.model.config
    if ("image_grid_thw" not in batch or batch.image_grid_thw.shape != (len(chats), 3)
            or not torch.equal(batch.input_ids.eq(cfg.image_token_id).sum(1),
                               batch.image_grid_thw.prod(1) // cfg.vision_config.spatial_merge_size**2)
            or not batch.input_ids.eq(cfg.vision_end_token_id).sum(1).eq(1).all()):
        raise ValueError("Missing or truncated Qwen gallery image")
    out = model.forward(batch.to(model.model.device))
    last = model._pooling_last(out["last_hidden_state"], out["attention_mask"])
    x = F.normalize(F.normalize(last, dim=-1).float(), dim=-1).cpu()
    check_vectors(x, len(names), "new gallery vectors")
    return x


def passed_original_batch(report):
    original = report["same_batch_vs_archive"]
    return original["min_cosine"] >= .9999 and original["max_abs"] <= .012


def regression(model, bench, images, plan, old_batch, new_batch):
    names = image_names(bench.queries)
    # The archive restarted its microbatches at every 32 rows (sr_lka.visual_cache).
    groups = [(a, min(a + old_batch, e)) for s, e in shards(len(names), 32) for a in range(s, e, old_batch)]
    selected = np.random.default_rng(42).choice(len(groups), size=3, replace=False)
    ids, exact = [], []
    for i in selected:
        s, e = groups[i]
        ids.extend(range(s, e))
        exact.append(encode(model, bench, names[s:e], None))
    exact = torch.cat(exact)
    order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(42))
    mixed = torch.cat([encode(model, bench, [names[ids[j]] for j in order[a:b]], None)
                       for a, b in shards(len(ids), new_batch)])[order.argsort()]
    archived = images[ids]
    def compare(x, y):
        scores = ((x - y) @ plan["queries"].T).abs()
        return dict(min_cosine=float((x*y).sum(1).min()), max_abs=float((x-y).abs().max()),
                    max_abs_query_score=float(scores.max()), p95_abs_query_score=float(scores.quantile(.95)))
    same, regrouped, noise = compare(exact, archived), compare(mixed, archived), compare(mixed, exact)
    return dict(ids=[names[i] for i in ids], archived_batch=old_batch, pilot_batch=new_batch,
                same_batch_vs_archive=same, regrouped_vs_archive=regrouped, batch_effect=noise)


def measure(plan, fixed, scores):
    # A rank here is within the five frozen candidates, and each row has its own unique reference.
    def ranks(s):
        ahead = (s[:, 1:] > s[:, :1]) | ((s[:, 1:] == s[:, :1]) & (plan["ties"][:, 1:] < plan["ties"][:, :1]))
        return 1 + ahead.sum(1)
    a, b = ranks(fixed), ranks(scores)
    base_margin, margin = fixed[:, :1] - fixed[:, 1:], scores[:, :1] - scores[:, 1:]
    gain = (b == 1).double() - (a == 1).double()
    delta = (margin - base_margin)
    rng = np.random.default_rng(42)
    ix = rng.integers(len(a), size=(4000, len(a)))
    def estimate(v):
        values = v.double().numpy()
        lo, hi = np.quantile(values[ix].mean(1), [.025, .975])
        return dict(mean=float(values.mean()), ci95=[float(lo), float(hi)])
    change = scores - fixed
    return dict(top1=int((b == 1).sum()), top1_gained=int((gain > 0).sum()), top1_lost=int((gain < 0).sum()),
                top1_gain_pp=estimate(100 * gain), pairwise_target_win_pct=100*float((margin > 0).double().mean()),
                pairwise_crossed_up=int(((base_margin <= 0) & (margin > 0)).sum()),
                pairwise_crossed_down=int(((base_margin > 0) & (margin <= 0)).sum()),
                target_score_change=estimate(change[:, 0]), rival_score_change=estimate(change[:, 1:].mean(1)),
                mean_target_minus_rival_change=estimate(delta.mean(1)),
                hardest_margin_change=estimate(margin.min(1).values-base_margin.min(1).values),
                five_candidate_nll=float(F.cross_entropy(scores/TEMP, torch.zeros(len(a), dtype=torch.long))))


def analyze(folder, plan, matched, detail):
    ix, q = plan["candidates"], plan["queries"]
    if [plan["ids"][i] for i in ix[:, 0]] != plan["targets"] or len(set(plan["references"])) != len(q):
        raise ValueError("Candidate identities or independent reference rows changed")
    def score(x):
        return (q[:, None].double() * x[ix].double()).sum(2)
    fixed, paired_default, prompted = score(plan["default"]), score(matched), score(detail)
    # Keep the archive's ranking anchor; subtract the default from the same microbatch in score units.
    delta = prompted - paired_default
    pair = [(s - s[:, :1])/TEMP for s in (fixed, fixed + delta)]
    objective = (*pair, torch.ones_like(fixed, dtype=torch.bool))
    folds = plan["folds"]
    weight = torch.empty((len(q), 1), dtype=torch.float64)
    weights = []
    for k in range(3):
        value, _ = fit_weight(objective, folds != k)
        weight[folds == k] = value
        weights.append(value)
    final, _ = fit_weight(objective, torch.ones(len(q), dtype=torch.bool))
    oof = fixed + weight * delta
    drift = (paired_default - fixed).abs()
    cosine = (plan["default"] * matched).sum(1)
    report = dict(references=len(q), distinct_candidate_images=len(detail), candidates_per_reference=HARD + 1,
                  pool="four leading eligible training gallery endpoints under the long query plus annotated target",
                  default=measure(plan, fixed, fixed), archive_to_matched_default=measure(plan, fixed, paired_default),
                  archive_batch_drift=dict(min_cosine=float(cosine.min()), median_cosine=float(cosine.median()),
                                           max_abs_score=float(drift.max()), p95_abs_score=float(drift.quantile(.95))),
                  matched_default=measure(plan, paired_default, paired_default),
                  matched_default_to_detail=measure(plan, paired_default, prompted),
                  anchored_full_weight=measure(plan, fixed, fixed + delta),
                  cross_fitted=measure(plan, fixed, oof), three_fold_weights=weights, all_train_weight=final,
                  score="archived_default + alpha * (paired_detail - paired_default)",
                  ci="4000 paired reference resamples of fixed out-of-fold predictions; no refitting",
                  regression=read_json(folder / "regression.json"))
    save_tensor(folder / "scores.pt", dict(keys=plan["keys"], references=plan["references"], ids=plan["ids"],
                candidates=ix, ties=plan["ties"], folds=folds, weights=weight, default=fixed,
                paired_default=paired_default, paired_detail=prompted, delta=delta, oof=oof))
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
    alpha = torch.linspace(0, 1, 41)
    for k in range(3):
        s = [(a * pair[1][folds != k] + (1-a) * pair[0][folds != k]).logsumexp(1).mean() for a in alpha]
        ax.plot(alpha, s, label=f"Training folds excluding {k+1}")
    ax.set(xlabel="Gallery instruction weight", ylabel="Five-candidate NLL")
    ax.legend(frameon=False, fontsize=8)
    with atomic_file(folder / "calibration.png", "wb") as f:
        fig.savefig(f, dpi=150, format="png")
    plt.close(fig)
    write_json(folder / "summary.json", report)
    return report


@torch.inference_mode()
def run(args, rank, world, device):
    bench = load_split(args.data_root, args.dataset, "train", show_progress=rank == 0)
    root = args.runs / args.dataset / "main/cache"
    raw = root / "sr_lka/layer-28/all/config.json"
    gallery = root / "math-head/layer28-train-means.pt"
    long = args.runs / "_checks/platonic_target_intent" / args.dataset / "train-2048-references"
    previous = args.runs / "_checks/platonic_gallery_instruction" / args.dataset / f"train-{args.references}"
    folder = previous / "paired"
    previous_plan = previous / "plan.pt"
    plan_path = previous_plan if previous_plan.is_file() else folder / "plan.pt"
    script = args.model_path / "scripts/qwen3_vl_embedding.py"
    source, old = read_json(long / "config.json"), read_json(raw)
    rows, subset = selection(bench, args.references)
    selected = [rows[i] for i in subset]
    setup = {}
    if rank == 0:
        if (source["model"] != model_signature(args.model_path) or source["model"] != old["base_model"]
                or source["official_wrapper"] != digest_file(script) or source["scope"] != scope_signature(bench)
                or source["inputs"] != inputs_signature(args, bench) or source["inputs"] != old["inputs"]
                or source["dataset"] != args.dataset or source["split"] != "train" or source["selection"] != rows
                or source["prompt"] != QUERY_INSTRUCTION or (old["kind"], old["layer"]) != ("sr_lka_raw", 28)):
            raise ValueError("Training query, gallery, checkpoint or image inputs differ from the cache")
        setup = dict(dataset=args.dataset, split="train", seed=42, detail_instruction=DETAIL,
                     default_instruction=INSTRUCTION, rows=selected, scope=source["scope"], hard=HARD,
                     batch=args.batch_size, temperature=TEMP, gallery=digest_file(gallery), raw=digest_file(raw),
                     query_manifest=digest_file(long / "config.json"), query_complete=digest_file(long / "complete.json"),
                     wrapper=source["official_wrapper"], code=digest_file(Path(__file__)), gpu=torch.cuda.get_device_name(device),
                     packages={p: version(p) for p in ("torch", "transformers", "qwen-vl-utils", "Pillow")})
        if previous_plan.is_file():
            old_setup = read_json(previous / "config.json")
            if any(old_setup.get(key) != value for key, value in setup.items() if key != "code"):
                raise ValueError("The published pilot plan differs in scope, model, precision, rows or batch")
            setup["previous_plan_sha256"] = digest_file(previous_plan)
            if (previous / "regression.json").is_file():
                setup["previous_regression_sha256"] = digest_file(previous / "regression.json")
    with stage_directory(folder, setup, args.clean, rank):
        if (folder / "summary.json").exists():
            if rank == 0:
                print(read_json(folder / "summary.json"), flush=True)
            return
        model = None
        def get_model():
            nonlocal model
            if model is None:
                cls = runpy.run_path(str(script))["Qwen3VLEmbedder"]
                model = cls(str(args.model_path), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
            return model
        if rank == 0:
            archive = load_tensor(gallery)
            if (archive["identity"]["scope"] != setup["scope"] or archive["identity"]["raw_config"] != setup["raw"]):
                raise ValueError("The image row order does not match the original training archive")
            images = F.normalize(archive["images"].float(), dim=1)
            if not plan_path.exists():
                queries = read_vectors(long, bench, rows)[subset]
                save_tensor(plan_path, plan_pilot(bench, selected, queries.to(device), images.to(device)))
            plan = load_tensor(plan_path)
            if plan["keys"] != [bench.queries[i].key for i in selected]:
                raise ValueError("The candidate plan is from different training queries")
            if not (folder / "regression.json").exists():
                if "previous_regression_sha256" in setup:
                    report = read_json(previous / "regression.json")
                    report["previous_gate_passed"] = report["passed"]
                else:
                    report = regression(get_model(), bench, images, plan, old["batch_size"], args.batch_size)
                report["passed"] = passed_original_batch(report)
                report["gate"] = "original archive microbatch; regrouping effects are measured in paired candidate scores"
                write_json(folder / "regression.json", report)
            if not read_json(folder / "regression.json")["passed"]:
                raise ValueError(f"Default image cache failed its precision check; see {folder / 'regression.json'}")
        synchronize()
        plan = load_tensor(plan_path)
        names = plan["ids"]
        for a, b in tqdm(list(shards(len(names), args.batch_size, rank, world)), disable=rank != 0,
                         desc=f"Gallery detail instruction {bench.dataset} (rank 0 share)"):
            path = shard_file(folder / "images", a, b, "pt")
            if not path.exists():
                batch = names[a:b]
                default = encode(get_model(), bench, batch, None)
                detail = encode(get_model(), bench, batch, DETAIL)
                save_tensor(path, dict(ids=batch, default=default, detail=detail))
        synchronize()
        if rank == 0:
            defaults, details = [], []
            for a, b in shards(len(names), args.batch_size):
                path = shard_file(folder / "images", a, b, "pt")
                part = load_tensor(path)
                if part["ids"] != names[a:b]:
                    raise ValueError(f"Wrong training candidate IDs in {path}")
                check_vectors(part["default"], b-a, path)
                check_vectors(part["detail"], b-a, path)
                defaults.append(part["default"])
                details.append(part["detail"])
            report = analyze(folder, plan, torch.cat(defaults), torch.cat(details))
            print({"dataset": args.dataset, "unique_images": len(names), "weights": report["three_fold_weights"],
                   "cross_fitted": report["cross_fitted"]}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", choices=("cirr", "fashioniq"), required=True)
    cli.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    cli.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    cli.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    cli.add_argument("--references", type=int, default=256)
    cli.add_argument("--batch-size", type=int, default=4)
    cli.add_argument("--clean", action="store_true")
    args = cli.parse_args()
    if not 3 <= args.references <= 256 or args.batch_size < 1:
        cli.error("Use 3 to 256 unique training references and a positive batch size")
    with distributed() as runtime:
        run(args, *runtime)
