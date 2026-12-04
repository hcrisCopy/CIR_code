"""Train-only check of whether edit words can verify five fixed retrieval candidates.

Learn word polarity outside all inspected images. The scoring path takes only edit
hidden states and cached image-word similarities. A different reference fold calibrates
score strength. Caption witnesses are supervision for the direction readout only.
"""

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from data import load_split
from runtime import digest_file, distributed, read_json, save_tensor, stage_directory, synchronize, write_json
from sr_lka.features import load_tensor
from sr_lka.platonic.caption_targets import training_captions
from sr_lka.platonic.context_lens import (PILOT, interval, make_lexicon, mentioned, read_inputs,
                                          read_plan, zunit)
from sr_lka.platonic.gallery_instruction import measure
from sr_lka.platonic.prompt_agreement import TEMP, fit_weight


SUPPORT = 8


def scoring_inputs(bench, root, lens, hashes):
    rows, groups, folds, plan_hash = read_plan(bench, root)
    cfg = read_json(lens / "config.json")
    if cfg["plan"] != plan_hash or any(cfg[k] != v for k, v in hashes.items()):
        raise ValueError("The candidate plan or native language channels differ from the published word scores")
    if not read_json(lens / "summary.json")["screen"]["passed"]:
        raise ValueError("The visual word pilot did not pass")
    key_to_index = {bench.queries[row].key: i for i, row in enumerate(rows)}
    cases, signatures = {}, {}
    pilot = set(torch.randperm(len(rows), generator=torch.Generator().manual_seed(42))[:PILOT].tolist())
    for path in sorted((lens / "direction").glob("fold-*.json")):
        signatures[path.name] = digest_file(path)
        shard = read_json(path)
        for record in shard["records"]:
            # Whitelist inference inputs. Never pass the diagnostic caption_words column to the scorer.
            i = key_to_index[record["key"]]
            ids, terms = record["images"], record["in_bank"]
            if (i in cases or i in pilot or ids != groups[i] or record["fold"] != folds[i]
                    or terms != sorted(set(terms)) or set(ids) != set(record["score"])):
                raise ValueError("Changed query, image order or lexical coverage in a source shard")
            if any(set(record["score"][n]) != set(terms) for n in ids):
                raise ValueError("A candidate is missing named word evidence")
            value = torch.tensor([[record["score"][n][w] for w in terms] for n in ids[1:]],
                                 dtype=torch.float64).reshape(5, len(terms), 2)
            if not value.isfinite().all():
                raise ValueError("Nonfinite archived word response")
            origins = {w: [bench.queries[j] for j, _ in shard["contexts"][w]] for w in terms}
            cases[i] = dict(words=terms, evidence=value, origins=origins)
    if set(cases) != set(range(len(rows))) - pilot:
        raise ValueError("Expected the 192 reserved references")
    plan_root = root / "_checks/platonic_gallery_instruction" / bench.dataset / "train-256"
    plan_file = plan_root / "plan.pt"
    if not plan_file.exists():
        plan_file = plan_root / "paired/plan.pt"
    p = load_tensor(plan_file)
    if digest_file(plan_file) != plan_hash:
        raise ValueError("The published training plan changed during load")
    idx = sorted(cases)
    candidates = p["default"][p["candidates"][idx]].double()
    base = (p["queries"][idx, None].double() * candidates).sum(2)
    return rows, groups, folds, idx, [cases[i] for i in idx], base, p["ties"][idx], signatures


def training_examples(bench, lexicon, excluded, path):
    eligible = [i for i, q in enumerate(bench.queries) if q.reference not in excluded and q.target not in excluded]
    endpoints = [bench.queries[i] for i in eligible]
    # Only these background images' captions enter the training records.
    raw, files = training_captions(path, replace(bench, queries=endpoints + [replace(q, target=q.reference) for q in endpoints]))
    if excluded.intersection(raw):
        raise ValueError("An inspected image entered the caption supervision")
    bags = {n: mentioned(c) for n, c in raw.items()}
    support, positions, labels, weights = defaultdict(set), [], [], []
    supervised_queries = 0
    for i, q in zip(eligible, endpoints, strict=True):
        ref, target = bags[q.reference], bags[q.target]
        witnessed = set(lexicon[i]) & (ref ^ target)
        if witnessed:
            supervised_queries += 1
        for w in sorted(witnessed):
            positions.append(lexicon[i][w])
            labels.append(1. if w in target else -1.)
            weights.append(1. / len(witnessed))
            support[w].add(q.reference)
    weights = torch.tensor(weights)
    if len(set(labels)) != 2 or not len(weights):
        raise ValueError("Both directions need weakly witnessed training examples")
    report = dict(eligible_queries=len(eligible), supervised_queries=supervised_queries,
                  unique_training_references=len({q.reference for q in endpoints}), supervised_words=len(labels),
                  target_side_words=labels.count(1.), reference_side_words=labels.count(-1.),
                  excluded_benchmark_images=len(excluded), labeled_images=len(raw))
    return positions, torch.tensor(labels), weights, {w: len(refs) for w, refs in support.items()}, files, report


def fit_direction(tokens, stats, positions, y, mass, device):
    # Centered weighted ridge. One supervised query has total mass one.
    x = zunit(tokens[positions].to(device).float(), stats).double()
    y, mass = y.to(device).double(), mass.to(device).double()
    mass /= mass.sum()
    xmean, ymean = mass @ x, mass @ y
    x -= xmean
    gram = x.T @ (mass[:, None] * x)
    rhs = x.T @ (mass * (y-ymean))
    penalty = gram.diag().mean().item()
    if penalty <= 0:
        raise ValueError("Constant training hidden states")
    gram.diagonal().add_(penalty)
    weight = torch.linalg.solve(gram, rhs)
    return weight.float(), (ymean-xmean @ weight).float(), penalty


def query_weights(case, lookup, tokens, stats, head):
    terms = case["words"]
    if not terms:
        return torch.empty((0,), dtype=torch.float64), []
    x = zunit(tokens[[lookup[w] for w in terms]].to(stats.device).float(), stats)
    sign = (x @ head["weight"].to(stats.device) + head["bias"].to(stats.device)).clamp(-1, 1).cpu().double()
    n = torch.tensor([head["support"].get(w, 0) for w in terms], dtype=torch.float64)
    weights = sign * n / (n + SUPPORT)
    return weights, [dict(word=w, direction=float(s), training_references=int(count), weight=float(weight))
                     for w, s, count, weight in zip(terms, sign, n, weights, strict=True)]


def correction(evidence, weights):
    # Identical operation for every candidate, regardless of position or identity.
    return (evidence * weights[None, :, None]).sum(1) / max(1, len(weights))


def score_fold(fold, idx, groups, folds, cases, weights, base, ties):
    held = torch.tensor([folds[i] == fold for i in idx])
    blocked = {n for i, f in enumerate(folds) if f == fold for n in groups[i]}
    inner_rows, inner_delta, dropped = [], [], 0
    for j, i in enumerate(idx):
        if held[j] or blocked.intersection(groups[i]):
            continue
        case = cases[j]
        # Inner calibration cannot use any prototype source that touches this outer fold.
        safe = torch.tensor([all(q.reference not in blocked and q.target not in blocked for q in case["origins"][w])
                             for w in case["words"]], dtype=torch.bool)
        dropped += int((~safe).sum())
        if not safe.any():
            continue
        inner_rows.append(j)
        inner_delta.append(correction(case["evidence"], weights[j]*safe))
    if not inner_rows:
        raise ValueError(f"No image-disjoint inner calibration queries in fold {fold}")
    raw = torch.stack([correction(cases[j]["evidence"], weights[j]) for j in held.nonzero().flatten().tolist()])
    cal = base[inner_rows]
    delta = torch.stack(inner_delta)
    out, fits = [], {}
    # Match ordinary cross-candidate score spread on inner references only, then maximize
    # their five-way target likelihood. Positive scaling and alpha are constant across test queries.
    for k, mode in enumerate(("patch", "whole")):
        d = delta[:, :, k]
        signal = (d - d.mean(1, keepdim=True)).square().mean().sqrt().item()
        spread = (cal - cal.mean(1, keepdim=True)).square().mean().sqrt().item()
        scale = spread / signal if signal > 0 else 0.
        fixed = (cal - cal[:, :1]) / TEMP
        extended = fixed + scale * (d - d[:, :1]) / TEMP
        mask = torch.ones_like(fixed, dtype=torch.bool)
        alpha, trace = fit_weight((fixed, extended, mask), torch.ones(len(cal), dtype=torch.bool))
        strength = alpha * scale
        out.append(base[held] + strength * raw[:, :, k])
        fits[mode] = dict(alpha=alpha, calibration_scale=scale, additive_strength=strength,
                          inner_nll_before=trace[0][1], inner_nll_after=float((fixed+alpha*(extended-fixed)).logsumexp(1).mean()))
    return dict(rows=held.nonzero().flatten(), inner_rows=inner_rows, dropped_inner_word_instances=dropped,
                fits=fits, patch=out[0], whole=out[1], ties=ties[held])


def metrics(ties, fixed, scores):
    info = measure(dict(ties=ties), fixed, scores)
    rival_ahead = ((scores[:, 1:] > scores[:, :1]) |
                   ((scores[:, 1:] == scores[:, :1]) & (ties[:, 1:] < ties[:, :1])))
    info["top1_pct"] = interval((100.*(~rival_ahead.any(1))).tolist())
    return info


@torch.inference_mode()
def run(args, rank, world, device):
    bench = load_split(args.data_root, args.dataset, "train", show_progress=rank == 0)
    lens = args.runs / "_checks/platonic_context_lens" / args.dataset / "train-256"
    _, _, tokens, offsets, packed, tokenizer_sha = read_inputs(args, bench)
    hashes = dict(packed=packed, tokenizer=tokenizer_sha)
    rows, groups, folds, idx, cases, base, ties, shards = scoring_inputs(bench, args.runs, lens, hashes)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, use_fast=True)
    lexicon = make_lexicon(bench, tokenizer, offsets, rank == 0)
    background = training_examples(bench, lexicon, {n for group in groups for n in group}, args.dqu_root)
    positions, labels, mass, support, files, coverage = background
    if files != read_json(lens / "config.json")["dqu_files"]:
        raise ValueError("Caption source differs from the published experiment")
    cfg = dict(dataset=args.dataset, split="train", code=digest_file(Path(__file__)), direction_files=shards,
               lens_manifest=digest_file(lens / "config.json"), normalization=digest_file(lens / "normalization.pt"),
               dqu_files=files, support_shrinkage=SUPPORT, seed=42, **hashes)
    dest = args.runs / "_checks/platonic_word_verification" / args.dataset / "train-192"
    with stage_directory(dest, cfg, args.clean, rank):
        if (dest / "summary.json").is_file():
            if rank == 0:
                print(read_json(dest / "summary.json"), flush=True)
            return
        stats = load_tensor(lens / "normalization.pt")["text"].to(device)
        if rank == 0 and not (dest / "readout.pt").is_file():
            weight, bias, penalty = fit_direction(tokens, stats, positions, labels, mass, device)
            save_tensor(dest / "readout.pt", dict(weight=weight.cpu(), bias=bias.cpu(), support=support, penalty=penalty))
        synchronize()
        head = load_tensor(dest / "readout.pt")
        predicted = [query_weights(case, lexicon[rows[i]], tokens, stats, head) for case, i in zip(cases, idx, strict=True)]
        weights = [p[0] for p in predicted]
        for fold in tqdm(range(rank, 3, world), desc="Fit held-out correction strengths", disable=rank != 0):
            path = dest / f"fold-{fold}.pt"
            if not path.exists():
                save_tensor(path, score_fold(fold, idx, groups, folds, cases, weights, base, ties))
        synchronize()
        if rank == 0:
            views = {k: torch.empty_like(base) for k in ("patch", "whole")}
            fits = []
            for f in range(3):
                part = load_tensor(dest / f"fold-{f}.pt")
                at = part["rows"]
                if not torch.equal(part["ties"], ties[at]):
                    raise ValueError("Candidate tie order changed")
                for key, matrix in views.items():
                    matrix[at] = part[key]
                fits.append(dict(fold=f, held_out=len(at), calibration_references=len(part["inner_rows"]),
                                 excluded_inner_word_instances=part["dropped_inner_word_instances"], **part["fits"]))
            measurements = {k:metrics(ties, base, matrix) for k, matrix in dict(baseline=base, **views).items()}
            report = dict(dataset=args.dataset, references=len(idx), training_coverage=coverage, fit=fits,
                          metrics=measurements, patch_minus_whole=metrics(ties, views["whole"], views["patch"]),
                          caveat="Training target explicitly included with four top retrieval rivals. Unlabeled rivals "
                                 "may also match. Conditional five-way measure, not a full-gallery validation metric.",
                          uncertainty="4000 paired reference bootstrap draws at fixed out-of-fold predictions")
            save_tensor(dest / "scores.pt", dict(keys=[bench.queries[rows[i]].key for i in idx], groups=[groups[i] for i in idx],
                        words=[p[1] for p in predicted], folds=[folds[i] for i in idx], ties=ties, baseline=base, **views))
            write_json(dest / "summary.json", report)
            print(report, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", required=True, choices=("fashioniq", "cirr"))
    cli.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    cli.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    cli.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    cli.add_argument("--dqu-root", type=Path, default=Path("../CIR_data/auxiliary/dqu_train_image_captions"))
    cli.add_argument("--clean", action="store_true")
    args = cli.parse_args()
    with distributed() as runtime:
        run(args, *runtime)
