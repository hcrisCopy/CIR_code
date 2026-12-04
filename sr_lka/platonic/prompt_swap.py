"""Diagnose native versus task-instructed frozen Qwen queries on full original validation."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shards, shard_file
from metrics import PROTOCOL, normalized_features, rank_query, scope_signature
from runtime import digest_file, distributed, read_json, stage_directory, synchronize, write_json
from sr_lka.experiments.text_view import native_terminals
from sr_lka.features import load_tensor
from sr_lka.platonic.assignment_inference import assignment_coordinates
from sr_lka.platonic.raw_verify import official_gallery
from sr_lka.platonic.target_intent import PROMPT, read_vectors
from sr_lka.platonic.transfer import dino_cache, load_dino, native_stage


def summarize_clusters(rows):
    """Macro-average category estimates and resample whole references inside each category."""
    if not rows:
        return dict(observations=0, references=0, estimates={})
    fields = list(rows[0]["values"])
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["category"]][row["reference"]].append([row["values"][f] for f in fields])
    rng = np.random.default_rng(42)
    point, bootstrap = [], []
    for category in sorted(grouped):
        parts = grouped[category]
        totals = np.array([np.sum(parts[r], axis=0) for r in sorted(parts)], dtype=np.float64)
        sizes = np.array([len(parts[r]) for r in sorted(parts)])
        point.append(totals.sum(0) / sizes.sum())
        draws = []
        for _ in range(75):
            sample = rng.integers(len(parts), size=(40, len(parts)))
            draws.append(totals[sample].sum(1) / sizes[sample].sum(1)[:, None])
        bootstrap.append(np.concatenate(draws))
    means = np.mean(point, 0)
    lo, hi = np.quantile(np.mean(bootstrap, axis=0), [.025, .975], axis=0)
    return dict(observations=len(rows), references=sum(map(len, grouped.values())), categories=sorted(grouped),
                estimates={f: dict(mean=float(m), low=float(l), high=float(u))
                           for f, m, l, u in zip(fields, means, lo, hi, strict=True)})


def compare(default, task):
    """Rows are candidate margins; return one observation per query (strict wins, ties are non-wins)."""
    won, now = default > 0, task > 0
    return dict(default_margin=float(default.mean()), task_margin=float(task.mean()),
                delta_margin=float((task - default).mean()), margin_improved_pct=100.*float((task > default).mean()),
                default_win_pct=100.*float(won.mean()), task_win_pct=100.*float(now.mean()),
                delta_win_pp=100.*float(now.mean() - won.mean()), gained_pct=100.*float((~won & now).mean()),
                lost_pct=100.*float((won & ~now).mean()))


def paired_edits(bench, positions, images, q0, qtask):
    groups = defaultdict(list)
    for i, query in enumerate(bench.queries):
        groups[query.category, query.reference].append(i)
    texts = [" ".join(q.caption.casefold().split()) for q in bench.queries]
    pairs = []
    for (category, ref), rows in groups.items():
        for a, b in combinations(rows, 2):
            qa, qb = bench.queries[a], bench.queries[b]
            if texts[a] == texts[b] or qa.target == qb.target:
                continue
            difference = images[positions[qa.target]] - images[positions[qb.target]]
            # Compare each query with its own labeled target versus the other one.
            da, db = float(q0[a] @ difference), float(-q0[b] @ difference)
            ta, tb = float(qtask[a] @ difference), float(-qtask[b] @ difference)
            before, after = da + db, ta + tb
            values = compare(np.array([before]), np.array([after]))
            both_before, both_after = (da > 0 and db > 0), (ta > 0 and tb > 0)
            per_query_before, per_query_after = 50.*(int(da > 0) + int(db > 0)), 50.*(int(ta > 0) + int(tb > 0))
            values.update(default_individual_correct_pct=per_query_before, task_individual_correct_pct=per_query_after,
                          individual_correct_delta_pp=per_query_after - per_query_before,
                          default_both_correct_pct=100.*both_before, task_both_correct_pct=100.*both_after,
                          both_correct_delta_pp=100.*(int(both_after) - int(both_before)),
                          both_gained_pct=100.*(both_after and not both_before),
                          both_lost_pct=100.*(both_before and not both_after))
            pairs.append(dict(category=category, reference=ref, keys=[qa.key, qb.key], targets=[qa.target, qb.target],
                              default_individual=[da, db], task_individual=[ta, tb], values=values))
    summary = summarize_clusters(pairs)
    summary.update(queries_covered=len({k for row in pairs for k in row["keys"]}),
                   sum_gained=sum(bool(r["values"]["gained_pct"]) for r in pairs),
                   sum_lost=sum(bool(r["values"]["lost_pct"]) for r in pairs),
                   both_gained=sum(bool(r["values"]["both_gained_pct"]) for r in pairs),
                   both_lost=sum(bool(r["values"]["both_lost_pct"]) for r in pairs))
    return pairs, summary


def preceding_candidates(query, ids, index, scores, published):
    # Mirror the exact official NumPy order/ties and require all official per-query fields to match.
    if rank_query(query, ids, scores, index) != published:
        raise ValueError(f"Parent rank parity failed at {query.key}")
    scores = scores.copy()
    source = index[query.reference]
    scores[source] = -10e10
    order = np.argsort(-scores)
    order = order[order != source]
    stop = published["global_rank"] - 1
    if order[stop] != index[query.target]:
        raise ValueError(f"Target position differs from the official global rank at {query.key}")
    return order[:stop]


def neighbor_records(args, bench, native_dir, parent_dir, native, assignment, images, q0, qtask, dest, rank, world):
    names = list(bench.image_paths)
    positions = {n: i for i, n in enumerate(names)}
    tables, image_tables, by_cat = {}, {}, {}
    for cat, ids in bench.galleries.items():
        cols = [positions[n] for n in ids]
        tables[cat] = (normalized_features(native[cols]), normalized_features(assignment[cols]))
        image_tables[cat] = images[cols]
        by_cat[cat] = {n: i for i, n in enumerate(ids)}
    batch = read_json(native_dir / "config.json")["batch_size"]
    parts = dest / "preceding"
    for a, b in tqdm(list(shards(len(bench.queries), batch, rank, world)), disable=rank != 0,
                     desc=f"Compare changes against higher-ranked candidates ({args.dataset})"):
        path = shard_file(parts, a, b, "json")
        if path.is_file():
            continue
        rows = bench.queries[a:b]
        data = load_tensor(shard_file(parent_dir / "query_features", a, b, "pt"))
        if data["ids"] != [q.key for q in rows]:
            raise ValueError(f"Raw query feature identities disagree at row {a}")
        vectors = (normalized_features(data["features"]), normalized_features(torch.cat((data["features"], data["extra"]), 1)))
        archived = [read_json(shard_file(d / "rankings", a, b, "json")) for d in (native_dir, parent_dir)]
        records = [dict(key=q.key, reference=q.reference, category=q.category) for q in rows]
        for cat in dict.fromkeys(q.category for q in rows):
            which = [i for i, q in enumerate(rows) if q.category == cat]
            old = q0[a:b][which] @ image_tables[cat].T
            new = qtask[a:b][which] @ image_tables[cat].T
            for p, label in enumerate(("native", "assignment")):
                scores = vectors[p][which] @ tables[cat][p].T
                for j, i in enumerate(which):
                    q = rows[i]
                    pos = by_cat[cat][q.target]
                    ahead = preceding_candidates(q, bench.galleries[cat], by_cat[cat], scores[j], archived[p][i])
                    info = dict(target_rank=len(ahead) + 1)
                    for name, selected in (("all_ahead", ahead), ("top10_ahead", ahead[:10]), ("top1_ahead", ahead[:1])):
                        if len(selected):
                            result = compare(old[j, pos] - old[j, selected], new[j, pos] - new[j, selected])
                            info[name] = dict(candidates=len(selected), values=result)
                    records[i][label] = info
        write_json(path, records)
    synchronize()
    if rank != 0:
        return
    full = [r for a, b in shards(len(bench.queries), batch) for r in read_json(shard_file(parts, a, b, "json"))]
    if [r["key"] for r in full] != [q.key for q in bench.queries]:
        raise ValueError("Incomplete diagnostic query coverage")
    report = {}
    for label in ("native", "assignment"):
        report[label] = {}
        for scope in ("all_ahead", "top10_ahead", "top1_ahead"):
            eligible = [dict(category=r["category"], reference=r["reference"], **r[label][scope])
                        for r in full if scope in r[label]]
            report[label][scope] = dict(**summarize_clusters(eligible),
                                        comparisons=sum(r["candidates"] for r in eligible),
                                        already_first=len(full) - len(eligible))
    return report


@torch.inference_mode()
def run(args, rank, world, device):
    bench = load_split(args.data_root, args.dataset, "val", show_progress=rank == 0)
    stage = native_stage(args)
    formal = stage.parents[1] / "eval/sr_lka/val/all"
    run_name = "sr_lka_edit_assignment_cached" if args.parent_source == "cached" else "sr_lka_edit_assignment"
    parent = args.runs / args.dataset / run_name / "eval/sr_lka/val/all"
    checks = args.runs / "_checks"
    weights = checks / "platonic_edit_assignment" / args.dataset
    prompt = checks / "platonic_target_intent" / args.dataset / "val"
    output = checks / "platonic_prompt_swap" / args.dataset / args.parent_source
    official, fitted, prompt_cfg = (read_json(d / "config.json") for d in (formal, parent, prompt))
    scope = scope_signature(bench)
    if (fitted["scope"] != scope or fitted["protocol"] != PROTOCOL or prompt_cfg["scope"] != scope
            or fitted["query_source"] != ("cached pooled edits" if args.parent_source == "cached" else "raw images")
            or fitted["official"] != digest_file(formal / "config.json") or fitted["axes"] != digest_file(weights / "axes.pt")
            or prompt_cfg["model"] != official["base_model"] or prompt_cfg["prompt"] != PROMPT):
        raise ValueError("Expected original complete val queries, matching Qwen weights and the common retrieval instruction")
    cfg = {}
    if rank == 0:
        cfg = dict(dataset=args.dataset, source=digest_file(Path(__file__)), scope=scope, protocol=PROTOCOL,
                   parent=digest_file(parent / "complete.json"), default_model=digest_file(formal / "config.json"),
                   task=digest_file(prompt / "complete.json"), dino=digest_file(dino_cache(args, "val").parent / "complete.json"),
                   prompt=PROMPT, bootstrap_draws=3000, seed=42)
    with stage_directory(output, cfg, args.clean, rank):
        if (output / "summary.json").is_file():
            if rank == 0:
                print(read_json(output / "summary.json"), flush=True)
            return
        frame = load_tensor(weights / "axes.pt")
        width = frame["image_pca"][0][0].numel()
        params = load_tensor(stage / "adapter.pt")["model_args"]
        gallery = official_gallery(bench, formal.parent / "gallery_cache", official, width + params["rank"] + 1)
        names = list(bench.image_paths)
        dino = load_dino(args, "val", SimpleNamespace(bench=bench, images=gallery, names=names))
        raw = F.normalize(gallery[:, :width], dim=1)
        extra = assignment_coordinates((raw, dino), frame, "image", device)
        joined = torch.cat((gallery, extra.cpu()), 1)
        images = normalized_features(gallery[:, :width])
        task = read_vectors(prompt, bench, list(range(len(bench.queries))))
        default = native_terminals(args.runs / args.dataset, SimpleNamespace(bench=bench, queries=task))
        q0, qtask = normalized_features(default), normalized_features(task)
        ahead = neighbor_records(args, bench, formal, parent, gallery, joined, images, q0, qtask, output, rank, world)
        if rank == 0:
            pairs, assignment = paired_edits(bench, {n: i for i, n in enumerate(names)}, images, q0, qtask)
            write_json(output / "edit_pairs.json", pairs)
            result = dict(dataset=args.dataset, split="val", queries=len(bench.queries), scope=scope, protocol=PROTOCOL,
                          parent_source=args.parent_source, parent_parity=True, same_reference=assignment,
                          higher_ranked=ahead, ci="95% paired reference-cluster percentile, category macro, 3000 draws",
                          margins="Frozen Qwen query cosine with the annotated target minus alternative candidate cosine.",
                          interpretation="Higher-ranked candidates are unannotated alternatives, not verified negatives.")
            write_json(output / "summary.json", result)
            print(args.dataset, "pairs", len(pairs), "same-reference margin change",
                  assignment["estimates"].get("delta_margin"), "assignment top-10 margin change",
                  ahead["assignment"]["top10_ahead"]["estimates"].get("delta_margin"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=("cirr", "fashioniq"))
    p.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--parent-source", choices=("cached", "raw"), default="cached")
    p.add_argument("--clean", action="store_true")
    args = p.parse_args()
    with distributed() as runtime:
        run(args, *runtime)
