"""Subtract a candidate's mean local token score against 64 independent training instructions."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import scope_signature
from runtime import digest_file, distributed, read_json, stage_directory, synchronize, write_json
from sr_lka.cache import _read
from sr_lka.cache_layer_edits import _check, cache_directory as edit_directory
from sr_lka.cache_pair_visual_layers import cache_directory as visual_directory, load_pair_visual_layers
from sr_lka.math_token_cache import _dest as packed_directory, load_packed_tokens
from sr_lka.probe_pair_local_layers import LAYERS, PAIR_SHARD, unit_tokens
from sr_lka.probe_pooled_pairs import interval, measures, sample_rows
from sr_lka.provenance import package_sources


SEED, BANK, TAU, DRAWS = 42, 64, .10, 2000


def select_train_queries(bench, counts, count=64):
    """Sample distinct train references, then one nonempty context instruction per reference."""
    if bench.split != "train" or len(counts) != len(bench.queries) or len(counts) != bench.total_queries:
        raise ValueError("Supply the complete training benchmark and token count per query")
    groups = defaultdict(list)
    for i, (q, n) in enumerate(zip(bench.queries, counts)):
        if q.caption.strip() and int(n) > 0:
            groups[q.reference].append(i)
    if not 0 < count <= len(groups):
        raise ValueError(f"Requested {count} distinct training references from {len(groups)} eligible")
    rng = random.Random(SEED)
    return [rng.choice(groups[ref]) for ref in rng.sample(sorted(groups), count)]


def train_bank(root, bench, device):
    ds = bench.dataset
    early, late = edit_directory(root, ds, "train", 14), packed_directory(root, ds, "train")
    cfg, status = read_json(early / "config.json"), read_json(early / "verified.json")
    native = root / ds / "main/cache/sr_lka/layer-28/all/config.json"
    native_hash = digest_file(native)
    if ((cfg["dataset"], cfg["layer"], cfg["split"], cfg["limit"]) != (ds, 14, "train", 0)
            or cfg["full_scope_sha256"] != scope_signature(bench) or cfg["native_source_sha256"] != native_hash
            or read_json(late / "config.json")["source_manifest"] != native_hash
            or status["config_sha256"] != digest_file(early / "config.json")
            or status["q0_and_counts_exact_rows"] != bench.total_queries):
        raise ValueError("Training layers use different input, native readout, or coverage")
    final = load_packed_tokens(root, ds, "train", bench)
    boundaries = final["offsets"].tolist()
    chosen = select_train_queries(bench, final["offsets"].diff().tolist(), BANK)
    selected = set(chosen)
    edits = {layer: {} for layer in LAYERS}
    for a, b in shards(bench.total_queries, cfg["file_rows"]):
        here = selected.intersection(range(a, b))
        if not here:
            continue
        path = shard_file(early / "queries", a, b, "pt")
        if digest_file(path) != status["shards_sha256"][path.name]:
            raise ValueError(f"Changed training token shard {path}")
        part = _read(path)
        _check(part, [q.key for q in bench.queries[a:b]], cfg["hidden"])
        offsets = part["offsets"].tolist()
        for i in here:
            j = i - a
            edits[14][i] = part["tokens"][offsets[j]:offsets[j+1]]
            edits[28][i] = final["tokens"][boundaries[i]:boundaries[i+1]]
            if edits[14][i].shape != edits[28][i].shape:
                raise ValueError(f"Layer token spans differ for {bench.queries[i].key}")
    counts = [len(edits[28][i]) for i in chosen]
    tokens = {l: unit_tokens(torch.cat([edits[l][i] for i in chosen]), device) for l in LAYERS}
    bank = [dict(row=i, query_id=q.key, reference=q.reference, caption=q.caption, tokens=n)
            for i, n in zip(chosen, counts) for q in [bench.queries[i]]]
    meta = dict(sample=bank, train_scope_sha256=cfg["full_scope_sha256"], native_sha256=native_hash,
                verified_sha256={str(layer): digest_file(d / "verified.json") for layer, d in [(14, early), (28, late)]})
    return tokens, counts, meta


def candidate_bias(tokens, lengths, image, device):
    visual = unit_tokens(image, device)
    if not len(visual):
        raise ValueError("Empty candidate patch collection")
    local = TAU * (torch.logsumexp((tokens @ visual.T) / TAU, dim=1) - math.log(len(visual)))
    # A long instruction gets the same total weight as a short one.
    return torch.stack([segment.mean() for segment in local.split(lengths)]).double().mean().item()


def shuffled_donors(names, galleries):
    categories = {k: set(v) for k, v in galleries.items()}
    groups = defaultdict(list)
    for name in sorted(names):
        membership = tuple(k for k in sorted(categories) if name in categories[k])
        if not membership:
            raise ValueError(f"Selected target missing from the official candidate sets: {name}")
        groups[membership].append(name)
    rng, donors = random.Random(SEED), {}
    for member in sorted(groups):
        group = groups[member]
        rng.shuffle(group)
        donors.update(zip(group, group[1:] + group[:1]))
    return donors


def compare(rows, biases, donors, previous):
    n = len(rows)
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=DRAWS) / n
    methods, comparisons, values = {}, {}, {}
    for layer in LAYERS:
        key = f"l{layer}"
        raw = np.array([row["scores"][key + "_local"] for row in rows], dtype=np.float64)
        if raw.shape != (n, 2, 2) or not np.isfinite(raw).all():
            raise ValueError(f"Unexpected native local matrices for {key}")
        baseline, _ = measures(raw)
        origin = previous["methods"][key + "_local"]
        if ((int(baseline["both_correct"].sum()), int(baseline["mean_assignment_correct"].sum()))
                != (origin["both_wins"], origin["assignment_wins"])):
            raise ValueError(f"Could not reproduce native wins for {key}")
        for mode in ("raw", "calibrated", "permuted"):
            differences = np.zeros((n, 2), dtype=np.float64)
            if mode != "raw":
                differences = np.array([[biases[t if mode == "calibrated" else donors[t]][key]
                                         for t in r["targets"]] for r in rows], dtype=np.float64)
            stats, _ = measures(raw - differences[:, None, :])
            drift = float(np.abs(stats["mean_margin"] - baseline["mean_margin"]).max())
            if not math.isfinite(drift) or drift > 1e-12:
                raise ValueError(f"Candidate-only correction changed the assignment margin: {drift}")
            # A shared column offset cancels exactly in the assignment. Explicitly preserve strict zero ties.
            flips = stats["mean_assignment_correct"] != baseline["mean_assignment_correct"]
            if np.any(flips & (baseline["mean_margin"] != 0)):
                raise ValueError("A non-tied assignment changed after candidate-only calibration")
            stats["mean_assignment_correct"] = baseline["mean_assignment_correct"]
            stats["mean_margin"] = baseline["mean_margin"]
            tag = f"{key}_{mode}"
            values[tag] = {k: stats[k].astype(float) for k in
                           ("both_correct", "directional_accuracy", "mean_assignment_correct", "mean_margin")}
            methods[tag] = dict(both_wins=int(stats["both_correct"].sum()),
                                assignment_wins=int(stats["mean_assignment_correct"].sum()),
                                metrics={k: interval(v, weights) for k, v in values[tag].items()},
                                max_abs_assignment_margin_drift=drift, roundoff_at_ties=int(flips.sum()))
        for after, before in (("calibrated", "raw"), ("permuted", "raw"), ("calibrated", "permuted")):
            a, b = values[f"{key}_{after}"], values[f"{key}_{before}"]
            comparisons[f"{key}_{after}_minus_{before}"] = dict(
                both_fixed=int((a["both_correct"] > b["both_correct"]).sum()),
                both_broken=int((a["both_correct"] < b["both_correct"]).sum()),
                metrics={k: interval(a[k] - b[k], weights) for k in a})
    return methods, comparisons


@torch.inference_mode()
def run(args, rank, world, device):
    ds, root = args.dataset, args.output_root
    train = load_split(args.data_root, ds, "train")
    bank, lengths, manifest = train_bank(root, train, device)
    bench = load_split(args.data_root, ds, "val")
    original = root / "two_layers_14_28/local_pairs" / ds
    native = root / ds / "main/analysis/sr_lka/math-val-features/config.json"
    previous = read_json(original / "summary.json")
    pairs, _, sample_hash = sample_rows(root / ds, bench, read_json(native))
    visual = visual_directory(root, ds)
    if ((previous["dataset"], previous["split"], previous["references"], previous["limit"], previous["tau"])
            != (ds, "val", len(pairs), 0, TAU) or previous["sample_sha256"] != sample_hash
            or previous["scope_sha256"] != scope_signature(bench) or previous["native_sha256"] != digest_file(native)
            or previous["visual_sha256"] != digest_file(visual / "verified.json")):
        raise ValueError("Native local scores and fixed validation pairs have different provenance")
    paths = [shard_file(original / "scores", a, b, "json") for a, b in shards(len(pairs), PAIR_SHARD)]
    scored = [r for path in paths for r in read_json(path)]
    for row, ref in zip(scored, pairs, strict=True):
        if any(row[k] != ref[k] for k in ("reference", "targets", "ids", "captions")):
            raise ValueError("Native local score rows differ from the original paired references")
    names = read_json(visual / "config.json")["selected_ids"]
    if len(set(names)) != len(names) or set(names) != {t for r in pairs for t in r["targets"]}:
        raise ValueError("Candidate cache and the fixed paired targets differ")
    overlap = set(q["reference"] for q in manifest["sample"]) & {
        name for q in bench.queries for name in (q.reference, q.target)}
    if overlap:
        raise ValueError(f"Selected training references overlap validation images: {sorted(overlap)}")
    dest = root / "two_layers_14_28/querybank" / ds
    identity = dict(dataset=ds, seed=SEED, bank=manifest, tau=TAU, coefficient=1., draws=DRAWS, device=device.type,
                    sample_sha256=sample_hash, references=len(pairs), visual_sha256=previous["visual_sha256"],
                    local_sha256=digest_file(original / "summary.json"),
                    local_shards_sha256={p.name: digest_file(p) for p in paths},
                    source=package_sources("probe_layer_querybank.py", "probe_pair_local_layers.py", "probe_pooled_pairs.py",
                                           "cache_layer_edits.py", "math_token_cache.py", "cache_pair_visual_layers.py"))
    with stage_directory(dest, identity, args.clean, rank):
        if (dest / "summary.json").is_file():
            return
        pending = [(a, b) for a, b in shards(len(names), 16, rank, world)
                   if not shard_file(dest / "biases", a, b, "json").is_file()]
        if pending:
            images, meta = load_pair_visual_layers(root, ds, bench)
            if meta["selected_ids"] != names or meta["sample_sha256"] != sample_hash:
                raise ValueError("Validation target token cache identity changed")
            for a, b in tqdm(pending, desc=f"Candidate backgrounds {ds}", disable=rank != 0):
                records = [dict(image_id=t, **{f"l{l}": candidate_bias(bank[l], lengths, images[t][l], device)
                                               for l in LAYERS}) for t in names[a:b]]
                write_json(shard_file(dest / "biases", a, b, "json"), records)
        synchronize()
        if rank == 0:
            records = [r for a, b in shards(len(names), 16)
                       for r in read_json(shard_file(dest / "biases", a, b, "json"))]
            if ([r["image_id"] for r in records] != names
                    or any(not math.isfinite(r[f"l{l}"]) for r in records for l in LAYERS)):
                raise ValueError("Incomplete, misordered, or nonfinite candidate background scores")
            biases = {r["image_id"]: r for r in records}
            donors = shuffled_donors(names, bench.galleries)
            methods, comparisons = compare(scored, biases, donors, previous)
            write_json(dest / "candidate_biases.json", [dict(**r, permuted_donor=donors[r["image_id"]]) for r in records])
            write_json(dest / "summary.json", dict(**identity, candidates=len(names), methods=methods, comparisons=comparisons,
                       singleton_permutation_strata=sum(a == b for a, b in donors.items()),
                       interpretation="Paired two-choice diagnostic on one sampled pair per validation reference. "
                       "Candidate bias is its average local score across equally weighted training instructions. "
                       "Both-correct requires both strict directional wins. Equal reference bootstrap weights "
                       "produce the paired 95% intervals conditional on this fixed training bank. The same within-gallery "
                       "donor permutation is used for both layers. Official full-gallery rankings are not evaluated here."))
            for key, value in methods.items():
                print(f"{ds} {key} both={value['both_wins']}/{len(pairs)} assignment={value['assignment_wins']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or (args.device == "cpu" and int(os.environ.get("WORLD_SIZE", "1")) != 1):
        parser.error("Supply positive CPU threads. Use CUDA for torchrun with multiple ranks.")
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    with (distributed() if args.device == "cuda" else nullcontext((0, 1, torch.device("cpu")))) as runtime:
        run(args, *runtime)


if __name__ == "__main__":
    main()
