"""Match two same-reference edits to their two targets using frozen tokens from the same layer."""

import argparse
from contextlib import nullcontext
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, scope_signature
from runtime import digest_file, distributed, read_json, stage_directory, synchronize, write_json
from sr_lka.cache import _read
from sr_lka.cache_layer_edits import _check, cache_directory as edit_directory
from sr_lka.cache_pair_visual_layers import cache_directory as visual_directory, load_pair_visual_layers
from sr_lka.math_token_cache import _dest as packed_directory, load_packed_tokens
from sr_lka.probe_pooled_pairs import interval, measures, sample_rows
from sr_lka.provenance import package_sources


LAYERS = (14, 28)
POOLS = ("local", "mean")
PAIR_SHARD = 16


def edit_tokens(args, bench, needed, native_hash):
    early = edit_directory(args.output_root, args.dataset, "val", 14)
    cfg, status = read_json(early / "config.json"), read_json(early / "verified.json")
    n = len(bench.queries)
    if (cfg["full_scope_sha256"] != scope_signature(bench) or cfg["native_source_sha256"] != native_hash
            or (cfg["dataset"], cfg["layer"], cfg["split"], cfg["limit"]) != (bench.dataset, 14, "val", 0)
            or status["config_sha256"] != digest_file(early / "config.json")
            or status["q0_and_counts_exact_rows"] != n):
        raise ValueError("Layer-14 edits do not match the verified complete validation readout")
    packed = packed_directory(args.output_root, args.dataset, "val")
    if read_json(packed / "config.json")["source_manifest"] != native_hash:
        raise ValueError("Layer-28 edits use a different native validation readout")
    final = load_packed_tokens(args.output_root, args.dataset, "val", bench)
    result = {}
    for a, b in shards(n, cfg["file_rows"]):
        keys = [r.key for r in bench.queries[a:b]]
        if needed.isdisjoint(keys):
            continue
        file = shard_file(early / "queries", a, b, "pt")
        if digest_file(file) != status["shards_sha256"][file.name]:
            raise ValueError(f"Changed layer-14 edit tokens in {file}")
        part = _read(file)
        _check(part, keys, cfg["hidden"])
        offsets = part["offsets"].tolist()
        bounds = final["offsets"][a:b+1].tolist()
        for j, key in enumerate(keys):
            if key in needed:
                e = part["tokens"][offsets[j]:offsets[j+1]]
                t = final["tokens"][bounds[j]:bounds[j+1]]
                if e.shape != t.shape:
                    raise ValueError(f"Layer-14 and layer-28 edit span differs for {key}")
                result[key] = {14: e, 28: t}
    if result.keys() != needed:
        raise ValueError("Missing selected edit IDs")
    return result


def unit_tokens(values, device):
    v = values.to(device=device, dtype=torch.float32)
    if v.ndim != 2 or v.shape[1] != 2048 or not v.isfinite().all() or v.norm(dim=1).le(0).any():
        raise ValueError("Expected finite, nonzero token vectors in the original hidden width")
    return F.normalize(v, dim=1)


def score_pair(row, text, images, tau, device):
    scores = {}
    counts = {}
    for layer in LAYERS:
        edits = [unit_tokens(text[key][layer], device) for key in row["ids"]]
        visual = [unit_tokens(images[key][layer], device) for key in row["targets"]]
        if not all(len(x) for x in visual):
            raise ValueError(f"Empty visual patch span for target pair {row['targets']}")
        matrices = {pool: torch.empty(2, 2, device=device) for pool in POOLS}
        for i, e in enumerate(edits):
            for j, v in enumerate(visual):
                if len(e):
                    cosine = e @ v.T
                    local = tau * (torch.logsumexp(cosine / tau, dim=1) - math.log(len(v)))
                    matrices["local"][i, j] = local.mean()
                    matrices["mean"][i, j] = cosine.mean()
                else:
                    # An empty instruction abstains between both targets and remains in the denominator.
                    for matrix in matrices.values():
                        matrix[i, j] = 0.
        scores.update({f"l{layer}_{pool}": m.cpu().tolist() for pool, m in matrices.items()})
        counts[layer] = [list(map(len, edits)), list(map(len, visual))]
    if counts[14] != counts[28]:
        raise ValueError(f"Layer token spans differ for reference {row['reference']}")
    return dict(reference=row["reference"], ids=row["ids"], targets=row["targets"], captions=row["captions"],
                edit_tokens=counts[14][0], visual_tokens=counts[14][1], scores=scores)


def summary(rows, draws):
    n = len(rows)
    weights = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=draws) / n
    methods, values, contrasts = {}, {}, {}
    for method in rows[0]["scores"]:
        matrix = np.asarray([r["scores"][method] for r in rows], dtype=np.float64)
        if matrix.shape != (n, 2, 2) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid saved score matrices for {method}")
        for label, scores in ((method, matrix), (method + "_swap", matrix[:, ::-1])):
            v, _ = measures(scores)
            v["assignment_tie"] = v["mean_margin"] == 0
            v["directional_tie"] = ((v["margin_A"] == 0).astype(float) + (v["margin_B"] == 0)) / 2
            values[label] = {k: np.asarray(x, dtype=float) for k, x in v.items()}
            methods[label] = {"metrics": {k: interval(x, weights) for k, x in values[label].items()},
                              "both_wins": int(v["both_correct"].sum()),
                              "assignment_wins": int(v["mean_assignment_correct"].sum()),
                              "assignment_ties": int(v["assignment_tie"].sum()),
                              "tied_directions": int(2 * v["directional_tie"].sum())}
        # Uniformly retaining or swapping labels within each reference defines the conditional chance rate.
        real, swap = values[method], values[method + "_swap"]
        if not np.array_equal(real["mean_margin"], -swap["mean_margin"]):
            raise ValueError("Within-reference label swapping should reverse the assignment margin")
        methods[method]["random_assignment_expectation"] = {
            key: interval((real[key]+swap[key])/2, weights) for key in
            ("both_correct", "directional_accuracy", "mean_assignment_correct", "mean_margin")}
    checks = [(f"l14_{pool}", f"l28_{pool}") for pool in POOLS]
    checks += [(f"l{layer}_local", f"l{layer}_mean") for layer in LAYERS]
    checks += [(k, k + "_swap") for k in list(methods) if not k.endswith("_swap")]
    for after, before in checks:
        a, b = values[after], values[before]
        contrasts[f"{after}_minus_{before}"] = {
            "metrics": {k: interval(x - b[k], weights) for k, x in a.items()},
            "both_fixed": int(((a["both_correct"] == 1) & (b["both_correct"] == 0)).sum()),
            "both_broken": int(((a["both_correct"] == 0) & (b["both_correct"] == 1)).sum())}
    return dict(references=n, empty_instructions=sum(r["edit_tokens"].count(0) for r in rows),
                methods=methods, comparisons=contrasts)


@torch.inference_mode()
def run(args, rank, world, device):
    ds = args.dataset
    root = args.output_root / ds
    bench = load_split(args.data_root, ds, "val")
    native = root / "main/analysis/sr_lka/math-val-features/config.json"
    native_hash = digest_file(native)
    cfg = read_json(native)
    rows, _, sample_hash = sample_rows(root, bench, cfg)
    all_targets = {key for r in rows for key in r["targets"]}
    rows = rows[:args.limit] if args.limit else rows
    scope = scope_signature(bench)
    if cfg["scope_sha256"] != scope or cfg["protocol"] != PROTOCOL:
        raise ValueError("Frozen native validation manifest differs from the sampled validation pairs")
    visual = visual_directory(args.output_root, ds)
    early = edit_directory(args.output_root, ds, "val", 14)
    late = packed_directory(args.output_root, ds, "val")
    identity = dict(dataset=ds, split="val", scope_sha256=scope, sample_sha256=sample_hash,
                    native_sha256=native_hash, visual_sha256=digest_file(visual / "verified.json"),
                    edit_sha256={str(k): digest_file(d / "verified.json") for k, d in [(14, early), (28, late)]},
                    tau=args.tau, draws=args.draws, seed=42, references=len(rows), limit=args.limit,
                    arithmetic="FP32 cosine, FP64 summaries", device=device.type,
                    source=package_sources("probe_pair_local_layers.py", "probe_pooled_pairs.py",
                                           "math_token_cache.py", "cache_layer_edits.py", "cache_pair_visual_layers.py"))
    dest = args.output_root / "two_layers_14_28/local_pairs" / ds
    if args.limit:
        dest = dest.parent / f"{ds}_first{args.limit}"
    with stage_directory(dest, identity, args.clean, rank):
        if (dest / "summary.json").is_file():
            return
        pending = [(a,b) for a,b in shards(len(rows), PAIR_SHARD, rank, world)
                   if not shard_file(dest / "scores", a, b, "json").is_file()]
        if pending:
            images, image_meta = load_pair_visual_layers(args.output_root, ds, bench)
            if (set(images) != all_targets or image_meta["sample_sha256"] != sample_hash
                    or image_meta["gallery"] != cfg["gallery"]):
                raise ValueError("Target patch cache and edit pairs differ in sample or frozen validation gallery")
            needed = {key for a,b in pending for row in rows[a:b] for key in row["ids"]}
            text = edit_tokens(args, bench, needed, native_hash)
            for a, b in tqdm(pending, desc="Match paired edits to target patches", disable=rank != 0):
                scores = [score_pair(row, text, images, args.tau, device) for row in rows[a:b]]
                write_json(shard_file(dest / "scores", a, b, "json"), scores)
        synchronize()
        if rank == 0:
            scored = [r for a,b in shards(len(rows), PAIR_SHARD)
                      for r in read_json(shard_file(dest / "scores", a, b, "json"))]
            for r, original in zip(scored, rows, strict=True):
                if any(r[k] != original[k] for k in ("reference", "ids", "targets", "captions")):
                    raise ValueError("Cached score rows disagree with the fixed validation pairs")
            report = summary(scored, args.draws)
            write_json(dest / "summary.json", dict(**identity, **{k:v for k,v in report.items() if k != "references"},
                       unit="Rates and rate differences use fractions; margins use the score scale.",
                       scoring="Edit token rows and target visual token columns are unit normalized in FP32. Local uses "
                               "mean over edit tokens of tau*log(mean over patches of exp(cos/tau)); mean uses all cosines.",
                       interpretation="Frozen, label-defined two-choice diagnostic with one pair per validation reference. "
                                      "A positive assignment margin is half the diagonal sum minus half the off-diagonal sum. "
                                      "A swap exchanges whole instructions within reference, so the assignment margin changes sign. "
                                      "Ties are not wins. Chance uniformly retains or swaps the labels per pair. This readout "
                                      "cannot establish spatial grounding or full-gallery recall."))
            for k, v in report["methods"].items():
                if not k.endswith("_swap"):
                    print(f"{ds} {k}: both {v['both_wins']}/{len(rows)}, "
                          f"assignment {v['assignment_wins']}/{len(rows)}, tied {v['assignment_ties']}")
            print(f"Wrote {dest / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["fashioniq", "cirr"], required=True)
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--tau", type=float, default=.10)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--limit", type=int, default=0, help="First N of the original fixed 512 pairs for debugging")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.tau) or args.tau <= 0 or not 0 <= args.limit <= 512 or args.draws < 2 or args.threads < 1:
        parser.error("Expected positive temperature and CPU threads, 0–512 pairs, and at least two draws")
    if args.device == "cpu" and int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Use one CPU process or pass --device cuda for torchrun")
    torch.set_num_threads(args.threads)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    with (distributed() if args.device == "cuda" else nullcontext((0, 1, torch.device("cpu")))) as runtime:
        run(args, *runtime)


if __name__ == "__main__":
    main()
