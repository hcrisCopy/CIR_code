"""Test train-query mean subtraction on the original full validation galleries, without fitting a head."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, scope_signature, summarize
from runtime import digest_file, inputs_signature, read_json, stage_directory, write_json
from sr_lka.cache import _ranges
from sr_lka.math_token_cache import load_packed_tokens
from sr_lka.math_val_cache import load_val_features, rank_vectors
from sr_lka.probe_layer_querybank import select_train_queries
from sr_lka.probe_geometry import read_rows
from sr_lka.probe_readout import read_query_states
from sr_lka.provenance import package_sources
from sr_lka.summarize_experiments import ENDPOINTS, paired_effect
from sr_lka.train_math_head import RetrievalHead


PLANE = "math_layers_plain28"
ARMS = ("original", "subtract_train_mean", "subtract_permuted_mean")


def plane_vectors(root, bench, native, adapter):
    dest = root / PLANE / "eval/math_head/val/all"
    cfg = read_json(dest / "config.json")
    if ((cfg["dataset"], cfg["run"], cfg["arm"], cfg["mode"], cfg["split"], cfg["limit"]) !=
            (bench.dataset, PLANE, "plain28", "math_head", "val", 0)
            or cfg["scope_sha256"] != scope_signature(bench) or cfg["protocol"] != PROTOCOL
            or cfg["adapter_sha256"] != digest_file(adapter) or cfg["val_features"] != native["config_sha256"]):
        raise ValueError("Saved plain28 validation queries do not match the current model, data or scope")
    chunks = []
    for a,b in shards(len(bench.queries), cfg["head_batch"]):
        part = torch.load(shard_file(dest / "queries", a, b, "pt"), map_location="cpu", weights_only=True)
        if part["ids"] != [q.key for q in bench.queries[a:b]] or len(part["vectors"]) != b-a:
            raise ValueError("Saved validation vectors do not match the official query order")
        chunks.append(part["vectors"])
    return torch.cat(chunks)


@torch.inference_mode()
def training_banks(args, ds, bench, root, native):
    raw = root / "main/cache/sr_lka/layer-28/all"
    cfg = read_json(raw / "config.json")
    if (cfg["kind"], cfg["layer"], cfg["base_model"]) != ("sr_lka_raw", 28, native["gallery"]["base_model"]):
        raise ValueError("Training queries and validation gallery come from different frozen readouts")
    tokens = load_packed_tokens(args.output_root, ds, "train", bench)
    counts = tokens["offsets"].diff()
    indices = select_train_queries(bench, counts, count=64)
    rows = [bench.queries[i] for i in indices]
    if len(rows) != 64 or len({q.reference for q in rows}) != 64 or (counts[indices] <= 0).any():
        raise ValueError("Expected 64 nonempty training queries with distinct reference images")
    # Read just the selected frozen q, edit-token spans and image-only references, without building a new cache.
    if cfg["inputs"] != inputs_signature(args, bench):
        raise ValueError("Original training annotations or input images differ from the raw layer-28 source")
    names = list(dict.fromkeys(s for row in bench.queries for s in (row.reference, row.target)))
    by_name = {name: i for i, name in enumerate(names)}
    width, hidden = cfg["batch_size"], cfg["hidden_size"]
    q, edit, empty = read_query_states(raw / "raw/queries", bench.queries, indices, width, hidden)
    if empty:
        raise ValueError("Actual raw query has an empty edit despite the verified packed count")
    references = read_rows(raw / "image_summaries", "embedding", names, [by_name[r.reference] for r in rows],
                           _ranges(len(names), width), (hidden,))
    ref = F.normalize(references, dim=1)
    train_dir = root / PLANE / "train/math_head"
    train_cfg = read_json(train_dir / "config.json")
    adapter = train_dir / "adapter.pt"
    state = torch.load(adapter, map_location="cpu", weights_only=True)
    if ((train_cfg["arm"], train_cfg["structure"], train_cfg["limit"], train_cfg["split"]) !=
            ("plain28", "plane", 0, "train") or train_cfg["raw_cache"] != digest_file(raw / "config.json")
            or train_cfg["train_scope"] != scope_signature(bench) or state["dataset"] != ds
            or state["arm"] != "plain28" or state["base_model"] != cfg["base_model"]):
        raise ValueError("Wrong plain28 training head or frozen training feature source")
    head = RetrievalHead(state["hidden"], state["width"], "plane").eval()
    head.load_state_dict(state["head"])
    bank = {"base": q, "plain28": head(q, ref, edit)}
    sample = [dict(index=i, query_id=r.key, reference=r.reference, edit_token_count=int(counts[i]))
              for i,r in zip(indices, rows, strict=True)]
    return bank, sample, adapter


def check_original(records, stats, dest, bench, native, base):
    if base and stats != native["result"]:
        raise ValueError("Base replay differs from the original frozen validation metrics")
    if dest is None:
        return "verified native validation replay"
    cfg, saved = read_json(dest / "config.json"), read_json(dest / "metrics.json")
    if (saved["protocol"] != PROTOCOL or saved["scope_sha256"] != scope_signature(bench)
            or saved["partial"] or any(saved[k] != v for k,v in stats.items())):
        raise ValueError(f"Original full validation metrics did not replay from {dest}")
    differences = 0
    for a,b in shards(len(records), cfg["batch_size"]):
        old = read_json(shard_file(dest / "rankings", a, b, "json"))
        for x,y in zip(records[a:b], old, strict=True):
            if x["key"] != y["key"]:
                raise ValueError("Native validation query orders differ")
            differences += x != y
    # The verified Base cache records any pre-existing per-query differences against an independent native run.
    expected = native["differing_query_records"] if base and "differing_query_records" in native else 0
    if differences != expected:
        raise ValueError(f"Expected {expected} original rank-record differences, found {differences}")
    return dict(official_metrics_exact=True, independently_saved_record_differences=differences)


def evaluate(args, ds):
    root = args.output_root / ds
    train = load_split(args.data_root, ds, "train")
    val = load_split(args.data_root, ds, "val")
    frozen, _, gallery, meta = load_val_features(args.output_root, ds, val)
    banks, selected, adapter = training_banks(args, ds, train, root, meta)
    original = {"base": frozen, "plain28": plane_vectors(root, val, meta, adapter)}
    out = args.output_root / "two_layers_14_28/train_query_center" / ds
    schema = dict(dataset=ds, split="val", protocol=PROTOCOL, val_scope=scope_signature(val),
                  val_cache=meta["config_sha256"], train_scope=scope_signature(train), train_sample=selected,
                  plane_sha256=digest_file(adapter), means_from="64 unit training query vectors per encoder",
                  coefficient=1, permutation_seed=42, bootstrap_seed=42, draws=args.draws,
                  source=package_sources("probe_train_query_center.py", "probe_layer_querybank.py",
                                         "math_val_cache.py", "train_math_head.py", "summarize_experiments.py"))
    with stage_directory(out, schema, args.clean, 0):
        if (out / "summary.json").is_file():
            print(f"Verified existing summary: {out / 'summary.json'}", flush=True)
            return
        fields = ENDPOINTS[ds]
        names = [key for key, _, _ in fields]
        names.append(f"mean({','.join(names)})")
        effects, absolute, all_hits, calibration = {}, {}, {}, {}
        for name, raw in original.items():
            train_unit = normalized_features(banks[name])
            mu = train_unit.mean(axis=0, dtype=np.float64).astype(np.float32)
            perm = np.random.default_rng(42).permutation(len(mu))
            shuffled = mu[perm]
            if not np.isclose(np.linalg.norm(mu), np.linalg.norm(shuffled), atol=1e-7):
                raise ValueError("The shuffled coordinate control changed the mean norm")
            val_unit = normalized_features(raw)
            calibration[name] = dict(mean_norm=float(np.linalg.norm(mu)),
                                     permuted_mean_norm=float(np.linalg.norm(shuffled)),
                                     mean_dot_permuted=float(mu @ shuffled))
            # rank_vectors applies the original final unit normalization to each supplied vector.
            inputs = dict(original=raw, subtract_train_mean=val_unit-mu, subtract_permuted_mean=val_unit-shuffled)
            absolute[name], all_hits[name] = {}, {}
            for arm in tqdm(ARMS, desc=f"Full validation gallery ({ds}/{name})"):
                result_path = out / f"{name}_{arm}.json"
                if not result_path.is_file():
                    records = rank_vectors(val, inputs[arm], gallery)
                    stats = summarize(ds, records)
                    parity = None
                    if arm == "original":
                        dest = (root / PLANE / "eval/math_head/val/all") if name == "plain28" else None
                        if name == "base" and (root / "main/eval/base/val/all/metrics.json").is_file():
                            dest = root / "main/eval/base/val/all"
                        parity = check_original(records, stats, dest, val, meta, name == "base")
                    hits = [[int(r[field] <= k) for _,field,k in fields] for r in records]
                    write_json(result_path, dict(result=stats, parity=parity, hits=hits))
                saved = read_json(result_path)
                absolute[name][arm] = dict(result=saved["result"], parity=saved["parity"])
                all_hits[name][arm] = np.asarray(saved["hits"], dtype=np.int8)
                if all_hits[name][arm].shape != (len(val.queries), len(fields)):
                    raise ValueError(f"Incomplete saved validation outcome in {result_path}")
        contrasts = []
        for name in original:
            contrasts.extend([((name, "subtract_train_mean"), (name, "original")),
                              ((name, "subtract_permuted_mean"), (name, "original")),
                              ((name, "subtract_train_mean"), (name, "subtract_permuted_mean"))])
        contrasts.extend([(("plain28", arm), ("base", arm)) for arm in ARMS])
        for (a, x), (b, y) in contrasts:
            diff = paired_effect(val.queries, all_hits[a][x]-all_hits[b][y], args.draws, names)
            for key in names:
                gain = absolute[a][x]["result"]["metrics"][key] - absolute[b][y]["result"]["metrics"][key]
                if not np.isclose(diff[key]["delta_pp"], gain, atol=1e-8):
                    raise ValueError("Paired interval point estimate disagrees with original aggregation")
            effects[f"{a}.{x}_minus_{b}.{y}"] = diff
        write_json(out / "summary.json", dict(**schema, queries=len(val.queries),
                   reference_count=len({q.reference for q in val.queries}), calibration=calibration,
                   absolute=absolute, comparisons=effects, description="Full-gallery layer-28 cosine ranking. "
                   "Subtract the encoder-specific training-query mean before final FP32 unit normalization. "
                   "Validation labels enter scoring only. Reference-cluster confidence intervals condition on the fixed bank."))
        for name in original:
            change = effects[f"{name}.subtract_train_mean_minus_{name}.original"][names[-1]]
            print(f"{ds} {name}: {names[-1]} change {change['delta_pp']:+.3f} pp, CI {change['ci95_pp']}", flush=True)
        print(f"Wrote {out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["fashioniq", "cirr", "both"], default="both")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--clean", action="store_true")
    options = parser.parse_args()
    if options.draws < 2 or options.threads < 1:
        parser.error("Expected at least two bootstrap draws and a positive CPU thread count")
    torch.set_num_threads(options.threads)
    for dataset in (("fashioniq", "cirr") if options.dataset == "both" else (options.dataset,)):
        evaluate(options, dataset)
