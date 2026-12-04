"""Evaluate train-query inverted softmax on the verified raw Qwen+DINO score."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from tqdm import tqdm

from data import load_split
from gallery_cache import shard_file, shards
from metrics import PROTOCOL, normalized_features, rank_query, scope_signature, summarize
from runtime import digest_file, read_json, save_tensor, stage_directory, write_json
from sr_lka.experiments.gallery_metric import paired_cutoffs
from sr_lka.experiments.plot_location_evidence import effects
from sr_lka.features import load_tensor
from sr_lka.platonic.full_gallery import complete_query
from sr_lka.platonic.raw_verify import official_gallery
from sr_lka.platonic.transfer import dino_cache, load_dino, load_native, native_stage


# Static inverted softmax in Bogolin et al., CVPR 2022, Sec. 3.2.
# The authors' implementation uses beta=20: github.com/ioanacroi/qb-norm.
BETA, BANK_SIZE = 20., 5000


def ordered_digest(items):
    return hashlib.sha256(json.dumps(items, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def estimate_bias(args, names, gallery, dino, weight, scale, adapter, out):
    path = out / "candidate_bias.pt"
    if not path.exists():
        train = load_native(args, "train")
        basis = {k: v.to(weight.device) for k, v in load_tensor(adapter)["weights"]["basis"].items()}
        vectors, _ = complete_query(train, basis)
        blocked = set(names)
        rows = train.replay.bench.queries
        eligible = [i for i, q in enumerate(rows) if q.reference not in blocked and q.target not in blocked]
        if not eligible:
            raise ValueError("No independent training queries remain for this gallery")
        perm = torch.randperm(len(eligible), generator=torch.Generator().manual_seed(42))[:BANK_SIZE]
        chosen = [eligible[i] for i in perm.tolist()]
        bank = torch.from_numpy(normalized_features(vectors[chosen])).to(weight.device)
        candidates = torch.from_numpy(gallery[:, :-1]).to(weight.device)
        visual = torch.from_numpy(dino).to(weight.device)
        # log(mean_i exp(beta*s_i(x)))/beta is the static candidate background term.
        logsum = torch.full((len(names),), -torch.inf, device=weight.device, dtype=torch.float64)
        for query in tqdm(bank.split(256), desc="Estimate candidate background from train queries"):
            scores = query @ candidates.T + scale * ((query @ weight.T) @ visual.T)
            logsum = torch.logaddexp(logsum, torch.logsumexp((BETA * scores).double(), dim=0))
        bias = ((logsum - math.log(len(bank))) / BETA).float().cpu()
        if not bias.isfinite().all():
            raise ValueError("Non-finite candidate background score")
        saved = dict(ids=names, bias=bias, beta=BETA, bank_keys=[rows[i].key for i in chosen],
                     blocked_train_queries=len(rows) - len(eligible), eligible_train_queries=len(eligible),
                     index_sha256=ordered_digest(names), train_scope=scope_signature(train.replay.bench))
        save_tensor(path, saved)
    saved = load_tensor(path)
    if (saved["ids"] != names or saved["index_sha256"] != ordered_digest(names) or saved["beta"] != BETA
            or saved["bias"].shape != (len(names),) or not saved["bias"].isfinite().all()):
        raise ValueError("Candidate background does not match the active index")
    return saved


@torch.inference_mode()
def run(args):
    ds = args.dataset
    device = torch.device("cuda", torch.cuda.current_device())
    stage = native_stage(args)
    adapter = stage / "adapter.pt"
    checks = args.runs / "_checks"
    raw = checks / "platonic_raw" / ds
    maps = checks / "platonic_full_gallery" / ds
    reference = raw / "fixed_ridge"
    metric_file = stage.parents[1] / "eval/sr_lka/val/all/metrics.json"
    bench = load_split(args.data_root, ds, "val")
    names = list(bench.image_paths)
    published, official = read_json(metric_file), read_json(metric_file.parent / "config.json")
    fixed = read_json(reference / "config.json")
    qconfig = read_json(raw / "queries/config.json")
    mconfig = read_json(maps / "config.json")
    if (published["partial"] or published["protocol"] != PROTOCOL or published["scope_sha256"] != scope_signature(bench)
            or published["queries"] != len(bench.queries) or official["split"] != "val" or official["mode"] != "sr_lka"
            or fixed["official"] != digest_file(metric_file) or fixed["query_cache"] != digest_file(raw / "queries/config.json")
            or fixed["maps"] != digest_file(maps / "maps.pt") or fixed["dino_weight"] != .25
            or fixed["dino"]["val"] != digest_file(dino_cache(args, "val")) or mconfig["ridge_penalty"] != .1
            or not (mconfig["adapter"] == qconfig["adapter"] == official["adapter_sha256"] == digest_file(adapter))
            or qconfig["inputs"] != official["inputs"] or qconfig["base_model"] != official["base_model"]):
        raise ValueError("Raw validation scope, query encoder or fixed ridge index identity changed")
    batch = official["batch_size"]
    ranges = list(shards(len(bench.queries), batch))
    config = dict(dataset=ds, protocol=PROTOCOL, seed=42, beta=BETA, bank_size=BANK_SIZE,
                  train_config=digest_file(stage / "config.json"), fixed=fixed, scope=scope_signature(bench),
                  query_shards=ordered_digest([digest_file(shard_file(raw / "queries", a, b, "pt")) for a, b in ranges]),
                  index_sha256=ordered_digest(names), fixed_rank_sha256=digest_file(reference / "ranks_ridge.json"),
                  source=digest_file(Path(__file__)))
    out = checks / "platonic_query_bank" / ds
    with stage_directory(out, config, args.clean, 0):
        if (out / "summary.json").exists():
            print(read_json(out / "summary.json"), flush=True)
            return
        weights = load_tensor(maps / "maps.pt")
        weight = weights["ridge"].to(device)
        scale = .25 * float(weights["ridge_gain"]) / math.sqrt(2)
        native = official_gallery(bench, metric_file.parents[1] / "gallery_cache", official, weight.size(1) + 1)
        if not (native.norm(dim=1) - math.sqrt(2)).abs().lt(2e-5).all():
            raise ValueError("Expected constant-norm official gallery vectors")
        dino = load_dino(args, "val", SimpleNamespace(bench=bench, names=names, images=native))
        dino = (dino - weights["dcenter"]).numpy()
        gallery = normalized_features(native)
        prior = estimate_bias(args, names, gallery, dino, weight, scale, adapter, out)
        position = {key: i for i, key in enumerate(names)}
        indices = {cat: {key: i for i, key in enumerate(keys)} for cat, keys in bench.galleries.items()}
        tables = {}
        for cat, keys in bench.galleries.items():
            ix = [position[name] for name in keys]
            tables[cat] = (gallery[ix], dino[ix], prior["bias"][ix].numpy())
        raw_ranks, corrected = [], []
        for a, b in tqdm(ranges, desc="Rank raw validation queries with the frozen candidate bias"):
            path = shard_file(out / "ranks", a, b, "json")
            rows = bench.queries[a:b]
            if not path.exists():
                part = load_tensor(shard_file(raw / "queries", a, b, "pt"))
                vec = part["features"]
                if (part["ids"] != [q.key for q in rows] or vec.shape != (b-a, native.size(1))
                        or vec.dtype != torch.float32 or vec[:, -1].ne(0).any()):
                    raise ValueError(f"Raw-image query shard disagrees with validation at row {a}")
                # Match raw_verify's precision, batch grouping and dot-product order for the control.
                q = normalized_features(vec)
                dq = (torch.from_numpy(q[:, :-1]).to(device) @ weight.T).cpu().numpy()
                ordinary, balanced = [None] * len(rows), [None] * len(rows)
                for cat in dict.fromkeys(r.category for r in rows):
                    native_g, visual_g, bias = tables[cat]
                    which = [i for i, r in enumerate(rows) if r.category == cat]
                    fused = q[which] @ native_g.T + scale * (dq[which] @ visual_g.T)
                    for i, scores in zip(which, fused, strict=True):
                        ordinary[i] = rank_query(rows[i], bench.galleries[cat], scores, indices[cat])
                        balanced[i] = rank_query(rows[i], bench.galleries[cat], scores - bias, indices[cat])
                write_json(path, dict(ridge=ordinary, query_bank=balanced))
            records = read_json(path)
            for key in ("ridge", "query_bank"):
                if [r["key"] for r in records[key]] != [r.key for r in rows]:
                    raise ValueError(f"Wrong query order in {path}")
            raw_ranks.extend(records["ridge"])
            corrected.extend(records["query_bank"])
        fixed_ranks = read_json(reference / "ranks_ridge.json")
        archived = read_json(reference / "summary.json")
        differences = [dict(key=r["key"], archived=x, recomputed=r)
                       for r, x in zip(raw_ranks, fixed_ranks, strict=True) if r != x]
        write_json(out / "parity_differences.json", differences)
        result = dict(dataset=ds, protocol=PROTOCOL, official_native=published["metrics"], ridge=summarize(ds, raw_ranks),
                      archived_ridge=archived["fixed_ridge"]["metrics"], query_bank=summarize(ds, corrected),
                      fixed_ridge_mismatch=len(differences), bank_queries=len(prior["bank_keys"]),
                      excluded_train_queries=prior["blocked_train_queries"], eligible_train_queries=prior["eligible_train_queries"],
                      bias_range=[float(prior["bias"].min()), float(prior["bias"].max())],
                      paired=effects(bench, corrected, raw_ranks), cutoffs=paired_cutoffs(ds, raw_ranks, corrected))
        write_json(out / "summary.json", result)
        print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("cirr", "fashioniq"))
    parser.add_argument("--runs", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--model-path", type=Path, default=Path("../Qwen/Qwen3-VL-Embedding-2B"))
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--dino-root", type=Path)
    parser.add_argument("--clean", action="store_true")
    run(parser.parse_args())
