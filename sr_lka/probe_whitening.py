"""Evaluate train-fitted query-side whitening with a fixed, normalized validation gallery.

The centered score (q-muq)' W (g-mug) has the ranking of [W(q-muq)]' g:
the omitted term is constant across candidates. No candidate quadratic bias
or Gaussian class-conditional likelihood is used here. Discriminative whitening
in image retrieval motivates the difference scatter (Radenovic et al., arXiv:1711.02512).
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data import load_split
from gallery_cache import shards
from metrics import PROTOCOL, scope_signature, summarize
from runtime import digest_file, read_json, stage_directory, write_json
from sr_lka.math_val_cache import load_val_features, rank_vectors
from sr_lka.probe_geometry import SEED, candidate_panels
from sr_lka.probe_readout import reference_split
from sr_lka.provenance import package_sources
from sr_lka.summarize_experiments import ENDPOINTS, paired_effect
from sr_lka.train_math_head import RetrievalHead, pooled_training


def scatter_spectra(train, names, images, rows, neighbors):
    lookup = {name: i for i, name in enumerate(names)}
    panels = candidate_panels(train, names, images, rows, lookup, neighbors)["reference_nearest"]
    centered = images.double()
    centered -= centered.mean(0)
    gallery_cov = centered.T @ centered / (len(images) - 1)
    del centered
    moment = torch.zeros_like(gallery_cov)
    comparisons = 0
    for a, b in shards(len(rows), 128):
        selected = [train.queries[i] for i in rows[a:b]]
        t = images[[lookup[q.target] for q in selected]][:, None]
        n = images[panels[a:b].to(images.device)]
        # Known answers have already been excluded. Remove near-identical target images.
        keep = (t * n).sum(-1) < .95
        delta = (t - n)[keep].double()
        moment += delta.T @ delta
        comparisons += len(delta)
    if not comparisons:
        raise ValueError("No eligible target-to-competitor differences in the training subset")
    return {"gallery": gallery_cov, "competition": moment / comparisons}, comparisons


def transformations(scatter, shrinkage):
    eig, basis = torch.linalg.eigh((scatter + scatter.T) * .5)
    mean = eig.mean()
    if not mean.isfinite() or mean <= 0:
        raise ValueError("Whitening requires a finite positive spectral trace")
    scale = ((1 - shrinkage) * eig.clamp_min(0) + shrinkage * mean).rsqrt()
    # One randomized cycle permutes eigenvalue assignments with no fixed index.
    cycle = torch.randperm(len(scale), generator=torch.Generator().manual_seed(SEED)).to(scale.device)
    permuted = torch.empty_like(scale)
    permuted[cycle] = scale[cycle.roll(-1)]
    matrices = {label: ((basis * weights) @ basis.T).float() for label, weights in
                [("aligned", scale), ("shuffled", permuted)]}
    stats = dict(trace=float(eig.sum()), min_eigenvalue=float(eig[0]), max_eigenvalue=float(eig[-1]),
                 min_gain=float(scale.min()), max_gain=float(scale.max()), shrinkage=shrinkage)
    return matrices, stats


def official_head_vectors(directory, bench):
    files = sorted((directory / "queries").glob("*.pt"))
    parts = []
    seen = 0
    for file in files:
        a, b = map(int, file.stem.split("-"))
        part = torch.load(file, map_location="cpu", weights_only=True)
        if (a != seen or b <= a or part["ids"] != [q.key for q in bench.queries[a:b]]
                or len(part["vectors"]) != b-a):
            raise ValueError(f"Unexpected saved head query shard {file}")
        parts.append(part["vectors"])
        seen = b
    if seen != len(bench.queries):
        raise ValueError("Incomplete trained-head validation vectors")
    return torch.cat(parts)


def score(bench, vectors, images, dest):
    path = dest / "rankings.json"
    if not path.is_file():
        write_json(path, rank_vectors(bench, vectors, images))
    rows = read_json(path)
    if [(r["key"], r["category"]) for r in rows] != [(q.key, q.category) for q in bench.queries]:
        raise ValueError(f"Cached ranking order differs in {path}")
    hits = np.array([[r[field] <= k for _, field, k in ENDPOINTS[bench.dataset]] for r in rows], dtype=np.int8)
    return summarize(bench.dataset, rows), hits


@torch.inference_mode()
def run(args):
    root = args.output_root / args.dataset
    base = root / "main"
    cache = base / "cache/sr_lka/layer-28/all"
    head_dir = root / "math_plane_gallery"
    checkpoint = head_dir / "train/math_head/adapter.pt"
    official = head_dir / "eval/math_head/val/all"
    source = read_json(cache / "config.json")
    train = load_split(args.data_root, args.dataset, "train")
    val = load_split(args.data_root, args.dataset, "val")
    if args.fit:
        selected, nfit, _ = reference_split(train.queries, args.fit, 1)
        rows = selected[:nfit]
    else:
        rows = list(range(len(train.queries)))
    audit = read_json(official / "config.json")
    fit = torch.load(checkpoint, weights_only=True, map_location="cpu")
    ckpt_sha = digest_file(checkpoint)
    if (source["layer"] != 28 or source["kind"] != "sr_lka_raw" or fit["base_model"] != source["base_model"]
            or fit["dataset"] != args.dataset or fit["structure"] != "plane" or audit["adapter_sha256"] != ckpt_sha
            or audit["objective"] != "gallery" or audit["protocol"] != PROTOCOL or audit["scope_sha256"] != scope_signature(val)):
        raise ValueError("Trained head, native train cache or validation protocol mismatch")
    dest = base / "analysis/sr_lka/whitening" / f"val-fit{args.fit or 'all'}-k{args.neighbors}"
    config = dict(dataset=args.dataset, seed=SEED, fit_queries=[train.queries[i].key for i in rows],
                  gallery_source=digest_file(cache / "config.json"), train_scope=scope_signature(train),
                  head_sha256=ckpt_sha, protocol=PROTOCOL, val_scope=scope_signature(val), device=args.device,
                  val_cache=digest_file(base / "analysis/sr_lka/math-val-features/config.json"),
                  neighbors=args.neighbors, duplicate_cos=.95, shrinkage=.1,
                  source=package_sources("probe_whitening.py", "train_math_head.py", "math_val_cache.py",
                                         "probe_geometry.py", "probe_readout.py", "summarize_experiments.py"))
    with stage_directory(dest, config, args.clean, 0):
        if (dest / "summary.json").is_file():
            print(f"Completed {dest}", flush=True)
            return
        names, data = pooled_training(args, train, cache, source, 0)
        images = F.normalize(data["images"].to(args.device), dim=1)
        scatter, ncomparisons = scatter_spectra(train, names, images, rows, args.neighbors)
        maps, spectral_stats = {}, {}
        for key, matrix in scatter.items():
            maps[key], spectral_stats[key] = transformations(matrix, .1)
        lookup = {name: i for i, name in enumerate(names)}
        head = RetrievalHead(fit["hidden"], fit["width"], fit["structure"]).to(args.device).eval()
        head.load_state_dict(fit["head"])
        head_sum = torch.zeros(fit["hidden"], dtype=torch.float64, device=args.device)
        for a, b in shards(len(train.queries), 256):
            refs = images[[lookup[row.reference] for row in train.queries[a:b]]]
            queries = head(data["q"][a:b].to(args.device), refs, data["text"][a:b].to(args.device))
            head_sum += F.normalize(queries, dim=1).sum(0, dtype=torch.float64)
        means = dict(base=F.normalize(data["q"].to(args.device), dim=1).mean(0, dtype=torch.float64).float(),
                     plane=(head_sum / len(train.queries)).float())
        raw, _, val_images, replay = load_val_features(args.output_root, args.dataset, val)
        sources = dict(base=raw, plane=official_head_vectors(official, val))
        metrics, effects = {}, {}
        labels = [k for k, _, _ in ENDPOINTS[args.dataset]]
        labels.append(f"mean({','.join(labels)})")
        for kind, original in sources.items():
            centered = F.normalize(original.to(args.device), dim=1) - means[kind]
            arms = {"native": original, "center": centered}
            for geometry, operators in maps.items():
                for label, operator in operators.items():
                    arms[f"{geometry}_{label}"] = centered @ operator
            metrics[kind], effects[kind], hits = {}, {}, {}
            for name, vectors in tqdm(arms.items(), desc=f"Rank val {kind}"):
                metrics[kind][name], hits[name] = score(val, vectors, val_images, dest / kind / name)
            baseline = replay["result"] if kind == "base" else read_json(official / "metrics.json")
            if any(baseline[k] != v for k, v in metrics[kind]["native"].items()):
                raise ValueError(f"Native validation parity mismatch for {kind}")
            pairs = [(name, "native") for name in arms if name != "native"]
            pairs += [(f"{g}_aligned", ref) for g in maps for ref in ("center", f"{g}_shuffled")]
            pairs.append(("competition_aligned", "gallery_aligned"))
            for a, b in pairs:
                result = paired_effect(val.queries, hits[a] - hits[b], 2000, labels)
                for label in labels:
                    expected = metrics[kind][a]["metrics"][label] - metrics[kind][b]["metrics"][label]
                    if not np.isclose(result[label]["delta_pp"], expected, atol=1e-8):
                        raise ValueError("Paired bootstrap and official point estimate disagree")
                effects[kind][f"{a}_minus_{b}"] = result
        write_json(dest / "summary.json", dict(dataset=args.dataset, scope="val", queries=len(val.queries),
                   mean_fit_queries=len(train.queries), gallery_fit_images=len(names), competition_fit_queries=len(rows),
                   competitor_differences=ncomparisons, shrinkage=.1, spectra=spectral_stats, metrics=metrics,
                   comparisons=effects, val_native_parity=replay["parity"],
                   score="Query-side symmetric inverse square root. Gallery centering adds a query-specific constant; no candidate quadratic bias."))
        print(f"Wrote {dest / 'summary.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/runs"))
    parser.add_argument("--fit", type=int, default=4096, help="Distinct references for the difference moment; 0 uses all training queries.")
    parser.add_argument("--neighbors", type=int, default=8)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if (args.fit != 0 and args.fit < 2) or args.neighbors < 1:
        parser.error("Require --fit 0 or at least two, and positive --neighbors.")
    run(args)
