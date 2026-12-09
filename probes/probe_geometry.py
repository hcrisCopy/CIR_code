"""Probe 1: zero-training geometry diagnosis for Innovation 2 (phi & P_perp).

Fixes the 768-dim truncation bug (always passes the full 1024-d whitened inner product to
OrthogonalComplement.masked_cosine) and tests BOTH complementary hard-negative pools:

  1. near      Top-20 frozen-CLIP neighbours of the reference (near-duplicate trap).
               Tests whether phi(dq, delta_j) crushes near-duplicates and whether P_perp
               avoids hurting compared to raw DINO cosine.
  2. semantic  Top-20 frozen-CLIP neighbours of the target (excluding target & reference):
               candidates that satisfy target semantics but have the wrong fine-grained
               visual identity. This is the true battlefield for visual preservation P_perp:
               does `semantic + P_perp` beat both `semantic` and `semantic + raw_dino`?
  3. group     (CIRR only) The 5 official visually-similar subset distractors per query.

Runs on CPU/GPU in under 1 minute using existing offline caches. Outputs JSON + PNG to
../CIR_data/analysis/probe_geometry/<dataset>/<split>/.

Example (run from CIR_code/):
  python probes/probe_geometry.py --dataset fashioniq --split val --pool all
  python probes/probe_geometry.py --dataset cirr --split val --pool all
"""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import assets
from data import load_split
from derive import coords_path, hub_path
from spec import CLIP_DIM


def phi_displacement(delta_q, delta_j, eps=1e-4):
    """Step- and direction-aware alignment in [-1, 1]; equals 0 when delta_j = 0."""
    num = 2.0 * (delta_q * delta_j).sum(dim=-1)
    den = delta_q.square().sum(dim=-1) + delta_j.square().sum(dim=-1) + eps
    return num / den


class OrthogonalComplement(nn.Module):
    """Query-adaptive soft orthogonal complement P_perp = I - U_D diag(w) U_D^T."""

    def __init__(self, basis_h, sigma, tau0):
        super().__init__()
        if basis_h.ndim != 2 or basis_h.shape[0] != CLIP_DIM:
            raise ValueError(f"U_H must be ({CLIP_DIM}, K), got {tuple(basis_h.shape)}")
        rank = int(basis_h.shape[1])
        sigma = sigma.float().reshape(-1)
        self.register_buffer("basis_h", basis_h.float())
        self.register_buffer("sigma", sigma)
        tau0 = max(float(tau0), 1e-6)
        raw = math.log(math.expm1(tau0)) if tau0 < 20.0 else tau0
        self.raw_tau = nn.Parameter(torch.tensor(raw, dtype=torch.float32))

    @property
    def tau(self):
        return F.softplus(self.raw_tau).clamp_min(1e-6)

    def weights(self, delta_white):
        proj = delta_white.float() @ self.basis_h
        act = self.sigma.square().unsqueeze(0) * proj.square()
        return act / (act + self.tau)

    @staticmethod
    def mask_strength(w):
        return 2.0 * w - w.square()

    @staticmethod
    def masked_cosine(raw_inner, z_gal, norm_sq_gal, z_ref, norm_sq_ref, omega, eps=1e-6):
        raw_inner = raw_inner.float()
        z_gal, z_ref = z_gal.float(), z_ref.float()
        norm_sq_gal, norm_sq_ref = norm_sq_gal.float(), norm_sq_ref.float()
        omega = omega.float()
        masked_inner = (omega * z_ref) @ z_gal.t()
        kept_ref = (norm_sq_ref - (omega * z_ref.square()).sum(dim=-1)).clamp_min(eps).sqrt()
        kept_gal = (norm_sq_gal.unsqueeze(0) - omega @ z_gal.square().t()).clamp_min(eps).sqrt()
        return (raw_inner - masked_inner) / (kept_ref.unsqueeze(1) * kept_gal)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--split", default="val", choices=["val"])
    parser.add_argument("--pool", choices=["all", "near", "semantic", "group"], default="all")
    parser.add_argument("--queries", type=int, default=1000, help="Max queries to probe (0 = all).")
    parser.add_argument("--neighbors", type=int, default=20, help="Negatives per query.")
    parser.add_argument("--tau-scale", type=float, default=1.0, help="Multiplier on fitted tau_0.")
    parser.add_argument("--keep-weight", type=float, default=0.3,
                        help="Weight on keep term in combined semantic + keep scores.")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def rank_auc(scores, labels):
    pos, neg = scores[labels], scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    merged = np.concatenate([pos, neg])
    ranks = np.argsort(np.argsort(merged)) + 1.0
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def eval_pool(pool_name, probes, bench, row_of, h, d, white_h, white_d, payload, args):
    gallery_map = bench.index_galleries if bench.dataset == "fashioniq" else bench.galleries
    score_names = (
        "semantic",
        "phi_oracle",
        "pact_cosine",
        "keep_raw_dino",
        "keep_white_dino",
        "keep_p_perp_disp",
        "keep_p_perp_static",
        "sem_plus_raw_dino",
        "sem_plus_white_dino",
        "sem_plus_p_perp_disp",
        "sem_plus_p_perp_static",
    )
    acc = {k: {"pos": [], "neg": [], "auc": [], "top1": []} for k in score_names}

    # Precompute full DINO coordinates and norms for both bases (displacement and static).
    coords_by_basis = {}
    for bname in ("displacement", "static"):
        spec = payload[bname]
        z_b = white_d @ spec["U_D"]
        coords_by_basis[bname] = (z_b, white_d.square().sum(dim=-1), spec)

    # Precompute category gallery tensors once on device so 1000 queries finish in ~2 seconds.
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h_dev = h.to(dev)
    cat_cache = {}
    for cat, names in gallery_map.items():
        g_rows = torch.tensor([row_of[n] for n in names], dtype=torch.long)
        cat_cache[cat] = (g_rows, h_dev[g_rows.to(dev)])

    w_h = payload["W_H"]
    kw = args.keep_weight

    for q in probes:
        ref_r = row_of[q.reference]
        tgt_r = row_of[q.target]
        if pool_name == "group":
            neg_names = [n for n in q.group if n not in (q.reference, q.target)]
            if not neg_names:
                continue
            neg_rows = torch.tensor([row_of[n] for n in neg_names], dtype=torch.long)
        else:
            g_rows, g_h = cat_cache[q.category]
            anchor = h_dev[ref_r] if pool_name == "near" else h_dev[tgt_r]
            sim = g_h @ anchor
            exclude = (g_rows == ref_r) | (g_rows == tgt_r)
            sim = sim.masked_fill(exclude.to(dev), -1e9)
            chosen = torch.topk(sim, min(args.neighbors, len(g_rows) - 2)).indices.cpu()
            neg_rows = g_rows[chosen]

        cand_rows = torch.cat([torch.tensor([tgt_r], dtype=torch.long), neg_rows])
        labels = np.zeros(len(cand_rows), dtype=bool)
        labels[0] = True

        ref_h = h[ref_r]
        true_delta = h[tgt_r] - ref_h
        cand_h = h[cand_rows]
        cand_delta = cand_h - ref_h

        # Semantic query: unit(ref + true_delta) = target; for realistic semantic ranking add
        # small isotropic noise only in combined tests? No: measure raw scores cleanly and
        # also evaluate `ref_h + 0.5*true_delta` as an imperfect query to expose keep-term gains!
        imp_query = F.normalize(ref_h + 0.5 * true_delta, dim=-1)
        sem_score = (cand_h @ imp_query).numpy()

        phi_score = phi_displacement(true_delta.unsqueeze(0), cand_delta).numpy()
        pact_score = F.cosine_similarity(true_delta.unsqueeze(0), cand_delta, dim=-1).numpy()
        raw_dino = (d[cand_rows] @ d[ref_r]).numpy()

        # Full 1024-d whitened inner product <d_r, d_j> (fixes the 768-dim bug!).
        ref_wd = white_d[ref_r]
        cand_wd = white_d[cand_rows]
        raw_white_inner = (ref_wd.unsqueeze(0) @ cand_wd.t())          # [1, C]
        white_dino = F.cosine_similarity(ref_wd.unsqueeze(0), cand_wd, dim=-1).numpy()

        keep_scores = {}
        delta_white = F.normalize((true_delta @ w_h).unsqueeze(0), dim=-1)  # [1, 1024]
        for bname in ("displacement", "static"):
            z_b, norm_b, spec = coords_by_basis[bname]
            proj = delta_white @ spec["U_H"]                                 # [1, K]
            act = spec["sigma"].square().unsqueeze(0) * proj.square()
            tau = args.tau_scale * float(spec["tau0"])
            w = act / (act + tau)
            omega = OrthogonalComplement.mask_strength(w)
            keep = OrthogonalComplement.masked_cosine(
                raw_white_inner,
                z_b[cand_rows], norm_b[cand_rows],
                z_b[ref_r:ref_r + 1], norm_b[ref_r:ref_r + 1],
                omega,
            )[0].numpy()
            keep_scores[bname] = keep

        record = {
            "semantic": sem_score,
            "phi_oracle": phi_score,
            "pact_cosine": pact_score,
            "keep_raw_dino": raw_dino,
            "keep_white_dino": white_dino,
            "keep_p_perp_disp": keep_scores["displacement"],
            "keep_p_perp_static": keep_scores["static"],
            "sem_plus_raw_dino": sem_score + kw * raw_dino,
            "sem_plus_white_dino": sem_score + kw * white_dino,
            "sem_plus_p_perp_disp": sem_score + kw * keep_scores["displacement"],
            "sem_plus_p_perp_static": sem_score + kw * keep_scores["static"],
        }
        for name, vals in record.items():
            vals = np.asarray(vals, dtype=np.float64)
            acc[name]["pos"].append(vals[0])
            acc[name]["neg"].append(vals[1:])
            acc[name]["auc"].append(rank_auc(vals, labels))
            acc[name]["top1"].append(float(np.argmax(vals) == 0))

    summary = {}
    for name, b in acc.items():
        pos = np.asarray(b["pos"], dtype=np.float64)
        neg = np.concatenate(b["neg"])
        summary[name] = {
            "auc_mean": round(float(np.nanmean(b["auc"])), 4),
            "top1_acc": round(100.0 * float(np.mean(b["top1"])), 2),
            "pos_minus_neg": round(float(pos.mean() - neg.mean()), 4),
        }
    return summary


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    bench = load_split(args.data_root, args.dataset, args.split, 0, True)
    global_dir = assets.split_dir(args.assets_root, args.dataset, "global", args.split)
    ids = assets.read_index(global_dir)
    row_of = assets.row_of(ids)

    h = F.normalize(torch.from_numpy(
        np.array(assets.open_rows(global_dir, "global", len(ids)), dtype=np.float32)), dim=-1)
    d = F.normalize(torch.from_numpy(
        np.array(assets.open_rows(global_dir, "cls", len(ids)), dtype=np.float32)), dim=-1)

    h_path = hub_path(args.assets_root, args.dataset)
    if not h_path.is_file():
        raise FileNotFoundError(f"Missing {h_path}. Run `python derive.py --dataset {args.dataset} --what hub`.")
    payload = torch.load(h_path, map_location="cpu", weights_only=False)
    white_h = (h - payload["mu_H"]) @ payload["W_H"]
    white_d = (d - payload["mu_D"]) @ payload["W_D"]

    probes = [q for q in bench.queries if q.target is not None]
    if args.queries and len(probes) > args.queries:
        idx = sorted(rng.choice(len(probes), args.queries, replace=False))
        probes = [probes[i] for i in idx]

    if args.pool == "all":
        pools = ["near", "semantic"] + (["group"] if args.dataset == "cirr" else [])
    else:
        pools = [args.pool]

    out_dir = args.output_root / "probe_geometry" / args.dataset / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    full_report = {"dataset": args.dataset, "split": args.split, "queries": len(probes),
                   "neighbors": args.neighbors, "tau_scale": args.tau_scale, "pools": {}}

    for pool_name in pools:
        print(f"\n=== Probe 1 | {args.dataset}/{args.split} | pool={pool_name} ({len(probes)} queries) ===",
              flush=True)
        res = eval_pool(pool_name, probes, bench, row_of, h, d, white_h, white_d, payload, args)
        full_report["pools"][pool_name] = res
        print(f"{'score':<26} {'AUC':>8} {'Top1%':>8} {'Pos-Neg':>10}", flush=True)
        for k, v in res.items():
            print(f"{k:<26} {v['auc_mean']:>8.4f} {v['top1_acc']:>7.2f}% {v['pos_minus_neg']:>+10.4f}",
                  flush=True)

    report_path = out_dir / "report_fixed.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(full_report, handle, ensure_ascii=False, indent=2)
    print(f"\nSaved: {report_path}", flush=True)


if __name__ == "__main__":
    main()
