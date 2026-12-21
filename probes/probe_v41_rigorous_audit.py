"""Rigorous Official-Metric Pre-Submission Audit for V4.1 (PPDS-CIR).

Addresses every methodological verification item using a single canonical scoring and
ranking path (bit-exact parity with `eval_v2.py` + `metrics.py` `rank_query` / `summarize`)
across all trained seeds with zero retraining and zero validation leakage:

  1. Exact Official Parity & Tie Diagnostics:
     - Verifies 0.0000 difference vs saved `eval_v2.py` metrics (`ab_clip`, `ab_zca`,
       `ab_edit`, `best_qb`), including exact tie-breaking on Shoes duplicate images.
     - Additionally logs exact tie counts and tie-invariant expected R@1 on Shoes.
  2. True Single-Factor & Two-Sided Counterfactuals (Raw + Train-Matched Incremental RMS):
     - `TRUE_INVERT_BOTH`:  gamma * p * P + alpha * (1 - p) * E
     - `INVERT_P_ONLY`:     gamma * p * P + alpha * p * E
     - `INVERT_E_ONLY`:     gamma * (1 - p) * P + alpha * (1 - p) * E
     - `BOTH_CONST_MEAN`:   gamma * (1 - p_bar) * P + alpha * p_bar * E
     - `BOTH_CONST_UNIT`:   gamma * P + alpha * E
     - `CONST_P_ONLY` / `CONST_E_ONLY` / `OLD_1m_p4`
     - `PERM_p_IN_QUERY` (5 random permutations, mean +- std)
     - `DINO_SHUF` / `DINO_CONST1`
  3. Strong Query-Shared Constant Fusion (Zero-Leakage Train-Selected + Post-Hoc Val Upper Bound):
     - `C + a * P + b * E` and `C + a * gamma(T) * P + b * E` (grid-selected strictly on a
       held-out train calibration split, plus equal-RMS and post-hoc val-oracle upper bound).
  4. Exact Per-Query 1D Lambda-Oracle Conflict Analysis + Clustered Paired Bootstrap 95% CIs:
     - Exact piecewise-linear crossing scan over lambda in [0, 1] interpolating raw
       A = C + gamma * P and B = C + alpha * E (plus mean-scaled endpoints).
     - Counts `Full_only_wins` (decomposed into dominating single competitors vs multi-competitor
       conflict / CIRR joint R@5 & Rs@1 conflict) vs `Shared_oracle_only_wins`.
     - Exact per-metric hit counts (fixed / broken / net) and clustered bootstrap 95% CIs
       (clustered by CIRR image group, FIQ category+reference, Shoes reference).
  5. Visual Evidence Source Comparison ("Why ZCA-DINO?"):
     - Under fixed C, E, and (1 - p), compares Frozen CLIP [CLS] (Raw / Centered / ZCA),
       Fine-tuned CLIP prox, Raw DINOv3, Centered DINOv3, ZCA-DINOv3, and DINOv2 (if cached),
       under both fixed gate gamma(T) and fair train-RMS / train-grid scaling.
  6. Instruction-Subspace Ablations + PACT Chord (Eq. 12) + Delta(alpha * p * E) Decomposition:
     - Compares True B(T), No-proj (q - r), EOS-only, Shuffled B(T'), Same-Ref Diff-Caption B(T'),
       Random matched-rank B, Only ref bias, Only cand dot, Tangent-projected B(T), and
       PACT Chord cos(q - q_0, v_j - v_r) (real empty-text q_0) & adapted cos(q - v_r, v_j - v_r).
     - Full-dataset algebraic decomposition Delta(alpha * p * E) = alpha * p_bar * Delta E
       + alpha * E_bar * Delta p across all fixed and broken queries (and under B_SHUF).
     - Empirical |p * E| quantiles vs Cauchy-Schwarz upper bound p * sqrt(2 * (1 - p)),
       and target-p / competitor-p stratified gains (Far / Mid / Near) with exact counts & CIs.
  7. CIRCUS Human-Verified Subset, FIQ 2x2 Gallery x Mask Cross, and FIQ Unseen-Pair Subset.
  8. CUDA-Synchronized Wall-Clock Latency (Median / P95 ms/query, QPS) and Gallery Bytes/Image.

Examples (run from CIR_code/):
  python probes/probe_v41_rigorous_audit.py --dataset cirr --runs cirr-v41-ours cirr-v41-ours-s43 cirr-v41-ours-s44 --clean
  python probes/probe_v41_rigorous_audit.py --dataset fashioniq --runs fiq-v41-ours-nodict fiq-v41-ours-nodict-s43 fiq-v41-ours-nodict-s44 --clean
  python probes/probe_v41_rigorous_audit.py --dataset shoes --runs shoes-v41-ours shoes-v41-ours-s43 shoes-v41-ours-s44 --clean
"""

import argparse
import csv
import json
import math
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import assets
from data import FASHION_CATEGORIES, load_split
from data_v2 import OnlineImageRowDataset, V2SplitStore
from eval_v2 import active_protocols, encode_unique_gallery, load_v2_checkpoint
from metrics import rank_query, summarize
from probe_dual_regime_unified import build_random_matched_bases, build_token_subspace_batch
from runtime import write_json


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=["cirr", "fashioniq", "shoes"])
    p.add_argument("--runs", nargs="+", required=True, help="One or more run names (e.g. 3 seeds).")
    p.add_argument("--qb-beta", type=float, default=0.50)
    p.add_argument("--qb-tau", type=float, default=14.0)
    p.add_argument("--qb-size", type=int, default=4096)
    p.add_argument("--train-cal-n", type=int, default=2048,
                   help="Held-out train queries for zero-leakage (a, b) selection and RMS matching.")
    p.add_argument("--train-cal-gal", type=int, default=4096,
                   help="Train gallery pool size per category for held-out train calibration.")
    p.add_argument("--bootstrap-n", type=int, default=2000, help="Clustered paired bootstrap replicates.")
    p.add_argument("--perm-repeats", type=int, default=5, help="Repeats for within-query p permutation.")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    p.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    p.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis/v41_rigorous_audit"))
    p.add_argument("--circus-csv", type=Path,
                   default=Path("../CIR_data/analysis/circus_v31_20261218/validated_ranks.csv"))
    p.add_argument("--clip-path", type=Path,
                   default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    p.add_argument("--clean", action="store_true")
    return p.parse_args()


# --------------------------------------------------------------------------- Feature & Subspace Helpers
def fit_train_transform(assets_root, dataset, field, eps=0.05):
    """Fit train-only mean and ZCA whitening matrix strictly on global/train/<field>.f16."""
    tr_dir = assets.split_dir(assets_root, dataset, "global", "train")
    tr_ids = assets.read_index(tr_dir)
    raw = np.array(assets.open_rows(tr_dir, field, len(tr_ids)), dtype=np.float32)
    x = F.normalize(torch.from_numpy(raw), dim=-1)
    mu = x.mean(dim=0, keepdim=True)
    xc = x - mu
    cov = (xc.t() @ xc) / max(1, x.shape[0] - 1)
    evals, evecs = torch.linalg.eigh(cov.double())
    evals = evals.clamp_min(0.0)
    lam = float(eps) * float(evals.mean().item())
    w = ((evecs * (evals + lam).rsqrt().unsqueeze(0)) @ evecs.t()).float()
    return mu.squeeze(0).float(), w


def load_visual_field_variants(assets_root, dataset, split, field, eps=0.05):
    """Load raw, train-centered, and train-ZCA unit vectors for a cached global field."""
    tr_dir = assets.split_dir(assets_root, dataset, "global", "train")
    sp_dir = assets.split_dir(assets_root, dataset, "global", split)
    if not assets.flat_path(tr_dir, field).is_file() or not assets.flat_path(sp_dir, field).is_file():
        return None
    sp_ids = assets.read_index(sp_dir)
    mu, w = fit_train_transform(assets_root, dataset, field, eps=eps)
    x = F.normalize(torch.from_numpy(np.array(assets.open_rows(sp_dir, field, len(sp_ids)), dtype=np.float32)), dim=-1)
    return {
        "raw": x,
        "centered": F.normalize(x - mu, dim=-1),
        "zca": F.normalize((x - mu) @ w, dim=-1),
    }


@torch.inference_mode()
def encode_queries_full_pack(model, store, queries, device, batch_size, num_workers, image_paths,
                             max_rank, include_empty_q0=True):
    """Encode queries with exact eval_v2 numerics, returning q_c, v_ref, gamma, text_eos, B(T), and q_0."""
    ref_rows = [store.row_of[q.reference] for q in queries]
    ds = OnlineImageRowDataset(store, image_paths, ref_rows)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    # Precompute empty-text encoding once for faithful PACT Eq. (12) chord vector (q_c - q_0).
    tw0, tm0, teos0, f_mod0 = None, None, None, None
    if include_empty_q0:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tw0, tm0, teos0 = model.clip.encode_text([""], device)
            if not model.plain_composer:
                f_mod0 = model.text_enc(teos0, tw0, tm0)

    q_l, vr_l, gm_l, b_l, r_l, eos_l, q0_l = [], [], [], [], [], [], []
    off = 0
    for batch in tqdm(loader, desc="Encoding queries + B(T)", leave=False):
        px = batch["pixel"].to(device, dtype=torch.bfloat16, non_blocking=True)
        bs = px.shape[0]
        caps = [queries[off + i].caption for i in range(bs)]
        off += bs
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rg, rp, rv = model.clip.encode_images_online(px)
            tw, tm, teos = model.clip.encode_text(caps, device)
            f_ref, g, sp256, pmask = model.visual(rg, rp, rv, return_spatial=True)
            v_ref, _ = model.composer.encode_gallery(f_ref, g)
            f_mod = model.text_enc(teos, tw, tm)
            q_c, _, _ = model.composer.compose_query(f_ref, g, sp256, pmask, f_mod, tw, tm, teos)
            gam = model.hub_scorer.gamma(teos.detach())
            if include_empty_q0:
                q_0, _, _ = model.composer.compose_query(
                    f_ref, g, sp256, pmask,
                    f_mod0.expand(bs, -1, -1).contiguous(),
                    tw0.expand(bs, -1, -1).contiguous(),
                    tm0.expand(bs, -1).contiguous(),
                    teos0.expand(bs, -1).contiguous(),
                )
        b_ft, r_ft = build_token_subspace_batch(tw, tm, teos, max_rank=max_rank)
        q_l.append(F.normalize(q_c.float(), dim=-1).cpu())
        vr_l.append(F.normalize(v_ref.float(), dim=-1).cpu())
        gm_l.append(gam.float().cpu())
        eos_l.append(F.normalize(teos.float(), dim=-1).cpu())
        b_l.append(b_ft)
        r_l.append(r_ft)
        if include_empty_q0:
            q0_l.append(F.normalize(q_0.float(), dim=-1).cpu())

    out = {
        "q_c": torch.cat(q_l, dim=0),
        "v_ref": torch.cat(vr_l, dim=0),
        "gamma": torch.cat(gm_l, dim=0),
        "text_eos": torch.cat(eos_l, dim=0),
        "b_ft": torch.cat(b_l, dim=0),
        "r_ft": torch.cat(r_l, dim=0),
        "ref_rows": ref_rows,
    }
    if include_empty_q0:
        out["q_0"] = torch.cat(q0_l, dim=0)
    return out


def project_edit_dir(qv, vr, b_basis):
    """Project (qv - vr) onto orthonormal basis B [N, D, r] and L2-normalize -> d_T [N, D]."""
    dq = qv - vr
    coords = torch.einsum("nd,ndr->nr", dq, b_basis)
    proj = torch.einsum("nr,ndr->nd", coords, b_basis)
    return F.normalize(proj, dim=-1, eps=1e-6)


def compute_edit_matrix(d_unit, vr, gv, self_m):
    """Compute E_raw = <d_unit, v_g - v_r> = d_unit @ v_g^T - <d_unit, v_r> (zeroed on self)."""
    cdot = d_unit @ gv.t()
    rbias = -(d_unit * vr).sum(dim=-1, keepdim=True)
    return (cdot + rbias).masked_fill(self_m, 0.0), cdot.masked_fill(self_m, 0.0), rbias


def compute_tangent_edit_matrix(d_unit, vr, gv, self_m):
    """Explicit radial-removed tangent displacement: <P_perp_r(d_T), v_j - (v_r^T v_j) v_r>."""
    d_tan = d_unit - (d_unit * vr).sum(dim=-1, keepdim=True) * vr
    d_tan = F.normalize(d_tan, dim=-1, eps=1e-6)
    rg = vr @ gv.t()
    # <d_tan, v_j - rg * v_r> = <d_tan, v_j> since <d_tan, v_r> == 0.
    raw = (d_tan @ gv.t()) - rg * (d_tan * vr).sum(dim=-1, keepdim=True)
    return raw.masked_fill(self_m, 0.0)


def compute_pact_chord_matrix(dq_unit, vr, gv, self_m):
    """Exact cosine <dq_unit, (v_j - v_r) / ||v_j - v_r||> on GPU (handles duplicate v_j == v_r)."""
    dot = (dq_unit @ gv.t()) - (dq_unit * vr).sum(dim=-1, keepdim=True)
    # ||v_j - v_r||^2 = 2 - 2 * (v_r^T v_j) for unit vectors.
    dist = (2.0 - 2.0 * (vr @ gv.t()).clamp(-1.0, 1.0)).clamp_min(1e-8).sqrt()
    out = dot / dist
    # Where v_j == v_r (dist ~ 0), chord direction is undefined -> 0.
    zero_dist = (vr @ gv.t()) > (1.0 - 1e-6)
    return out.masked_fill(self_m | zero_dist, 0.0)


def compute_bt_cosine_matrix(qv, vr, gv, b_basis, self_m, chunk=256):
    """Direction-normalized cosine inside B(T): cos(P_B(q-r), P_B(v_j-r))."""
    n_q, n_g = qv.shape[0], gv.shape[0]
    device = qv.device
    out = torch.empty((n_q, n_g), device=device, dtype=torch.float32)
    eps = 1e-6
    for s in range(0, n_q, chunk):
        e = min(s + chunk, n_q)
        b = b_basis[s:e].to(device)
        q_p = torch.einsum("cd,cdr->cr", qv[s:e], b)
        r_p = torch.einsum("cd,cdr->cr", vr[s:e], b)
        g_p = torch.einsum("gd,cdr->cgr", gv, b)
        dq_n = F.normalize(q_p - r_p, dim=-1, eps=eps)
        dg = g_p - r_p.unsqueeze(1)
        dot = torch.einsum("cr,cgr->cg", dq_n, dg)
        denom = dg.square().sum(dim=-1).clamp_min(1e-8).sqrt()
        out[s:e] = dot / denom
    return out.masked_fill(self_m, 0.0)


# --------------------------------------------------------------------------- Bit-Exact Official Ranking
def rank_pack_exact(dataset, cat_packs, score_by_cat, mask_ref):
    """GPU-accelerated ranking that is BIT-FOR-BIT IDENTICAL to `metrics.rank_query` + `summarize`.

    For every query whose target score is strictly unique (no float32 tie in gallery), exact rank is
    1 + count(score > s_target). For any query with an exact float32 score tie (e.g. pixel-identical
    duplicates in Shoes), delegates that exact row to `metrics.rank_query` so introsort tie-breaking
    matches `eval_v2.py` with zero discrepancy. Also computes tie-invariant expected R@1.
    """
    records = []
    tie_count_total = 0
    tie_r1_exp_sum = 0.0
    n_total = 0
    ranks_by_key = {}

    for cat, pack in cat_packs.items():
        sc = score_by_cat[cat].detach().float()
        n_q, n_g = sc.shape
        if mask_ref:
            sc_eff = sc.clone()
            sc_eff[pack["row_ar"], pack["src_pos"]] = -10e10
        else:
            sc_eff = sc
        y_pos = pack["tgt_pos"]
        sy = sc_eff[pack["row_ar"], y_pos].unsqueeze(1)
        gt = sc_eff > sy
        eq = sc_eff == sy
        if mask_ref:
            gt[pack["row_ar"], pack["src_pos"]] = False
            eq[pack["row_ar"], pack["src_pos"]] = False
        gt_cnt = gt.sum(dim=1)
        eq_cnt = eq.sum(dim=1)
        same_rt = (pack["src_pos"] == y_pos) if mask_ref else torch.zeros(n_q, dtype=torch.bool, device=sc.device)

        # Tie-invariant expected R@1: if 0 strictly greater, P(rank=1) = 1 / eq_cnt (0 if masked self).
        r1_exp = torch.where(
            same_rt,
            torch.zeros(n_q, device=sc.device),
            torch.where(gt_cnt == 0, 1.0 / eq_cnt.clamp_min(1).float(), torch.zeros(n_q, device=sc.device)),
        )
        tie_r1_exp_sum += float(r1_exp.sum().item())
        n_total += n_q

        # Rows with exact target score tie (>1 equal entries) use official rank_query directly.
        tied_mask = (eq_cnt > 1) & (~same_rt)
        tied_idx = torch.nonzero(tied_mask, as_tuple=False).squeeze(-1).cpu().tolist()
        tie_count_total += len(tied_idx)

        gr = (1 + gt_cnt).cpu().numpy()
        if mask_ref and same_rt.any():
            gr[same_rt.cpu().numpy()] = n_g

        sr = None
        if dataset == "cirr":
            grp_gt = gt.gather(1, pack["grp_pos"])
            sr = (1 + grp_gt.sum(dim=1)).cpu().numpy()

        tied_records = {}
        if tied_idx:
            sc_cpu = sc.cpu().numpy()
            for loc_i in tied_idx:
                q_obj = pack["queries"][loc_i]
                tied_records[loc_i] = rank_query(q_obj, pack["names"], sc_cpu[loc_i], pack["pos"], mask_reference=mask_ref)

        for loc_i, q_obj in enumerate(pack["queries"]):
            if loc_i in tied_records:
                rec = tied_records[loc_i]
            else:
                rec = {"key": q_obj.key, "category": q_obj.category, "global_rank": int(gr[loc_i])}
                if dataset == "cirr":
                    rec["subset_rank"] = int(sr[loc_i])
            records.append(rec)
            ranks_by_key[q_obj.key] = (
                int(rec["global_rank"]),
                int(rec["subset_rank"]) if "subset_rank" in rec else None,
            )

    summary = summarize(dataset, records)
    metrics = dict(summary["metrics"])
    if dataset == "cirr":
        primary_key = "mean(R@5,Rs@1)"
    elif dataset == "shoes":
        primary_key = "mean(R@1,R@10,R@50)"
    else:
        primary_key = "mean(R@10,R@50)"
    metrics["Avg"] = metrics[primary_key]
    extra = {
        "n_tied_targets": tie_count_total,
        "tie_expected_R@1": 100.0 * tie_r1_exp_sum / max(1, n_total),
        "records": records,
        "ranks_by_key": ranks_by_key,
        "categories": summary.get("categories"),
    }
    return metrics, extra


def rank_pack_fast_avg(dataset, cat_packs, score_by_cat, mask_ref):
    """Fast GPU Avg evaluator strictly for inner grid search (ties broken conservatively; winner re-scored via exact)."""
    cat_avgs = []
    for cat, pack in cat_packs.items():
        sc = score_by_cat[cat].detach().float()
        n_q, n_g = sc.shape
        if mask_ref:
            sc_eff = sc.clone()
            sc_eff[pack["row_ar"], pack["src_pos"]] = -10e10
        else:
            sc_eff = sc
        y_pos = pack["tgt_pos"]
        sy = sc_eff[pack["row_ar"], y_pos].unsqueeze(1)
        gt = sc_eff > sy
        if mask_ref:
            gt[pack["row_ar"], pack["src_pos"]] = False
        gr = 1 + gt.sum(dim=1)
        if mask_ref:
            same_rt = (pack["src_pos"] == y_pos)
            if same_rt.any():
                gr = torch.where(same_rt, torch.full_like(gr, n_g), gr)
        if dataset == "cirr":
            r5 = 100.0 * float((gr <= 5).float().mean().item())
            sr = 1 + gt.gather(1, pack["grp_pos"]).sum(dim=1)
            rs1 = 100.0 * float((sr <= 1).float().mean().item())
            return 0.5 * (r5 + rs1)
        if dataset == "shoes":
            r1 = 100.0 * float((gr <= 1).float().mean().item())
            r10 = 100.0 * float((gr <= 10).float().mean().item())
            r50 = 100.0 * float((gr <= 50).float().mean().item())
            return (r1 + r10 + r50) / 3.0
        r10 = 100.0 * float((gr <= 10).float().mean().item())
        r50 = 100.0 * float((gr <= 50).float().mean().item())
        cat_avgs.append(0.5 * (r10 + r50))
    return float(np.mean(cat_avgs))


def metrics_compact(m, extra=None):
    out = {k: round(float(v), 4) for k, v in m.items()}
    if extra is not None and extra.get("n_tied_targets", 0) > 0:
        out["n_tied_targets"] = int(extra["n_tied_targets"])
        out["tie_expected_R@1"] = round(float(extra["tie_expected_R@1"]), 4)
    return out


# --------------------------------------------------------------------------- Clustered Bootstrap & Hit Counts
def compute_paired_stats_and_ci(dataset, queries, ranks_a, ranks_b, n_boot=2000, seed=42):
    """Paired hit deltas (B - A) + clustered bootstrap 95% CIs (by CIRR group / FIQ ref / Shoes ref)."""
    n = len(queries)
    gr_a = np.array([ranks_a[q.key][0] for q in queries], dtype=np.int64)
    gr_b = np.array([ranks_b[q.key][0] for q in queries], dtype=np.int64)

    if dataset == "cirr":
        sr_a = np.array([ranks_a[q.key][1] for q in queries], dtype=np.int64)
        sr_b = np.array([ranks_b[q.key][1] for q in queries], dtype=np.int64)
        metric_specs = [
            ("R@1", gr_a <= 1, gr_b <= 1),
            ("R@5", gr_a <= 5, gr_b <= 5),
            ("R@10", gr_a <= 10, gr_b <= 10),
            ("Rs@1", sr_a <= 1, sr_b <= 1),
        ]
        # Cluster by image group set.
        clusters = defaultdict(list)
        for i, q in enumerate(queries):
            clusters[tuple(sorted(q.group))].append(i)
        cluster_list = list(clusters.values())
    elif dataset == "shoes":
        metric_specs = [
            ("R@1", gr_a <= 1, gr_b <= 1),
            ("R@10", gr_a <= 10, gr_b <= 10),
            ("R@50", gr_a <= 50, gr_b <= 50),
        ]
        clusters = defaultdict(list)
        for i, q in enumerate(queries):
            clusters[q.reference].append(i)
        cluster_list = list(clusters.values())
    else:
        metric_specs = [
            ("R@10", gr_a <= 10, gr_b <= 10),
            ("R@50", gr_a <= 50, gr_b <= 50),
        ]
        # Cluster by (category, reference) and preserve category macro average in bootstrap.
        cat_clusters = {c: defaultdict(list) for c in FASHION_CATEGORIES}
        for i, q in enumerate(queries):
            cat_clusters[q.category][q.reference].append(i)
        cluster_list = {c: list(d.values()) for c, d in cat_clusters.items()}

    hits = {}
    for name, ha, hb in metric_specs:
        fixed = int((~ha & hb).sum())
        broken = int((ha & ~hb).sum())
        hits[name] = {
            "fixed": fixed,
            "broken": broken,
            "net": fixed - broken,
            "delta_pp": round(100.0 * (fixed - broken) / n, 4),
        }

    rng = np.random.default_rng(seed)
    boot_deltas = defaultdict(list)
    if dataset in ("cirr", "shoes"):
        c_lens = np.array([len(c) for c in cluster_list], dtype=np.float64)
        # Pre-aggregate per-cluster hit diffs for vectorized O(n_boot * n_clusters) speed.
        per_c = {}
        for name, ha, hb in metric_specs:
            diff = hb.astype(np.float64) - ha.astype(np.float64)
            per_c[name] = np.array([diff[idx].sum() for idx in cluster_list], dtype=np.float64)
        n_c = len(cluster_list)
        draw = rng.integers(0, n_c, size=(n_boot, n_c))
        denom = c_lens[draw].sum(axis=1)
        for name in per_c:
            vals = 100.0 * per_c[name][draw].sum(axis=1) / denom
            boot_deltas[name] = vals
        if dataset == "cirr":
            boot_deltas["Avg"] = 0.5 * (boot_deltas["R@5"] + boot_deltas["Rs@1"])
        else:
            boot_deltas["Avg"] = (boot_deltas["R@1"] + boot_deltas["R@10"] + boot_deltas["R@50"]) / 3.0
        n_clusters_meta = n_c
    else:
        # Stratified by category, clustered by reference image within category -> exact macro average.
        cat_boot = {name: [] for name, _, _ in metric_specs}
        n_clusters_meta = {}
        for c in FASHION_CATEGORIES:
            clist = cluster_list[c]
            n_c = len(clist)
            n_clusters_meta[c] = n_c
            c_lens = np.array([len(cl) for cl in clist], dtype=np.float64)
            draw = rng.integers(0, n_c, size=(n_boot, n_c))
            denom = c_lens[draw].sum(axis=1)
            for name, ha, hb in metric_specs:
                diff = hb.astype(np.float64) - ha.astype(np.float64)
                csum = np.array([diff[idx].sum() for idx in clist], dtype=np.float64)
                cat_boot[name].append(100.0 * csum[draw].sum(axis=1) / denom)
        for name in cat_boot:
            boot_deltas[name] = np.mean(cat_boot[name], axis=0)
        boot_deltas["Avg"] = 0.5 * (boot_deltas["R@10"] + boot_deltas["R@50"])

    ci_out = {}
    for name, arr in boot_deltas.items():
        lo, hi = np.quantile(arr, [0.025, 0.975])
        p_pos = float((arr > 0.0).mean())
        p_neg = float((arr < 0.0).mean())
        p_two = 2.0 * min(p_pos, p_neg)
        ci_out[name] = {
            "mean": round(float(arr.mean()), 4),
            "ci95_lo": round(float(lo), 4),
            "ci95_hi": round(float(hi), 4),
            "p_two_sided": round(float(min(1.0, p_two)), 4),
        }
    return {"hits": hits, "clustered_bootstrap_ci95": ci_out, "n_clusters": n_clusters_meta}


# --------------------------------------------------------------------------- Exact 1D Lambda-Oracle Scan
def exact_1d_lambda_oracle(dataset, cat_packs, A_by_cat, B_by_cat, full_ranks_by_key, mask_ref):
    """Exact continuous piecewise-linear scan over lambda in [0, 1] for S(lambda) = (1-lambda)*A + lambda*B.

    Checks all interval endpoints, crossing points, and midpoints per query so zero feasible
    lambda values are missed. Compares against `Full` to count:
      - `full_only_wins`: Full hits cutoff while NO shared lambda in [0, 1] can hit
        (decomposed into `always_beat_ge_K` vs `multi_competitor_conflict`, plus CIRR `joint_conflict`)
      - `oracle_only_wins`: Some shared lambda in [0, 1] hits while Full misses
    """
    cutoffs = [1, 5, 10] if dataset == "cirr" else ([1, 10, 50] if dataset == "shoes" else [10, 50])
    stats = {
        f"R@{k}": {"full_hits": 0, "oracle_hits": 0, "full_only": 0, "oracle_only": 0,
                   "full_only_always_dom": 0, "full_only_conflict": 0}
        for k in cutoffs
    }
    if dataset == "cirr":
        stats["Rs@1"] = {"full_hits": 0, "oracle_hits": 0, "full_only": 0, "oracle_only": 0,
                         "full_only_always_dom": 0, "full_only_conflict": 0}
        stats["Joint_R5_Rs1"] = {"full_hits": 0, "oracle_hits": 0, "full_only": 0, "oracle_only": 0,
                                 "full_only_sep_feasible_but_joint_conflict": 0,
                                 "full_only_indiv_infeasible": 0}

    oracle_best_ranks_by_cat = {}
    for cat, pack in cat_packs.items():
        a_mat = A_by_cat[cat].detach().float().cpu().numpy()
        b_mat = B_by_cat[cat].detach().float().cpu().numpy()
        n_q, n_g = a_mat.shape
        src_arr = pack["src_pos"].cpu().numpy()
        tgt_arr = pack["tgt_pos"].cpu().numpy()
        grp_arr = pack["grp_pos"].cpu().numpy() if pack["grp_pos"] is not None else None
        cat_best_gr = []
        cat_best_sr = []

        for i, q_obj in enumerate(pack["queries"]):
            ti = int(tgt_arr[i])
            si = int(src_arr[i])
            full_gr, full_sr = full_ranks_by_key[q_obj.key]

            if mask_ref and si == ti:
                # Reference == target masked out: impossible for both Full and any lambda.
                cat_best_gr.append(n_g)
                for k in cutoffs:
                    if full_gr <= k:
                        stats[f"R@{k}"]["full_hits"] += 1
                continue

            valid = np.ones(n_g, dtype=bool)
            valid[ti] = False
            if mask_ref:
                valid[si] = False

            u = a_mat[i] - a_mat[i, ti]
            w = b_mat[i] - b_mat[i, ti]
            v = w - u

            # Global competitors classification:
            # strictly >0 at both ends -> always beats target for all lambda in [0, 1]
            # strictly <0 at both ends -> never beats target for any lambda in [0, 1]
            u_v = u[valid]
            w_v = w[valid]
            v_v = v[valid]
            always_g = int(((u_v > 0.0) & (w_v > 0.0)).sum())
            active_mask = ~(((u_v > 0.0) & (w_v > 0.0)) | ((u_v < 0.0) & (w_v < 0.0)))
            u_act = u_v[active_mask]
            v_act = v_v[active_mask]

            # Gather exact crossing points inside (0, 1)
            nz = np.abs(v_act) > 1e-12
            cross = (-u_act[nz] / v_act[nz]) if nz.any() else np.empty(0, dtype=np.float64)
            cross = cross[(cross > 0.0) & (cross < 1.0)]

            # Include subset crossings on CIRR too (subset is a subset of valid, already covered,
            # but keep exact subset indices explicitly).
            pts = np.unique(np.concatenate([np.array([0.0, 1.0]), cross]))
            if pts.size > 1:
                mids = 0.5 * (pts[:-1] + pts[1:])
                eval_lams = np.concatenate([pts, mids])
            else:
                eval_lams = pts

            # Evaluate global rank across all eval_lams: [M, N_act]
            if u_act.size > 0:
                vals_g = u_act[None, :] + eval_lams[:, None] * v_act[None, :]
                # Optimistic oracle: ties can favor target (strict > 0 counts as beating target),
                # giving the strongest possible upper bound for the shared-lambda family.
                g_ranks = 1 + always_g + (vals_g > 0.0).sum(axis=1)
            else:
                g_ranks = np.full(eval_lams.shape[0], 1 + always_g, dtype=np.int64)
            min_gr = int(g_ranks.min())
            cat_best_gr.append(min_gr)

            for k in cutoffs:
                st = stats[f"R@{k}"]
                f_hit = full_gr <= k
                o_hit = min_gr <= k
                if f_hit:
                    st["full_hits"] += 1
                if o_hit:
                    st["oracle_hits"] += 1
                if f_hit and not o_hit:
                    st["full_only"] += 1
                    if always_g >= k:
                        st["full_only_always_dom"] += 1
                    else:
                        st["full_only_conflict"] += 1
                elif o_hit and not f_hit:
                    st["oracle_only"] += 1

            if dataset == "cirr":
                grp_members = [int(m) for m in grp_arr[i] if int(m) != ti and (not mask_ref or int(m) != si)]
                u_s = u[grp_members]
                w_s = w[grp_members]
                v_s = v[grp_members]
                always_s = int(((u_s > 0.0) & (w_s > 0.0)).sum())
                vals_s = u_s[None, :] + eval_lams[:, None] * v_s[None, :]
                s_ranks = 1 + (vals_s > 0.0).sum(axis=1)
                min_sr = int(s_ranks.min())
                cat_best_sr.append(min_sr)

                st_s = stats["Rs@1"]
                fs_hit = full_sr <= 1
                os_hit = min_sr <= 1
                if fs_hit:
                    st_s["full_hits"] += 1
                if os_hit:
                    st_s["oracle_hits"] += 1
                if fs_hit and not os_hit:
                    st_s["full_only"] += 1
                    if always_s >= 1:
                        st_s["full_only_always_dom"] += 1
                    else:
                        st_s["full_only_conflict"] += 1
                elif os_hit and not fs_hit:
                    st_s["oracle_only"] += 1

                st_j = stats["Joint_R5_Rs1"]
                fj_hit = (full_gr <= 5) and (full_sr <= 1)
                oj_hit = bool(((g_ranks <= 5) & (s_ranks <= 1)).any())
                if fj_hit:
                    st_j["full_hits"] += 1
                if oj_hit:
                    st_j["oracle_hits"] += 1
                if fj_hit and not oj_hit:
                    st_j["full_only"] += 1
                    if (min_gr <= 5) and (min_sr <= 1):
                        st_j["full_only_sep_feasible_but_joint_conflict"] += 1
                    else:
                        st_j["full_only_indiv_infeasible"] += 1
                elif oj_hit and not fj_hit:
                    st_j["oracle_only"] += 1

        oracle_best_ranks_by_cat[cat] = (np.array(cat_best_gr), np.array(cat_best_sr) if dataset == "cirr" else None)

    # Compute macro/micro oracle ceiling percentages
    oracle_ceiling = {}
    if dataset == "fashioniq":
        for k in cutoffs:
            oracle_ceiling[f"R@{k}"] = round(
                float(np.mean([100.0 * (oracle_best_ranks_by_cat[c][0] <= k).mean() for c in FASHION_CATEGORIES])), 4
            )
        oracle_ceiling["Avg"] = round(0.5 * (oracle_ceiling["R@10"] + oracle_ceiling["R@50"]), 4)
    else:
        n_q_tot = sum(len(p["queries"]) for p in cat_packs.values())
        for k in cutoffs:
            oracle_ceiling[f"R@{k}"] = round(100.0 * stats[f"R@{k}"]["oracle_hits"] / n_q_tot, 4)
        if dataset == "cirr":
            oracle_ceiling["Rs@1"] = round(100.0 * stats["Rs@1"]["oracle_hits"] / n_q_tot, 4)
            oracle_ceiling["Avg"] = round(0.5 * (oracle_ceiling["R@5"] + oracle_ceiling["Rs@1"]), 4)
        else:
            oracle_ceiling["Avg"] = round(
                (oracle_ceiling["R@1"] + oracle_ceiling["R@10"] + oracle_ceiling["R@50"]) / 3.0, 4
            )
    return {"oracle_ceiling_pct": oracle_ceiling, "per_query_counts": stats}


# --------------------------------------------------------------------------- Delta(alpha * p * E) Decomposition
def decompose_edit_flips(dataset, cat_packs, base_scores, full_scores, prox_by_cat, edit_by_cat,
                         alpha_e, mask_ref):
    """Algebraic identity Delta(alpha*p*E) = alpha*p_bar*Delta E + alpha*E_bar*Delta p on all fixed/broken queries.

    Compares target t against the top-1 non-target competitor f (under `base_scores`) on every query
    where adding `alpha_e * p * E` flips a primary cutoff (R@1/R@5/Rs@1 on CIRR; R@1/R@10 on FIQ/Shoes).
    """
    if dataset == "cirr":
        cutoff_name, k_cut = "R@1_and_Rs@1", 1
    elif dataset == "shoes":
        cutoff_name, k_cut = "R@1", 1
    else:
        cutoff_name, k_cut = "R@10", 10

    def analyze_subset(flips):
        if not flips:
            return {"count": 0}
        dir_c = np.array([x["dir_term"] for x in flips], dtype=np.float64)
        prx_c = np.array([x["prox_term"] for x in flips], dtype=np.float64)
        tot_c = np.array([x["tot_term"] for x in flips], dtype=np.float64)
        return {
            "count": len(flips),
            "mean_dir_term": round(float(dir_c.mean()), 5),
            "mean_prox_term": round(float(prx_c.mean()), 5),
            "mean_total": round(float(tot_c.mean()), 5),
            "median_dir_term": round(float(np.median(dir_c)), 5),
            "median_prox_term": round(float(np.median(prx_c)), 5),
            "pct_both_pos": round(100.0 * float(((dir_c > 0) & (prx_c > 0)).mean()), 2),
            "pct_dir_pos_prox_neg": round(100.0 * float(((dir_c > 0) & (prx_c <= 0)).mean()), 2),
            "pct_dir_neg_prox_pos": round(100.0 * float(((dir_c <= 0) & (prx_c > 0)).mean()), 2),
            "pct_both_neg": round(100.0 * float(((dir_c <= 0) & (prx_c <= 0)).mean()), 2),
            "pct_dir_dominates_abs": round(100.0 * float((np.abs(dir_c) > np.abs(prx_c)).mean()), 2),
        }

    fixed_g, broken_g = [], []
    fixed_s, broken_s = [], []

    for cat, pack in cat_packs.items():
        b_sc = base_scores[cat].detach().float().clone()
        f_sc = full_scores[cat].detach().float().clone()
        p_mat = prox_by_cat[cat].detach().float()
        e_mat = edit_by_cat[cat].detach().float()
        if mask_ref:
            b_sc[pack["row_ar"], pack["src_pos"]] = -1e10
            f_sc[pack["row_ar"], pack["src_pos"]] = -1e10

        y_pos = pack["tgt_pos"]
        b_gr = 1 + (b_sc > b_sc[pack["row_ar"], y_pos].unsqueeze(1)).sum(dim=1)
        f_gr = 1 + (f_sc > f_sc[pack["row_ar"], y_pos].unsqueeze(1)).sum(dim=1)

        # Find highest-scoring non-target competitor f under base_scores (top-1 confuser).
        b_no_tgt = b_sc.clone()
        b_no_tgt[pack["row_ar"], y_pos] = -1e10
        comp_idx = b_no_tgt.argmax(dim=1)

        for i in range(len(pack["queries"])):
            ti = int(y_pos[i].item())
            fi = int(comp_idx[i].item())
            if mask_ref and int(pack["src_pos"][i].item()) == ti:
                continue
            pt, pf = float(p_mat[i, ti].item()), float(p_mat[i, fi].item())
            et, ef = float(e_mat[i, ti].item()), float(e_mat[i, fi].item())
            entry = {
                "dir_term": alpha_e * 0.5 * (pt + pf) * (et - ef),
                "prox_term": alpha_e * 0.5 * (et + ef) * (pt - pf),
                "tot_term": alpha_e * (pt * et - pf * ef),
            }
            bg, fg = int(b_gr[i].item()), int(f_gr[i].item())
            if bg > k_cut and fg <= k_cut:
                fixed_g.append(entry)
            elif bg <= k_cut and fg > k_cut:
                broken_g.append(entry)

            if dataset == "cirr":
                grp = pack["grp_pos"][i]
                g_list = [int(m.item()) for m in grp if int(m.item()) != ti and int(m.item()) != int(pack["src_pos"][i].item())]
                b_s = 1 + sum(1 for m in g_list if float(b_sc[i, m].item()) > float(b_sc[i, ti].item()))
                f_s = 1 + sum(1 for m in g_list if float(f_sc[i, m].item()) > float(f_sc[i, ti].item()))
                if (b_s > 1 and f_s == 1) or (b_s == 1 and f_s > 1):
                    # Top subset competitor under base_scores
                    best_m = max(g_list, key=lambda m: float(b_sc[i, m].item()))
                    pm, em = float(p_mat[i, best_m].item()), float(e_mat[i, best_m].item())
                    s_entry = {
                        "dir_term": alpha_e * 0.5 * (pt + pm) * (et - em),
                        "prox_term": alpha_e * 0.5 * (et + em) * (pt - pm),
                        "tot_term": alpha_e * (pt * et - pm * em),
                    }
                    if b_s > 1 and f_s == 1:
                        fixed_s.append(s_entry)
                    else:
                        broken_s.append(s_entry)

    out = {
        "global_cutoff": f"R@{k_cut}",
        "global_fixed": analyze_subset(fixed_g),
        "global_broken": analyze_subset(broken_g),
    }
    if dataset == "cirr":
        out["subset_Rs1_fixed"] = analyze_subset(fixed_s)
        out["subset_Rs1_broken"] = analyze_subset(broken_s)
    return out


def compute_bound_and_regime_bins(dataset, cat_packs, c_scores, full_scores, prox_by_cat, edit_by_cat,
                                  ranks_c, ranks_full, mask_ref, alpha_e):
    """Compute (1) |p*E| quantiles vs Cauchy-Schwarz bound p*sqrt(2(1-p)) in 10 p-bins, and
    (2) Far / Mid / Near stratified gains by BOTH target p_t AND top-1 competitor p_f."""
    p_vals, pe_vals = [], []
    for cat, pack in cat_packs.items():
        p_m = prox_by_cat[cat]
        e_m = edit_by_cat[cat]
        # Subsample up to 200k candidate entries per category for exact stable quantiles.
        flat_p = p_m.reshape(-1)
        flat_pe = (p_m * e_m).abs().reshape(-1)
        step = max(1, flat_p.numel() // 200000)
        p_vals.append(flat_p[::step].cpu().numpy())
        pe_vals.append(flat_pe[::step].cpu().numpy())
    p_all = np.concatenate(p_vals)
    pe_all = np.concatenate(pe_vals)
    bound_bins = []
    edges = np.linspace(0.0, 1.0, 11)
    for b_i in range(10):
        lo, hi = float(edges[b_i]), float(edges[b_i + 1])
        m = (p_all >= lo) & (p_all <= hi if b_i == 9 else p_all < hi)
        mid = 0.5 * (lo + hi)
        cs_bound = mid * math.sqrt(max(0.0, 2.0 * (1.0 - mid)))
        if m.any():
            arr = pe_all[m]
            bound_bins.append({
                "p_lo": round(lo, 2), "p_hi": round(hi, 2), "p_mid": round(mid, 2),
                "count": int(m.sum()),
                "cs_upper_bound": round(cs_bound, 4),
                "emp_q50": round(float(np.quantile(arr, 0.50)), 4),
                "emp_q90": round(float(np.quantile(arr, 0.90)), 4),
                "emp_q99": round(float(np.quantile(arr, 0.99)), 4),
                "emp_max": round(float(arr.max()), 4),
            })

    # Target p_t and top-1 competitor p_f stratification (tertiles: Far / Mid / Near)
    rows_info = []
    for cat, pack in cat_packs.items():
        c_m = c_scores[cat].detach().float().clone()
        p_m = prox_by_cat[cat].detach().float()
        if mask_ref:
            c_m[pack["row_ar"], pack["src_pos"]] = -1e10
        y_pos = pack["tgt_pos"]
        c_no_t = c_m.clone()
        c_no_t[pack["row_ar"], y_pos] = -1e10
        comp_idx = c_no_t.argmax(dim=1)
        for i, q_obj in enumerate(pack["queries"]):
            ti = int(y_pos[i].item())
            fi = int(comp_idx[i].item())
            gr_c, sr_c = ranks_c[q_obj.key]
            gr_f, sr_f = ranks_full[q_obj.key]
            rows_info.append({
                "key": q_obj.key, "cat": cat,
                "p_tgt": float(p_m[i, ti].item()),
                "p_comp": float(p_m[i, fi].item()),
                "gr_c": gr_c, "sr_c": sr_c, "gr_f": gr_f, "sr_f": sr_f,
            })

    def stratify(field):
        vals = np.array([r[field] for r in rows_info])
        q1, q2 = np.quantile(vals, [1.0 / 3.0, 2.0 / 3.0])
        bins = [("Far", vals < q1), ("Mid", (vals >= q1) & (vals < q2)), ("Near", vals >= q2)]
        res = {"cutpoints": [round(float(q1), 4), round(float(q2), 4)], "bins": {}}
        for bname, bmask in bins:
            sub = [rows_info[i] for i in range(len(rows_info)) if bmask[i]]
            n_s = len(sub)
            if dataset == "cirr":
                c_r5 = 100.0 * sum(r["gr_c"] <= 5 for r in sub) / n_s
                f_r5 = 100.0 * sum(r["gr_f"] <= 5 for r in sub) / n_s
                c_rs1 = 100.0 * sum(r["sr_c"] <= 1 for r in sub) / n_s
                f_rs1 = 100.0 * sum(r["sr_f"] <= 1 for r in sub) / n_s
                res["bins"][bname] = {
                    "n": n_s,
                    "R@5_C": round(c_r5, 2), "R@5_Full": round(f_r5, 2), "dR@5": round(f_r5 - c_r5, 2),
                    "Rs@1_C": round(c_rs1, 2), "Rs@1_Full": round(f_rs1, 2), "dRs@1": round(f_rs1 - c_rs1, 2),
                    "dAvg": round(0.5 * ((f_r5 - c_r5) + (f_rs1 - c_rs1)), 2),
                }
            elif dataset == "shoes":
                c_r1 = 100.0 * sum(r["gr_c"] <= 1 for r in sub) / n_s
                f_r1 = 100.0 * sum(r["gr_f"] <= 1 for r in sub) / n_s
                c_r10 = 100.0 * sum(r["gr_c"] <= 10 for r in sub) / n_s
                f_r10 = 100.0 * sum(r["gr_f"] <= 10 for r in sub) / n_s
                c_r50 = 100.0 * sum(r["gr_c"] <= 50 for r in sub) / n_s
                f_r50 = 100.0 * sum(r["gr_f"] <= 50 for r in sub) / n_s
                res["bins"][bname] = {
                    "n": n_s,
                    "R@1_C": round(c_r1, 2), "R@1_Full": round(f_r1, 2), "dR@1": round(f_r1 - c_r1, 2),
                    "dAvg": round(((f_r1 - c_r1) + (f_r10 - c_r10) + (f_r50 - c_r50)) / 3.0, 2),
                }
            else:
                c_r10 = 100.0 * sum(r["gr_c"] <= 10 for r in sub) / n_s
                f_r10 = 100.0 * sum(r["gr_f"] <= 10 for r in sub) / n_s
                c_r50 = 100.0 * sum(r["gr_c"] <= 50 for r in sub) / n_s
                f_r50 = 100.0 * sum(r["gr_f"] <= 50 for r in sub) / n_s
                res["bins"][bname] = {
                    "n": n_s,
                    "R@10_C": round(c_r10, 2), "R@10_Full": round(f_r10, 2), "dR@10": round(f_r10 - c_r10, 2),
                    "dAvg": round(0.5 * ((f_r10 - c_r10) + (f_r50 - c_r50)), 2),
                }
        return res

    return {
        "cauchy_schwarz_bins": bound_bins,
        "by_target_p": stratify("p_tgt"),
        "by_top1_competitor_p": stratify("p_comp"),
    }


# --------------------------------------------------------------------------- Train Calibration Pack (Zero Val Leakage)
@torch.inference_mode()
def encode_qb_bank_once(model, data_root, assets_root, dataset, cats, device, batch_size, num_workers,
                        qb_size, use_dict, ssl_field, zca_eps):
    """Encode the exact eval_v2 seed=42 train QB query bank ONCE and reuse across val & train-cal galleries."""
    tr_bench = load_split(data_root, dataset, "train", 0, show_progress=False, combiner_text=use_dict)
    tr_store = V2SplitStore(
        assets_root, dataset, "train",
        need_clip_cache=False, need_dino_cls=True, need_zca=True,
        zca_dataset=dataset, zca_eps=zca_eps, ssl_field=ssl_field,
    )
    rng = np.random.default_rng(42)
    pool_idx_by_cat = {}
    chosen_set = set()
    for cat in sorted(cats):
        c_all = [i for i, q in enumerate(tr_bench.queries) if q.category == cat]
        n_c = min(int(qb_size), len(c_all))
        picked = rng.choice(c_all, size=n_c, replace=False).tolist()
        pool_idx_by_cat[cat] = picked
        chosen_set.update(picked)

    unique_idx = sorted(chosen_set)
    pos_map = {orig_i: pos for pos, orig_i in enumerate(unique_idx)}
    sub_queries = [tr_bench.queries[i] for i in unique_idx]
    from eval_v2 import encode_all_queries
    bank_q_cpu, _, _ = encode_all_queries(
        model, tr_store, sub_queries, device, batch_size, num_workers,
        show_progress=False, image_paths=tr_bench.image_paths, return_edit_dir=False,
    )
    bank_q = bank_q_cpu.to(device).float()
    bank_by_cat = {
        cat: bank_q[torch.tensor([pos_map[i] for i in pool_idx_by_cat[cat]], dtype=torch.long, device=device)]
        for cat in pool_idx_by_cat
    }
    return bank_by_cat, tr_bench, tr_store


@torch.inference_mode()
def apply_qb_bank_to_gallery(gal_dict, bank_by_cat, qb_tau=14.0):
    col_chunk = 16384
    for cat, g in gal_dict.items():
        b_q = bank_by_cat[cat]
        n_b = b_q.shape[0]
        g_vec = g["vec"].float()
        parts = []
        for s in range(0, g_vec.shape[0], col_chunk):
            sim = b_q @ g_vec[s:s + col_chunk].t()
            parts.append((torch.logsumexp(sim * float(qb_tau), dim=0) - math.log(n_b)) / float(qb_tau))
        g["qb_bias"] = torch.cat(parts, dim=0)


@torch.inference_mode()
def build_train_calibration_pack(model, tr_bench, tr_store, bank_by_cat, args, device, zca_eps, ssl_field, max_rank):
    """Build a held-out train calibration pack strictly from the train split (zero val leakage)."""
    vis_clip_tr = load_visual_field_variants(args.assets_root, args.dataset, "train", "global", eps=zca_eps)
    vis_dino_tr = load_visual_field_variants(args.assets_root, args.dataset, "train", ssl_field, eps=zca_eps)
    vis_d2_tr = load_visual_field_variants(args.assets_root, args.dataset, "train", "dinov2_cls", eps=zca_eps)

    rng = np.random.default_rng(args.seed + 101)
    cats = sorted(tr_bench.galleries.keys())
    per_cat_q = max(1, args.train_cal_n // len(cats))

    sel_queries = []
    cal_galleries = {}
    for cat in cats:
        c_q = [q for q in tr_bench.queries if q.category == cat]
        n_take = min(per_cat_q, len(c_q))
        picked_q = [c_q[int(i)] for i in rng.choice(len(c_q), size=n_take, replace=False)]
        sel_queries.extend(picked_q)

        must_list = [q.reference for q in picked_q] + [q.target for q in picked_q]
        if args.dataset == "cirr":
            for q in picked_q:
                must_list.extend(q.group)
        must_have = list(dict.fromkeys(must_list))
        must_set = set(must_have)
        rem = [n for n in tr_bench.galleries[cat] if n not in must_set]
        need_extra = max(0, min(len(rem), args.train_cal_gal - len(must_have)))
        if need_extra > 0:
            extra = [rem[int(i)] for i in rng.choice(len(rem), size=need_extra, replace=False)]
            cal_galleries[cat] = must_have + extra
        else:
            cal_galleries[cat] = must_have

    gal_cal = encode_unique_gallery(
        model, tr_store, cal_galleries, device, args.batch_size, args.num_workers,
        show_progress=False, image_paths=tr_bench.image_paths,
    )
    if args.qb_beta > 0.0 and bank_by_cat is not None:
        apply_qb_bank_to_gallery(gal_cal, bank_by_cat, qb_tau=args.qb_tau)

    q_pack = encode_queries_full_pack(
        model, tr_store, sel_queries, device, args.batch_size, args.num_workers,
        tr_bench.image_paths, max_rank, include_empty_q0=True,
    )

    tr_packs = {}
    for cat in cats:
        q_idx = [i for i, q in enumerate(sel_queries) if q.category == cat]
        g = gal_cal[cat]
        gv = g["vec"].float()
        qb = g.get("qb_bias")
        g_rows = g["rows"]
        r_rows = [q_pack["ref_rows"][i] for i in q_idx]
        self_m = (
            torch.as_tensor(r_rows, device=device).unsqueeze(1)
            == torch.as_tensor(g_rows, device=device).unsqueeze(0)
        )
        qv = q_pack["q_c"][q_idx].to(device).float()
        vr = q_pack["v_ref"][q_idx].to(device).float()
        q0 = q_pack["q_0"][q_idx].to(device).float()
        gm = q_pack["gamma"][q_idx].to(device).float()
        c_mat = qv @ gv.t()
        if qb is not None and args.qb_beta > 0.0:
            c_mat = c_mat - float(args.qb_beta) * qb.float().unsqueeze(0)
        prox = (vr @ gv.t()).clamp(0.0, 1.0)
        rz = tr_store.zca_slice(r_rows, device).float()
        gz = g["zca"].float()
        p_raw = (rz @ gz.t()).masked_fill(self_m, 0.0)
        d_t = project_edit_dir(qv, vr, q_pack["b_ft"][q_idx].to(device))
        e_raw, _, _ = compute_edit_matrix(d_t, vr, gv, self_m)

        vis_tr = {}
        r_t_cpu = torch.tensor(r_rows, dtype=torch.long)
        g_t_cpu = torch.tensor(g_rows, dtype=torch.long)
        for v_prefix, v_dict in [("clip", vis_clip_tr), ("dino", vis_dino_tr), ("dinov2", vis_d2_tr)]:
            if v_dict is None:
                continue
            for v_mode, mat in v_dict.items():
                vis_tr[f"{v_prefix}_{v_mode}"] = (
                    mat[r_t_cpu].to(device) @ mat[g_t_cpu].to(device).t()
                ).masked_fill(self_m, 0.0)
        vis_tr["ft_clip_prox"] = prox.masked_fill(self_m, 0.0)

        pact_q0 = compute_pact_chord_matrix(F.normalize(qv - q0, dim=-1, eps=1e-6), vr, gv, self_m)
        pact_vr = compute_pact_chord_matrix(F.normalize(qv - vr, dim=-1, eps=1e-6), vr, gv, self_m)

        src_pos = torch.tensor([g["pos"][sel_queries[i].reference] for i in q_idx], dtype=torch.long, device=device)
        tgt_pos = torch.tensor([g["pos"][sel_queries[i].target] for i in q_idx], dtype=torch.long, device=device)
        grp_pos = None
        if args.dataset == "cirr":
            grp_pos = torch.tensor(
                [[g["pos"][m] for m in sel_queries[i].group] for i in q_idx],
                dtype=torch.long, device=device,
            )

        tr_packs[cat] = {
            "queries": [sel_queries[i] for i in q_idx],
            "names": g["names"],
            "pos": g["pos"],
            "row_ar": torch.arange(len(q_idx), device=device),
            "src_pos": src_pos,
            "tgt_pos": tgt_pos,
            "grp_pos": grp_pos,
            "self_m": self_m,
            "C": c_mat,
            "prox": prox,
            "gamma": gm,
            "P_raw": p_raw,
            "E_raw": e_raw,
            "vis_tr": vis_tr,
            "pact_q0": pact_q0,
            "pact_vr": pact_vr,
        }
    return tr_packs


def rms_over_packs(packs, fn):
    sq_sum, count = 0.0, 0
    for p in packs.values():
        t = fn(p)
        m = ~p["self_m"]
        vals = t[m]
        sq_sum += float(vals.square().sum().item())
        count += int(vals.numel())
    return math.sqrt(max(1e-12, sq_sum / max(1, count)))


def mean_over_packs(packs, fn):
    s, count = 0.0, 0
    for p in packs.values():
        t = fn(p)
        m = ~p["self_m"]
        vals = t[m]
        s += float(vals.sum().item())
        count += int(vals.numel())
    return s / max(1, count)


# --------------------------------------------------------------------------- Wall-Clock Latency Benchmark
@torch.inference_mode()
def benchmark_latency_and_storage(model, bench, store, gal_union, device, batch_size=256, edit_alpha=0.25, edit_rank=8):
    """CUDA-synchronized warmup + 20-pass timing separating query encoding, B(T) SVD, and gallery scoring."""
    first_cat = next(iter(gal_union.keys()))
    g = gal_union[first_cat]
    cat_queries = [q for q in bench.queries if q.category == first_cat][:batch_size]
    bs = len(cat_queries)
    ref_rows = [store.row_of[q.reference] for q in cat_queries]
    ds = OnlineImageRowDataset(store, bench.image_paths, ref_rows)
    pixels = torch.stack([ds[i]["pixel"] for i in range(bs)], dim=0).to(device, dtype=torch.bfloat16)
    caps = [q.caption for q in cat_queries]
    rz = store.zca_slice(ref_rows, device).float()
    gv = g["vec"].float()
    gz = g["zca"].float()
    qb = g.get("qb_bias")
    qb_f = qb.float().unsqueeze(0) if qb is not None else None
    self_m = (
        torch.as_tensor(ref_rows, device=device).unsqueeze(1)
        == torch.as_tensor(g["rows"], device=device).unsqueeze(0)
    )

    def _run_encode_only():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rg, rp, rv = model.clip.encode_images_online(pixels)
            tw, tm, teos = model.clip.encode_text(caps, device)
            f_ref, gg, sp256, pmask = model.visual(rg, rp, rv, return_spatial=True)
            v_ref, _ = model.composer.encode_gallery(f_ref, gg)
            f_mod = model.text_enc(teos, tw, tm)
            q_c, _, _ = model.composer.compose_query(f_ref, gg, sp256, pmask, f_mod, tw, tm, teos)
            gam = model.hub_scorer.gamma(teos.detach())
        return F.normalize(q_c.float(), dim=-1), F.normalize(v_ref.float(), dim=-1), gam.float(), tw, tm, teos

    def _time_fn(fn, n_warm=5, n_rep=20):
        for _ in range(n_warm):
            fn()
        torch.cuda.synchronize()
        times_ms = []
        for _ in range(n_rep):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times_ms.append(1e3 * (time.perf_counter() - t0) / bs)
        arr = np.array(times_ms, dtype=np.float64)
        return {
            "median_ms_per_q": round(float(np.median(arr)), 4),
            "p95_ms_per_q": round(float(np.quantile(arr, 0.95)), 4),
            "qps": round(float(1000.0 / np.median(arr)), 1),
        }

    # Pre-encode tensors for isolated scoring benchmark
    qv, vr, gam, tw, tm, teos = _run_encode_only()
    from model_v21 import compute_instruction_edit_direction
    d_t = compute_instruction_edit_direction(qv, vr, tw, tm, teos, max_rank=edit_rank).float()

    t_enc = _time_fn(_run_encode_only, n_warm=3, n_rep=10)
    t_svd = _time_fn(lambda: compute_instruction_edit_direction(qv, vr, tw, tm, teos, max_rank=edit_rank),
                     n_warm=3, n_rep=10)

    def _score_C():
        s = qv @ gv.t()
        if qb_f is not None:
            s = s - 0.50 * qb_f
        return s

    def _score_CP():
        s = _score_C()
        p = (vr @ gv.t()).clamp(0.0, 1.0)
        sp = ((1.0 - p) * (rz @ gz.t())).masked_fill(self_m, 0.0)
        return s + gam * sp

    def _score_CE():
        s = _score_C()
        p = (vr @ gv.t()).clamp(0.0, 1.0)
        se = ((d_t @ gv.t()) - (d_t * vr).sum(dim=-1, keepdim=True)).masked_fill(self_m, 0.0)
        return s + edit_alpha * p * se

    def _score_Full():
        s = _score_C()
        p = (vr @ gv.t()).clamp(0.0, 1.0)
        sp = ((1.0 - p) * (rz @ gz.t())).masked_fill(self_m, 0.0)
        se = ((d_t @ gv.t()) - (d_t * vr).sum(dim=-1, keepdim=True)).masked_fill(self_m, 0.0)
        return s + gam * sp + edit_alpha * p * se

    return {
        "gpu_name": torch.cuda.get_device_name(device) if torch.cuda.is_available() else "cpu",
        "gallery_category": first_cat,
        "gallery_size": int(gv.shape[0]),
        "batch_size": bs,
        "query_encode_clip_composer": t_enc,
        "bt_svd_cpu_per_q": t_svd,
        "scoring_C": _time_fn(_score_C),
        "scoring_C_plus_P": _time_fn(_score_CP),
        "scoring_C_plus_E": _time_fn(_score_CE),
        "scoring_Full": _time_fn(_score_Full),
        "gallery_storage_bytes_per_image": {
            "clip_fp16": int(gv.shape[1] * 2),
            "zca_ssl_fp16": int(gz.shape[1] * 2),
            "qb_bias_fp32": 4,
            "total_bytes": int(gv.shape[1] * 2 + gz.shape[1] * 2 + 4),
        },
        "note": "Reference image ZCA-SSL vector read from offline cache; new unseen reference image requires one frozen DINOv3 forward (~3.5 ms/img at bs=64).",
    }


# --------------------------------------------------------------------------- CIRCUS & FIQ Unseen Subsets
def load_circus_keys(circus_csv, dataset):
    if not circus_csv.is_file():
        return None
    all_k, solved_k, unsolved_k = set(), set(), set()
    with circus_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["dataset"] != dataset:
                continue
            k = row["query_key"]
            all_k.add(k)
            if row["circus_split"] == "solved":
                solved_k.add(k)
            else:
                unsolved_k.add(k)
    if not all_k:
        return None
    return {"all": all_k, "solved": solved_k, "unsolved": unsolved_k}


def eval_subset_from_records(dataset, records, allowed_keys):
    sub = [r for r in records if r["key"] in allowed_keys]
    if not sub:
        return None
    s = summarize(dataset, sub)["metrics"]
    if dataset == "cirr":
        s["Avg"] = s["mean(R@5,Rs@1)"]
    elif dataset == "shoes":
        s["Avg"] = s["mean(R@1,R@10,R@50)"]
    else:
        s["Avg"] = s["mean(R@10,R@50)"]
    return {"queries": len(sub), **{k: round(float(v), 4) for k, v in s.items()}}


def fiq_unseen_val_keys(tr_bench, val_bench):
    """Return val query keys whose reference AND target never appear in any FashionIQ train triplet."""
    train_imgs = set()
    for q in tr_bench.queries:
        train_imgs.add(q.reference)
        if q.target is not None:
            train_imgs.add(q.target)
    unseen = {q.key for q in val_bench.queries if (q.reference not in train_imgs and q.target not in train_imgs)}
    return unseen, len(val_bench.queries) - len(unseen)


# --------------------------------------------------------------------------- Single-Run Audit Driver
def audit_single_run(args, run_name, run_latency=False):
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = args.runs_root / args.dataset / run_name / "train" / "best.pt"
    out_dir = args.output_root / args.dataset / run_name
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "rigorous_audit.json"
    if out_json.is_file() and not args.clean:
        print(f"[RESUME] Loading existing {out_json}", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    print(f"\n========== RIGOROUS AUDIT | {args.dataset} / {run_name} ==========", flush=True)
    model, meta = load_v2_checkpoint(ckpt, args.clip_path, device)
    use_dict = bool(meta.get("use_dict", True))
    zca_eps = float(meta.get("zca_eps", 0.05))
    ssl_field = str(meta.get("ssl_field", "cls"))
    anneal_k = float(meta.get("twin_anneal_k", 1.0))
    alpha_e = float(meta.get("edit_alpha", 0.25))
    max_rank = int(meta.get("edit_rank", 8))

    bench = load_split(args.data_root, args.dataset, "val", 0, show_progress=False, combiner_text=use_dict)
    store = V2SplitStore(
        args.assets_root, args.dataset, "val",
        need_clip_cache=False, need_dino_cls=True,
        need_zca=True, zca_dataset=args.dataset, zca_eps=zca_eps, ssl_field=ssl_field,
    )
    vis_clip_val = load_visual_field_variants(args.assets_root, args.dataset, "val", "global", eps=zca_eps)
    vis_dino_val = load_visual_field_variants(args.assets_root, args.dataset, "val", ssl_field, eps=zca_eps)
    vis_d2_val = load_visual_field_variants(args.assets_root, args.dataset, "val", "dinov2_cls", eps=zca_eps)

    union_gal = bench.index_galleries if (bench.dataset == "fashioniq" and bench.index_galleries) else bench.galleries
    gal_union = encode_unique_gallery(
        model, store, union_gal, device, args.batch_size, args.num_workers,
        show_progress=False, image_paths=bench.image_paths,
    )
    bank_by_cat, tr_bench, tr_store = encode_qb_bank_once(
        model, args.data_root, args.assets_root, args.dataset, list(gal_union.keys()), device,
        args.batch_size, args.num_workers, args.qb_size, use_dict, ssl_field, zca_eps,
    )
    if args.qb_beta > 0.0:
        apply_qb_bank_to_gallery(gal_union, bank_by_cat, qb_tau=args.qb_tau)

    q_pack = encode_queries_full_pack(
        model, store, bench.queries, device, args.batch_size, args.num_workers,
        bench.image_paths, max_rank, include_empty_q0=True,
    )

    # Train calibration pack (strictly train split, zero val leakage)
    print("  [1/6] Building held-out train calibration pack (zero val leakage)...", flush=True)
    tr_packs = build_train_calibration_pack(
        model, tr_bench, tr_store, bank_by_cat, args, device, zca_eps, ssl_field, max_rank,
    )
    p_bar_train = mean_over_packs(tr_packs, lambda p: p["prox"])
    rms_P_full_tr = rms_over_packs(tr_packs, lambda p: p["gamma"] * (1.0 - p["prox"]) * p["P_raw"])
    rms_E_full_tr = rms_over_packs(tr_packs, lambda p: alpha_e * p["prox"] * p["E_raw"])
    rms_P_raw_tr = rms_over_packs(tr_packs, lambda p: p["P_raw"])
    rms_E_raw_tr = rms_over_packs(tr_packs, lambda p: p["E_raw"])
    rms_gP_raw_tr = rms_over_packs(tr_packs, lambda p: p["gamma"] * p["P_raw"])
    rms_P_inv_tr = rms_over_packs(tr_packs, lambda p: p["gamma"] * p["prox"] * p["P_raw"])
    rms_E_inv_tr = rms_over_packs(tr_packs, lambda p: alpha_e * (1.0 - p["prox"]) * p["E_raw"])
    rms_P_cmean_tr = rms_over_packs(tr_packs, lambda p: p["gamma"] * (1.0 - p_bar_train) * p["P_raw"])
    rms_E_cmean_tr = rms_over_packs(tr_packs, lambda p: alpha_e * p_bar_train * p["E_raw"])
    rms_P_p4_tr = rms_over_packs(tr_packs, lambda p: p["gamma"] * (1.0 - p["prox"].pow(4.0)) * p["P_raw"])

    # Train grid search for Strong Query-Shared Constant Fusion (mask_ref matches dataset primary protocol)
    tr_mask_ref = (args.dataset != "fashioniq")
    grid_a_glob = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18]
    grid_a_gam = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5]
    grid_b = [0.0, 0.04, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30, 0.35]

    best_tr_glob = (-1.0, 0.0, 0.0)
    for a in grid_a_glob:
        for b in grid_b:
            sc = {c: p["C"] + a * p["P_raw"] + b * p["E_raw"] for c, p in tr_packs.items()}
            avg = rank_pack_fast_avg(args.dataset, tr_packs, sc, tr_mask_ref)
            if avg > best_tr_glob[0]:
                best_tr_glob = (avg, a, b)

    best_tr_gam = (-1.0, 0.0, 0.0)
    for a in grid_a_gam:
        for b in grid_b:
            sc = {c: p["C"] + a * p["gamma"] * p["P_raw"] + b * p["E_raw"] for c, p in tr_packs.items()}
            avg = rank_pack_fast_avg(args.dataset, tr_packs, sc, tr_mask_ref)
            if avg > best_tr_gam[0]:
                best_tr_gam = (avg, a, b)

    # Train-selected scale for each visual source (with fixed E term as in Full)
    vis_names = list(next(iter(tr_packs.values()))["vis_tr"].keys())
    vis_rms_tr = {
        vn: rms_over_packs(tr_packs, lambda p, vn=vn: p["gamma"] * (1.0 - p["prox"]) * p["vis_tr"][vn])
        for vn in vis_names
    }
    vis_best_scale_tr = {}
    for vn in vis_names:
        best_s = (-1.0, 1.0)
        for mult in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]:
            sc = {
                c: p["C"] + mult * p["gamma"] * (1.0 - p["prox"]) * p["vis_tr"][vn] + alpha_e * p["prox"] * p["E_raw"]
                for c, p in tr_packs.items()
            }
            avg = rank_pack_fast_avg(args.dataset, tr_packs, sc, tr_mask_ref)
            if avg > best_s[0]:
                best_s = (avg, mult)
        vis_best_scale_tr[vn] = best_s[1]

    # Train-RMS and train-selected alpha for PACT variants
    pact_rms_tr = {
        "pact_q0_raw": rms_over_packs(tr_packs, lambda p: p["pact_q0"]),
        "pact_q0_gated": rms_over_packs(tr_packs, lambda p: p["prox"] * p["pact_q0"]),
        "pact_vr_raw": rms_over_packs(tr_packs, lambda p: p["pact_vr"]),
        "pact_vr_gated": rms_over_packs(tr_packs, lambda p: p["prox"] * p["pact_vr"]),
    }
    pact_best_a_tr = {}
    for pk, gated in [("pact_q0_raw", False), ("pact_q0_gated", True), ("pact_vr_raw", False), ("pact_vr_gated", True)]:
        base_k = "pact_q0" if "q0" in pk else "pact_vr"
        best_a = (-1.0, 0.0)
        for aval in [0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.35]:
            sc = {
                c: p["C"] + p["gamma"] * (1.0 - p["prox"]) * p["P_raw"] + aval * (p["prox"] * p[base_k] if gated else p[base_k])
                for c, p in tr_packs.items()
            }
            avg = rank_pack_fast_avg(args.dataset, tr_packs, sc, tr_mask_ref)
            if avg > best_a[0]:
                best_a = (avg, aval)
        pact_best_a_tr[pk] = best_a[1]

    # Build val counterfactual bases (deterministic seed=42)
    rng = np.random.default_rng(args.seed)
    n_q_val = len(bench.queries)
    shuf_perm = rng.permutation(n_q_val)
    # Ensure no fixed points if n_q_val > 1
    fixed_pts = np.where(shuf_perm == np.arange(n_q_val))[0]
    for fp in fixed_pts:
        shuf_perm[fp] = (fp + 1) % n_q_val
    b_shuf_all = q_pack["b_ft"][torch.tensor(shuf_perm, dtype=torch.long)]
    b_rand_all = build_random_matched_bases(q_pack["r_ft"], q_pack["q_c"].shape[1], max_rank, seed=args.seed)

    # Same-reference different-caption B(T') mapping
    ref_to_qidx = defaultdict(list)
    for qi, q in enumerate(bench.queries):
        ref_to_qidx[(q.category, q.reference)].append(qi)
    same_ref_perm = shuf_perm.copy()
    n_same_ref_available = 0
    for qi, q in enumerate(bench.queries):
        peers = [j for j in ref_to_qidx[(q.category, q.reference)] if j != qi]
        if peers:
            same_ref_perm[qi] = peers[int(rng.integers(0, len(peers)))]
            n_same_ref_available += 1
    b_sameref_all = q_pack["b_ft"][torch.tensor(same_ref_perm, dtype=torch.long)]

    circus_sets = load_circus_keys(args.circus_csv, args.dataset)
    fiq_unseen_keys, fiq_overlap_n = (fiq_unseen_val_keys(tr_bench, bench) if args.dataset == "fashioniq" else (None, 0))

    proto_list = active_protocols(bench.dataset, "both")
    protocol_results = {}

    for pname, mask_ref in proto_list:
        print(f"  [Protocol: {pname} | mask_ref={mask_ref}] Building canonical matrices...", flush=True)
        g_dict = bench.index_galleries if (bench.dataset == "fashioniq" and pname == "standard") else bench.galleries
        cat_packs = {}
        for cat in dict.fromkeys(q.category for q in bench.queries):
            q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
            names = g_dict[cat]
            u_pos = gal_union[cat]["pos"]
            take = torch.tensor([u_pos[n] for n in names], dtype=torch.long, device=device)
            g_rows = [store.row_of[n] for n in names]
            g_pos = {n: i for i, n in enumerate(names)}
            r_rows = [q_pack["ref_rows"][i] for i in q_idx]

            gv = gal_union[cat]["vec"][take].float()
            qb = gal_union[cat]["qb_bias"][take].float() if "qb_bias" in gal_union[cat] else None
            gz = store.zca_slice(g_rows, device).float()
            rz = store.zca_slice(r_rows, device).float()

            qv = q_pack["q_c"][q_idx].to(device).float()
            vr = q_pack["v_ref"][q_idx].to(device).float()
            q0 = q_pack["q_0"][q_idx].to(device).float()
            gm = q_pack["gamma"][q_idx].to(device).float()
            teos = q_pack["text_eos"][q_idx].to(device).float()

            self_m = (
                torch.as_tensor(r_rows, device=device).unsqueeze(1)
                == torch.as_tensor(g_rows, device=device).unsqueeze(0)
            )
            c_mat = qv @ gv.t()
            if qb is not None and args.qb_beta > 0.0:
                c_mat = c_mat - float(args.qb_beta) * qb.unsqueeze(0)
            prox = (vr @ gv.t()).clamp(0.0, 1.0)
            p_raw = (rz @ gz.t()).masked_fill(self_m, 0.0)
            perm_g = torch.tensor(rng.permutation(len(names)), dtype=torch.long, device=device)
            p_shuf = (rz @ gz[perm_g].t()).masked_fill(self_m, 0.0)
            p_const1 = torch.ones_like(p_raw).masked_fill(self_m, 0.0)

            b_real = q_pack["b_ft"][q_idx].to(device)
            b_shuf = b_shuf_all[q_idx].to(device)
            b_sref = b_sameref_all[q_idx].to(device)
            b_rand = b_rand_all[q_idx].to(device)

            d_real = project_edit_dir(qv, vr, b_real)
            d_shuf = project_edit_dir(qv, vr, b_shuf)
            d_sref = project_edit_dir(qv, vr, b_sref)
            d_rand = project_edit_dir(qv, vr, b_rand)
            d_noproj = F.normalize(qv - vr, dim=-1, eps=1e-6)
            d_eos = project_edit_dir(qv, vr, teos.unsqueeze(-1))

            e_raw, e_cdot, e_rbias = compute_edit_matrix(d_real, vr, gv, self_m)
            e_shuf, _, _ = compute_edit_matrix(d_shuf, vr, gv, self_m)
            e_sref, _, _ = compute_edit_matrix(d_sref, vr, gv, self_m)
            e_rand, _, _ = compute_edit_matrix(d_rand, vr, gv, self_m)
            e_noproj, _, _ = compute_edit_matrix(d_noproj, vr, gv, self_m)
            e_eos, _, _ = compute_edit_matrix(d_eos, vr, gv, self_m)
            e_tan = compute_tangent_edit_matrix(d_real, vr, gv, self_m)
            e_bt_cos = compute_bt_cosine_matrix(qv, vr, gv, b_real, self_m)
            e_pact_q0 = compute_pact_chord_matrix(F.normalize(qv - q0, dim=-1, eps=1e-6), vr, gv, self_m)
            e_pact_vr = compute_pact_chord_matrix(d_noproj, vr, gv, self_m)

            # Visual source variants
            vis_val = {}
            r_t_cpu = torch.tensor(r_rows, dtype=torch.long)
            g_t_cpu = torch.tensor(g_rows, dtype=torch.long)
            for v_prefix, v_dict in [("clip", vis_clip_val), ("dino", vis_dino_val), ("dinov2", vis_d2_val)]:
                if v_dict is None:
                    continue
                for v_mode, mat in v_dict.items():
                    vis_val[f"{v_prefix}_{v_mode}"] = (
                        mat[r_t_cpu].to(device) @ mat[g_t_cpu].to(device).t()
                    ).masked_fill(self_m, 0.0)
            vis_val["ft_clip_prox"] = prox.masked_fill(self_m, 0.0)

            src_pos = torch.tensor([g_pos[bench.queries[i].reference] for i in q_idx], dtype=torch.long, device=device)
            tgt_pos = torch.tensor([g_pos[bench.queries[i].target] for i in q_idx], dtype=torch.long, device=device)
            grp_pos = None
            if bench.dataset == "cirr":
                grp_pos = torch.tensor(
                    [[g_pos[m] for m in bench.queries[i].group] for i in q_idx],
                    dtype=torch.long, device=device,
                )

            cat_packs[cat] = {
                "queries": [bench.queries[i] for i in q_idx],
                "names": names,
                "pos": g_pos,
                "row_ar": torch.arange(len(q_idx), device=device),
                "src_pos": src_pos,
                "tgt_pos": tgt_pos,
                "grp_pos": grp_pos,
                "self_m": self_m,
                "C": c_mat,
                "prox": prox,
                "gamma": gm,
                "P_raw": p_raw,
                "P_shuf": p_shuf,
                "P_const1": p_const1,
                "E_raw": e_raw,
                "E_cdot": e_cdot,
                "E_rbias": e_rbias.expand_as(e_raw).masked_fill(self_m, 0.0),
                "E_shuf": e_shuf,
                "E_sref": e_sref,
                "E_rand": e_rand,
                "E_noproj": e_noproj,
                "E_eos": e_eos,
                "E_tan": e_tan,
                "E_bt_cos": e_bt_cos,
                "E_pact_q0": e_pact_q0,
                "E_pact_vr": e_pact_vr,
                "vis_val": vis_val,
            }

        def eval_fn(fn):
            sc = {c: fn(p) for c, p in cat_packs.items()}
            return rank_pack_exact(args.dataset, cat_packs, sc, mask_ref)

        # ---- 1) Canonical Components + Saved Official eval_v2 Parity Check ----
        m_C, ex_C = eval_fn(lambda p: p["C"])
        m_CP, ex_CP = eval_fn(lambda p: p["C"] + p["gamma"] * (1.0 - p["prox"]) * p["P_raw"])
        m_CE, ex_CE = eval_fn(lambda p: p["C"] + alpha_e * p["prox"] * p["E_raw"])
        m_Full, ex_Full = eval_fn(
            lambda p: p["C"] + p["gamma"] * (1.0 - p["prox"]) * p["P_raw"] + alpha_e * p["prox"] * p["E_raw"]
        )
        m_P_raw, _ = eval_fn(lambda p: p["C"] + p["gamma"] * p["P_raw"])
        m_E_raw, _ = eval_fn(lambda p: p["C"] + alpha_e * p["E_raw"])

        # Strict bit-exactness verification against full CPU rank_query on Full
        full_rank_diffs = 0
        for cat, pack in cat_packs.items():
            sc_f = (pack["C"] + pack["gamma"] * (1.0 - pack["prox"]) * pack["P_raw"] + alpha_e * pack["prox"] * pack["E_raw"]).cpu().numpy()
            for loc_i, q_obj in enumerate(pack["queries"]):
                ref_rec = rank_query(q_obj, pack["names"], sc_f[loc_i], pack["pos"], mask_reference=mask_ref)
                got_gr, got_sr = ex_Full["ranks_by_key"][q_obj.key]
                if int(ref_rec["global_rank"]) != got_gr or (args.dataset == "cirr" and int(ref_rec["subset_rank"]) != got_sr):
                    full_rank_diffs += 1
        if full_rank_diffs != 0:
            raise RuntimeError(f"Parity check failed: {full_rank_diffs} rank mismatches vs official rank_query!")

        # Check saved official eval_v2 metrics.json parity if present
        parity_vs_saved = {}
        for tag_name, got_m in [("ab_clip", m_C), ("ab_zca", m_CP), ("ab_edit", m_CE), ("best_qb", m_Full)]:
            mp = args.runs_root / args.dataset / run_name / "eval" / tag_name / "val" / "all" / "metrics.json"
            if mp.is_file():
                saved = json.loads(mp.read_text(encoding="utf-8"))["results"][pname]["metrics"]
                max_diff = max(abs(float(got_m[k]) - float(saved[k])) for k in saved if k in got_m)
                parity_vs_saved[tag_name] = round(max_diff, 6)

        decomp = {
            "C": metrics_compact(m_C, ex_C),
            "C_plus_P_gated": metrics_compact(m_CP, ex_CP),
            "C_plus_E_gated": metrics_compact(m_CE, ex_CE),
            "Full": metrics_compact(m_Full, ex_Full),
            "C_plus_P_raw": metrics_compact(m_P_raw),
            "C_plus_E_raw": metrics_compact(m_E_raw),
            "parity_vs_saved_eval_v2_max_abs_diff": parity_vs_saved,
            "verified_zero_rank_diff_vs_rank_query": True,
        }

        # ---- 2) True Single-Factor & Two-Sided Counterfactuals (Raw + Train-RMS-Matched) ----
        print(f"    [2/6] True single-factor & two-sided counterfactuals...", flush=True)
        cf_specs = {
            "Full": (
                lambda p: p["gamma"] * (1.0 - p["prox"]) * p["P_raw"],
                lambda p: alpha_e * p["prox"] * p["E_raw"],
                1.0, 1.0,
            ),
            "TRUE_INVERT_BOTH": (
                lambda p: p["gamma"] * p["prox"] * p["P_raw"],
                lambda p: alpha_e * (1.0 - p["prox"]) * p["E_raw"],
                rms_P_full_tr / rms_P_inv_tr, rms_E_full_tr / rms_E_inv_tr,
            ),
            "INVERT_P_ONLY": (
                lambda p: p["gamma"] * p["prox"] * p["P_raw"],
                lambda p: alpha_e * p["prox"] * p["E_raw"],
                rms_P_full_tr / rms_P_inv_tr, 1.0,
            ),
            "INVERT_E_ONLY": (
                lambda p: p["gamma"] * (1.0 - p["prox"]) * p["P_raw"],
                lambda p: alpha_e * (1.0 - p["prox"]) * p["E_raw"],
                1.0, rms_E_full_tr / rms_E_inv_tr,
            ),
            "BOTH_CONST_MEAN": (
                lambda p: p["gamma"] * (1.0 - p_bar_train) * p["P_raw"],
                lambda p: alpha_e * p_bar_train * p["E_raw"],
                rms_P_full_tr / rms_P_cmean_tr, rms_E_full_tr / rms_E_cmean_tr,
            ),
            "BOTH_CONST_UNIT": (
                lambda p: p["gamma"] * p["P_raw"],
                lambda p: alpha_e * p["E_raw"],
                rms_P_full_tr / rms_gP_raw_tr, rms_E_full_tr / (alpha_e * rms_E_raw_tr),
            ),
            "CONST_P_ONLY": (
                lambda p: p["gamma"] * (1.0 - p_bar_train) * p["P_raw"],
                lambda p: alpha_e * p["prox"] * p["E_raw"],
                rms_P_full_tr / rms_P_cmean_tr, 1.0,
            ),
            "CONST_E_ONLY": (
                lambda p: p["gamma"] * (1.0 - p["prox"]) * p["P_raw"],
                lambda p: alpha_e * p_bar_train * p["E_raw"],
                1.0, rms_E_full_tr / rms_E_cmean_tr,
            ),
            "OLD_1m_p4": (
                lambda p: p["gamma"] * (1.0 - p["prox"].pow(4.0)) * p["P_raw"],
                lambda p: alpha_e * p["prox"] * p["E_raw"],
                rms_P_full_tr / rms_P_p4_tr, 1.0,
            ),
            "DINO_SHUF": (
                lambda p: p["gamma"] * (1.0 - p["prox"]) * p["P_shuf"],
                lambda p: alpha_e * p["prox"] * p["E_raw"],
                1.0, 1.0,
            ),
            "DINO_CONST1": (
                lambda p: p["gamma"] * (1.0 - p["prox"]) * p["P_const1"],
                lambda p: alpha_e * p["prox"] * p["E_raw"],
                rms_P_full_tr / rms_over_packs(tr_packs, lambda p: p["gamma"] * (1.0 - p["prox"])),
                1.0,
            ),
        }
        counterfactuals_raw, counterfactuals_rms = {}, {}
        for cname, (fp, fe, sp_m, se_m) in cf_specs.items():
            mr, exr = eval_fn(lambda p, fp=fp, fe=fe: p["C"] + fp(p) + fe(p))
            counterfactuals_raw[cname] = metrics_compact(mr, exr)
            mm, exm = eval_fn(lambda p, fp=fp, fe=fe, sp_m=sp_m, se_m=se_m: p["C"] + sp_m * fp(p) + se_m * fe(p))
            counterfactuals_rms[cname] = {
                **metrics_compact(mm, exm),
                "scale_P": round(sp_m, 4), "scale_E": round(se_m, 4),
            }

        # Within-query permutation of p (5 repeats, mean +- std)
        perm_raw_avgs, perm_rms_avgs = [], []
        perm_raw_all, perm_rms_all = [], []
        for rep in range(args.perm_repeats):
            gen = torch.Generator(device=device).manual_seed(args.seed + 1000 + rep)
            p_perm_by_cat = {}
            for cat, p in cat_packs.items():
                n_q, n_g = p["prox"].shape
                rand_keys = torch.rand((n_q, n_g), generator=gen, device=device)
                idx = rand_keys.argsort(dim=1)
                p_perm_by_cat[cat] = p["prox"].gather(1, idx)
            sc_pr = {
                c: p["C"] + p["gamma"] * (1.0 - p_perm_by_cat[c]) * p["P_raw"] + alpha_e * p_perm_by_cat[c] * p["E_raw"]
                for c, p in cat_packs.items()
            }
            m_pr, _ = rank_pack_exact(args.dataset, cat_packs, sc_pr, mask_ref)
            perm_raw_all.append(m_pr)
            perm_raw_avgs.append(m_pr["Avg"])
            # Match RMS using train-split mean scaling (permuted p has identical marginal distribution,
            # scale P and E slightly to match Full's incremental RMS due to independence of p_perm from P/E).
            sp_perm = rms_P_full_tr / rms_P_cmean_tr
            se_perm = rms_E_full_tr / rms_E_cmean_tr
            sc_pm = {
                c: p["C"] + sp_perm * p["gamma"] * (1.0 - p_perm_by_cat[c]) * p["P_raw"]
                   + se_perm * alpha_e * p_perm_by_cat[c] * p["E_raw"]
                for c, p in cat_packs.items()
            }
            m_pm, _ = rank_pack_exact(args.dataset, cat_packs, sc_pm, mask_ref)
            perm_rms_all.append(m_pm)
            perm_rms_avgs.append(m_pm["Avg"])

        def _agg_perm(mlist):
            keys = list(mlist[0].keys())
            return {
                k: {
                    "mean": round(float(np.mean([m[k] for m in mlist])), 4),
                    "std": round(float(np.std([m[k] for m in mlist], ddof=1)) if len(mlist) > 1 else 0.0, 4),
                }
                for k in keys
            }

        counterfactuals_raw["PERM_p_IN_QUERY_5rep"] = _agg_perm(perm_raw_all)
        counterfactuals_rms["PERM_p_IN_QUERY_5rep"] = _agg_perm(perm_rms_all)

        # ---- 3) Strong Query-Shared Constant Fusion (Train-Selected + Equal-RMS + Post-Hoc Val Upper Bound) ----
        print(f"    [3/6] Strong query-shared constant fusion grid (train-selected + val upper bound)...", flush=True)
        _, a_tr_g, b_tr_g = best_tr_glob
        _, a_tr_gm, b_tr_gm = best_tr_gam
        m_tr_glob, ex_tr_glob = eval_fn(lambda p: p["C"] + a_tr_g * p["P_raw"] + b_tr_g * p["E_raw"])
        m_tr_gam, ex_tr_gam = eval_fn(lambda p: p["C"] + a_tr_gm * p["gamma"] * p["P_raw"] + b_tr_gm * p["E_raw"])

        # Equal-RMS direct constant counterparts (exact same train RMS for P and E as Full!)
        a_eq_g = rms_P_full_tr / rms_P_raw_tr
        b_eq_g = rms_E_full_tr / rms_E_raw_tr
        a_eq_gm = rms_P_full_tr / rms_gP_raw_tr
        m_eq_glob, ex_eq_glob = eval_fn(lambda p: p["C"] + a_eq_g * p["P_raw"] + b_eq_g * p["E_raw"])
        m_eq_gam, ex_eq_gam = eval_fn(lambda p: p["C"] + a_eq_gm * p["gamma"] * p["P_raw"] + b_eq_g * p["E_raw"])

        # Post-hoc Val-Best Upper Bound over full grid (fast GPU scan -> exact rank_query on top-5!)
        cand_glob = []
        for a in grid_a_glob:
            for b in grid_b:
                sc = {c: p["C"] + a * p["P_raw"] + b * p["E_raw"] for c, p in cat_packs.items()}
                cand_glob.append((rank_pack_fast_avg(args.dataset, cat_packs, sc, mask_ref), a, b))
        cand_glob.sort(reverse=True)
        best_val_glob = (-1.0, 0.0, 0.0, None, None)
        for _, a, b in cand_glob[:5]:
            m, ex = eval_fn(lambda p, a=a, b=b: p["C"] + a * p["P_raw"] + b * p["E_raw"])
            if m["Avg"] > best_val_glob[0]:
                best_val_glob = (m["Avg"], a, b, m, ex)

        cand_gam = []
        for a in grid_a_gam:
            for b in grid_b:
                sc = {c: p["C"] + a * p["gamma"] * p["P_raw"] + b * p["E_raw"] for c, p in cat_packs.items()}
                cand_gam.append((rank_pack_fast_avg(args.dataset, cat_packs, sc, mask_ref), a, b))
        cand_gam.sort(reverse=True)
        best_val_gam = (-1.0, 0.0, 0.0, None, None)
        for _, a, b in cand_gam[:5]:
            m, ex = eval_fn(lambda p, a=a, b=b: p["C"] + a * p["gamma"] * p["P_raw"] + b * p["E_raw"])
            if m["Avg"] > best_val_gam[0]:
                best_val_gam = (m["Avg"], a, b, m, ex)

        const_fusion = {
            "train_selected_global_aP_bE": {
                "a": a_tr_g, "b": b_tr_g, "metrics": metrics_compact(m_tr_glob, ex_tr_glob),
            },
            "train_selected_qgate_agammaP_bE": {
                "a": a_tr_gm, "b": b_tr_gm, "metrics": metrics_compact(m_tr_gam, ex_tr_gam),
            },
            "equal_rms_global_aP_bE": {
                "a": round(a_eq_g, 5), "b": round(b_eq_g, 5), "metrics": metrics_compact(m_eq_glob, ex_eq_glob),
            },
            "equal_rms_qgate_agammaP_bE": {
                "a": round(a_eq_gm, 5), "b": round(b_eq_g, 5), "metrics": metrics_compact(m_eq_gam, ex_eq_gam),
            },
            "posthoc_val_upper_global_aP_bE": {
                "a": best_val_glob[1], "b": best_val_glob[2],
                "metrics": metrics_compact(best_val_glob[3], best_val_glob[4]),
            },
            "posthoc_val_upper_qgate_agammaP_bE": {
                "a": best_val_gam[1], "b": best_val_gam[2],
                "metrics": metrics_compact(best_val_gam[3], best_val_gam[4]),
            },
        }

        # ---- 4) Exact 1D Lambda-Oracle + Clustered Paired Bootstrap 95% CIs ----
        print(f"    [4/6] Exact 1D lambda-oracle scan & clustered bootstrap (B={args.bootstrap_n})...", flush=True)
        A_raw = {c: p["C"] + p["gamma"] * p["P_raw"] for c, p in cat_packs.items()}
        B_raw = {c: p["C"] + alpha_e * p["E_raw"] for c, p in cat_packs.items()}
        oracle_raw = exact_1d_lambda_oracle(args.dataset, cat_packs, A_raw, B_raw, ex_Full["ranks_by_key"], mask_ref)

        A_eq = {c: p["C"] + a_eq_gm * p["gamma"] * p["P_raw"] for c, p in cat_packs.items()}
        B_eq = {c: p["C"] + b_eq_g * p["E_raw"] for c, p in cat_packs.items()}
        oracle_eq = exact_1d_lambda_oracle(args.dataset, cat_packs, A_eq, B_eq, ex_Full["ranks_by_key"], mask_ref)

        # Pick strongest train-selected constant fusion for paired bootstrap
        ex_best_tr_const = ex_tr_gam if m_tr_gam["Avg"] >= m_tr_glob["Avg"] else ex_tr_glob
        ex_best_val_const = best_val_gam[4] if best_val_gam[0] >= best_val_glob[0] else best_val_glob[4]
        paired_ci = {
            "Full_vs_C": compute_paired_stats_and_ci(
                args.dataset, bench.queries, ex_C["ranks_by_key"], ex_Full["ranks_by_key"], args.bootstrap_n, args.seed
            ),
            "CP_vs_C": compute_paired_stats_and_ci(
                args.dataset, bench.queries, ex_C["ranks_by_key"], ex_CP["ranks_by_key"], args.bootstrap_n, args.seed
            ),
            "CE_vs_C": compute_paired_stats_and_ci(
                args.dataset, bench.queries, ex_C["ranks_by_key"], ex_CE["ranks_by_key"], args.bootstrap_n, args.seed
            ),
            "Full_vs_BestConstTrain": compute_paired_stats_and_ci(
                args.dataset, bench.queries, ex_best_tr_const["ranks_by_key"], ex_Full["ranks_by_key"],
                args.bootstrap_n, args.seed
            ),
            "Full_vs_EqualRMSQGate": compute_paired_stats_and_ci(
                args.dataset, bench.queries, ex_eq_gam["ranks_by_key"], ex_Full["ranks_by_key"],
                args.bootstrap_n, args.seed
            ),
            "Full_vs_BestConstValUpper": compute_paired_stats_and_ci(
                args.dataset, bench.queries, ex_best_val_const["ranks_by_key"], ex_Full["ranks_by_key"],
                args.bootstrap_n, args.seed
            ),
        }

        # ---- 5) Visual Evidence Source Comparison ("Why ZCA-DINO?") ----
        print(f"    [5/6] Visual source swap (CLIP vs Raw/Centered/ZCA DINOv3 vs DINOv2)...", flush=True)
        visual_sources = {}
        for vn in vis_names:
            m_fix, ex_fix = eval_fn(
                lambda p, vn=vn: p["C"] + p["gamma"] * (1.0 - p["prox"]) * p["vis_val"][vn] + alpha_e * p["prox"] * p["E_raw"]
            )
            s_rms = rms_P_full_tr / max(1e-8, vis_rms_tr[vn])
            m_rms, ex_rms = eval_fn(
                lambda p, vn=vn, s_rms=s_rms: p["C"] + s_rms * p["gamma"] * (1.0 - p["prox"]) * p["vis_val"][vn] + alpha_e * p["prox"] * p["E_raw"]
            )
            s_tr = vis_best_scale_tr[vn]
            m_trs, ex_trs = eval_fn(
                lambda p, vn=vn, s_tr=s_tr: p["C"] + s_tr * p["gamma"] * (1.0 - p["prox"]) * p["vis_val"][vn] + alpha_e * p["prox"] * p["E_raw"]
            )
            visual_sources[vn] = {
                "fixed_gate": metrics_compact(m_fix, ex_fix),
                "train_rms_matched": {"scale": round(s_rms, 4), **metrics_compact(m_rms, ex_rms)},
                "train_selected_scale": {"scale": s_tr, **metrics_compact(m_trs, ex_trs)},
            }

        # ---- 6) Subspace / Direction Comparison + PACT Chord + Delta(alpha*p*E) Decomposition ----
        print(f"    [6/6] Direction / subspace / PACT ablations & Delta(alpha*p*E) decomposition...", flush=True)
        dir_specs = {
            "True_B_T": lambda p: alpha_e * p["prox"] * p["E_raw"],
            "No_proj_q_minus_r": lambda p: alpha_e * p["prox"] * p["E_noproj"],
            "EOS_only_rank1": lambda p: alpha_e * p["prox"] * p["E_eos"],
            "Shuffled_B_global": lambda p: alpha_e * p["prox"] * p["E_shuf"],
            "SameRef_DiffCap_B": lambda p: alpha_e * p["prox"] * p["E_sref"],
            "Random_matched_rank_B": lambda p: alpha_e * p["prox"] * p["E_rand"],
            "Only_ref_bias": lambda p: alpha_e * p["prox"] * p["E_rbias"],
            "Only_cand_dot": lambda p: alpha_e * p["prox"] * p["E_cdot"],
            "Tangent_projected_B": lambda p: alpha_e * p["prox"] * p["E_tan"],
            "B_T_cosine_gated_a025": lambda p: alpha_e * p["prox"] * p["E_bt_cos"],
            "B_T_cosine_raw_a025": lambda p: alpha_e * p["E_bt_cos"],
            "PACT_exact_q0_raw_a025": lambda p: alpha_e * p["E_pact_q0"],
            "PACT_exact_q0_raw_rms": lambda p: (rms_E_full_tr / pact_rms_tr["pact_q0_raw"]) * p["E_pact_q0"],
            "PACT_exact_q0_raw_trsel": lambda p: pact_best_a_tr["pact_q0_raw"] * p["E_pact_q0"],
            "PACT_exact_q0_gated_a025": lambda p: alpha_e * p["prox"] * p["E_pact_q0"],
            "PACT_exact_q0_gated_rms": lambda p: (rms_E_full_tr / pact_rms_tr["pact_q0_gated"]) * p["prox"] * p["E_pact_q0"],
            "PACT_exact_q0_gated_trsel": lambda p: pact_best_a_tr["pact_q0_gated"] * p["prox"] * p["E_pact_q0"],
            "PACT_adapted_vr_raw_a025": lambda p: alpha_e * p["E_pact_vr"],
            "PACT_adapted_vr_raw_rms": lambda p: (rms_E_full_tr / pact_rms_tr["pact_vr_raw"]) * p["E_pact_vr"],
            "PACT_adapted_vr_raw_trsel": lambda p: pact_best_a_tr["pact_vr_raw"] * p["E_pact_vr"],
            "PACT_adapted_vr_gated_a025": lambda p: alpha_e * p["prox"] * p["E_pact_vr"],
            "PACT_adapted_vr_gated_rms": lambda p: (rms_E_full_tr / pact_rms_tr["pact_vr_gated"]) * p["prox"] * p["E_pact_vr"],
            "PACT_adapted_vr_gated_trsel": lambda p: pact_best_a_tr["pact_vr_gated"] * p["prox"] * p["E_pact_vr"],
        }
        direction_ablation = {"same_ref_diff_cap_coverage_pct": round(100.0 * n_same_ref_available / n_q_val, 2)}
        for dname, dfn in dir_specs.items():
            # With P kept fixed as in Full
            mf, exf = eval_fn(lambda p, dfn=dfn: p["C"] + p["gamma"] * (1.0 - p["prox"]) * p["P_raw"] + dfn(p))
            # Also on bare C (no P) for pure direction isolation on main subspace variants
            mc, _ = eval_fn(lambda p, dfn=dfn: p["C"] + dfn(p))
            direction_ablation[dname] = {
                "with_P": metrics_compact(mf, exf),
                "on_C_only": metrics_compact(mc),
            }

        # Algebraic Delta(alpha * p * E) decomposition: real B(T) vs shuffled B(T')
        cp_scores = {c: p["C"] + p["gamma"] * (1.0 - p["prox"]) * p["P_raw"] for c, p in cat_packs.items()}
        full_scores = {c: cp_scores[c] + alpha_e * p["prox"] * p["E_raw"] for c, p in cat_packs.items()}
        shuf_scores = {c: cp_scores[c] + alpha_e * p["prox"] * p["E_shuf"] for c, p in cat_packs.items()}
        c_scores = {c: p["C"] for c, p in cat_packs.items()}
        prox_map = {c: p["prox"] for c, p in cat_packs.items()}
        edit_map = {c: p["E_raw"] for c, p in cat_packs.items()}
        eshuf_map = {c: p["E_shuf"] for c, p in cat_packs.items()}

        delta_decomp = {
            "real_B_T_vs_CP": decompose_edit_flips(
                args.dataset, cat_packs, cp_scores, full_scores, prox_map, edit_map, alpha_e, mask_ref
            ),
            "shuf_B_T_vs_CP": decompose_edit_flips(
                args.dataset, cat_packs, cp_scores, shuf_scores, prox_map, eshuf_map, alpha_e, mask_ref
            ),
        }

        bound_and_bins = compute_bound_and_regime_bins(
            args.dataset, cat_packs, c_scores, full_scores, prox_map, edit_map,
            ex_C["ranks_by_key"], ex_Full["ranks_by_key"], mask_ref, alpha_e,
        )

        # ---- 7) CIRCUS Human-Verified Subset & FIQ Unseen-Pair Subset & FIQ 2x2 Mask Cross ----
        extra_subsets = {}
        if circus_sets is not None:
            extra_subsets["circus_human_verified"] = {}
            for sname, skeys in circus_sets.items():
                extra_subsets["circus_human_verified"][sname] = {
                    "C": eval_subset_from_records(args.dataset, ex_C["records"], skeys),
                    "C_plus_P": eval_subset_from_records(args.dataset, ex_CP["records"], skeys),
                    "C_plus_E": eval_subset_from_records(args.dataset, ex_CE["records"], skeys),
                    "BestConstTrain": eval_subset_from_records(args.dataset, ex_best_tr_const["records"], skeys),
                    "EqualRMSQGate": eval_subset_from_records(args.dataset, ex_eq_gam["records"], skeys),
                    "Full": eval_subset_from_records(args.dataset, ex_Full["records"], skeys),
                }
        if fiq_unseen_keys is not None:
            extra_subsets["fiq_zero_train_overlap"] = {
                "overlap_queries_removed": fiq_overlap_n,
                "C": eval_subset_from_records(args.dataset, ex_C["records"], fiq_unseen_keys),
                "C_plus_P": eval_subset_from_records(args.dataset, ex_CP["records"], fiq_unseen_keys),
                "C_plus_E": eval_subset_from_records(args.dataset, ex_CE["records"], fiq_unseen_keys),
                "BestConstTrain": eval_subset_from_records(args.dataset, ex_best_tr_const["records"], fiq_unseen_keys),
                "Full": eval_subset_from_records(args.dataset, ex_Full["records"], fiq_unseen_keys),
            }
            # Opposite mask_ref check for FIQ 2x2 gallery x mask cross
            alt_mask = not mask_ref
            m_alt_C, _ = rank_pack_exact(args.dataset, cat_packs, c_scores, alt_mask)
            m_alt_CP, _ = rank_pack_exact(args.dataset, cat_packs, cp_scores, alt_mask)
            m_alt_CE, _ = rank_pack_exact(
                args.dataset, cat_packs, {c: p["C"] + alpha_e * p["prox"] * p["E_raw"] for c, p in cat_packs.items()}, alt_mask
            )
            m_alt_Full, _ = rank_pack_exact(args.dataset, cat_packs, full_scores, alt_mask)
            extra_subsets[f"fiq_alt_mask_ref_{int(alt_mask)}"] = {
                "C": metrics_compact(m_alt_C),
                "C_plus_P": metrics_compact(m_alt_CP),
                "C_plus_E": metrics_compact(m_alt_CE),
                "Full": metrics_compact(m_alt_Full),
            }

        protocol_results[pname] = {
            "mask_ref": mask_ref,
            "decomp": decomp,
            "counterfactuals_raw": counterfactuals_raw,
            "counterfactuals_train_rms_matched": counterfactuals_rms,
            "constant_fusion": const_fusion,
            "oracle_1d_raw_endpoints": oracle_raw,
            "oracle_1d_equal_rms_endpoints": oracle_eq,
            "paired_hits_and_clustered_ci95": paired_ci,
            "visual_sources": visual_sources,
            "direction_and_pact": direction_ablation,
            "delta_alpha_p_E_decomposition": delta_decomp,
            "cauchy_schwarz_and_regime_bins": bound_and_bins,
            "extra_subsets": extra_subsets,
        }

    latency = (
        benchmark_latency_and_storage(model, bench, store, gal_union, device, args.batch_size, alpha_e, max_rank)
        if run_latency else None
    )

    elapsed = round(time.perf_counter() - t0, 1)
    payload = {
        "dataset": args.dataset,
        "run": run_name,
        "checkpoint": str(ckpt),
        "epoch": meta.get("epoch"),
        "seed": meta.get("seed"),
        "use_dict": use_dict,
        "ssl_field": ssl_field,
        "zca_eps": zca_eps,
        "twin_anneal_k": anneal_k,
        "edit_alpha": alpha_e,
        "edit_rank": max_rank,
        "qb_beta": args.qb_beta,
        "train_cal_stats": {
            "p_bar_train": round(p_bar_train, 5),
            "rms_P_full_tr": round(rms_P_full_tr, 5),
            "rms_E_full_tr": round(rms_E_full_tr, 5),
            "best_tr_glob": {"a": best_tr_glob[1], "b": best_tr_glob[2], "tr_Avg": round(best_tr_glob[0], 4)},
            "best_tr_gam": {"a": best_tr_gam[1], "b": best_tr_gam[2], "tr_Avg": round(best_tr_gam[0], 4)},
        },
        "latency_and_storage": latency,
        "elapsed_sec": elapsed,
        "results": protocol_results,
    }
    write_json(out_json, payload)
    print(f"  Saved -> {out_json} ({elapsed}s)", flush=True)
    return payload


def aggregate_runs(args, payloads):
    """Compute clean mean +- std across seeds for every key table and write summary_3seed.json."""
    protos = list(payloads[0]["results"].keys())
    summary = {"dataset": args.dataset, "runs": [p["run"] for p in payloads], "protocols": {}}

    def _agg_vals(vals):
        arr = np.array(vals, dtype=np.float64)
        return {
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
            "values": [round(float(v), 4) for v in arr],
        }

    for pname in protos:
        pr_list = [p["results"][pname] for p in payloads]

        # 1) Decomp
        decomp_agg = {}
        for k in ("C", "C_plus_P_gated", "C_plus_E_gated", "Full", "C_plus_P_raw", "C_plus_E_raw"):
            decomp_agg[k] = _agg_vals([r["decomp"][k]["Avg"] for r in pr_list])

        # 2) Strong constant fusion vs Full
        cf_agg = {}
        for k in (
            "train_selected_global_aP_bE", "train_selected_qgate_agammaP_bE",
            "equal_rms_global_aP_bE", "equal_rms_qgate_agammaP_bE",
            "posthoc_val_upper_global_aP_bE", "posthoc_val_upper_qgate_agammaP_bE",
        ):
            cf_agg[k] = {
                "Avg": _agg_vals([r["constant_fusion"][k]["metrics"]["Avg"] for r in pr_list]),
                "Full_minus_const": _agg_vals([
                    r["decomp"]["Full"]["Avg"] - r["constant_fusion"][k]["metrics"]["Avg"] for r in pr_list
                ]),
            }

        # 3) Counterfactuals (raw & rms-matched)
        ctrl_raw_agg, ctrl_rms_agg = {}, {}
        for k in pr_list[0]["counterfactuals_raw"]:
            if k == "PERM_p_IN_QUERY_5rep":
                ctrl_raw_agg[k] = _agg_vals([r["counterfactuals_raw"][k]["Avg"]["mean"] for r in pr_list])
                ctrl_rms_agg[k] = _agg_vals([r["counterfactuals_train_rms_matched"][k]["Avg"]["mean"] for r in pr_list])
            else:
                ctrl_raw_agg[k] = _agg_vals([r["counterfactuals_raw"][k]["Avg"] for r in pr_list])
                ctrl_rms_agg[k] = _agg_vals([r["counterfactuals_train_rms_matched"][k]["Avg"] for r in pr_list])

        # 4) Visual sources
        vis_agg = {}
        for vn in pr_list[0]["visual_sources"]:
            vis_agg[vn] = {
                "fixed_gate": _agg_vals([r["visual_sources"][vn]["fixed_gate"]["Avg"] for r in pr_list]),
                "train_rms_matched": _agg_vals([r["visual_sources"][vn]["train_rms_matched"]["Avg"] for r in pr_list]),
                "train_selected_scale": _agg_vals([r["visual_sources"][vn]["train_selected_scale"]["Avg"] for r in pr_list]),
            }

        # 5) Direction & PACT
        dir_agg = {}
        for dn in pr_list[0]["direction_and_pact"]:
            if dn == "same_ref_diff_cap_coverage_pct":
                continue
            dir_agg[dn] = {
                "with_P": _agg_vals([r["direction_and_pact"][dn]["with_P"]["Avg"] for r in pr_list]),
                "on_C_only": _agg_vals([r["direction_and_pact"][dn]["on_C_only"]["Avg"] for r in pr_list]),
            }

        # 6) 1D Lambda-Oracle Full-only wins
        ora_agg = {}
        for mkey in pr_list[0]["oracle_1d_raw_endpoints"]["per_query_counts"]:
            ora_agg[mkey] = {
                "full_only_wins": _agg_vals([
                    r["oracle_1d_raw_endpoints"]["per_query_counts"][mkey]["full_only"] for r in pr_list
                ]),
                "oracle_only_wins": _agg_vals([
                    r["oracle_1d_raw_endpoints"]["per_query_counts"][mkey]["oracle_only"] for r in pr_list
                ]),
            }

        # 7) Paired Full - C and Full - BestConstTrain across seeds
        paired_agg = {}
        for comp_name in ("Full_vs_C", "Full_vs_BestConstTrain", "Full_vs_EqualRMSQGate", "Full_vs_BestConstValUpper"):
            paired_agg[comp_name] = {
                "Avg_delta": _agg_vals([
                    r["paired_hits_and_clustered_ci95"][comp_name]["clustered_bootstrap_ci95"]["Avg"]["mean"]
                    for r in pr_list
                ]),
                "per_seed_ci95": [
                    r["paired_hits_and_clustered_ci95"][comp_name]["clustered_bootstrap_ci95"]["Avg"]
                    for r in pr_list
                ],
            }

        summary["protocols"][pname] = {
            "decomp_Avg": decomp_agg,
            "constant_fusion_vs_Full": cf_agg,
            "counterfactuals_raw_Avg": ctrl_raw_agg,
            "counterfactuals_rms_Avg": ctrl_rms_agg,
            "visual_sources_Avg": vis_agg,
            "direction_and_pact_Avg": dir_agg,
            "oracle_1d_raw_counts": ora_agg,
            "paired_deltas": paired_agg,
        }

    out_path = args.output_root / args.dataset / "summary_3seed.json"
    write_json(out_path, summary)
    print(f"\nSaved 3-seed summary -> {out_path}", flush=True)
    return summary


def main():
    args = parse_args()
    payloads = []
    for i, run_name in enumerate(args.runs):
        payloads.append(audit_single_run(args, run_name, run_latency=(i == 0)))
    summary = aggregate_runs(args, payloads)

    print(f"\n================ {args.dataset.upper()} 3-SEED RIGOROUS SUMMARY ================", flush=True)
    for pname, ps in summary["protocols"].items():
        print(f"\n--- Protocol: {pname} ---")
        print("  [Decomp Avg]", {k: f"{v['mean']:.2f}±{v['std']:.2f}" for k, v in ps["decomp_Avg"].items()})
        print("  [Const Fusion vs Full]")
        for k, v in ps["constant_fusion_vs_Full"].items():
            print(f"    {k:36s}: Avg={v['Avg']['mean']:.2f}±{v['Avg']['std']:.2f} | Full-Const={v['Full_minus_const']['mean']:+.3f}±{v['Full_minus_const']['std']:.3f}")
        print("  [Counterfactuals RMS-Matched Avg]")
        for k, v in ps["counterfactuals_rms_Avg"].items():
            print(f"    {k:24s}: {v['mean']:.2f}±{v['std']:.2f}")
        print("  [Visual Sources (Fixed / RMS / TrainSel)]")
        for k, v in ps["visual_sources_Avg"].items():
            print(f"    {k:18s}: fix={v['fixed_gate']['mean']:.2f} | rms={v['train_rms_matched']['mean']:.2f} | tr={v['train_selected_scale']['mean']:.2f}")
        print("  [1D Lambda-Oracle Raw Endpoints (Full-only vs Oracle-only wins)]")
        for k, v in ps["oracle_1d_raw_counts"].items():
            print(f"    {k:15s}: Full-only={v['full_only_wins']['mean']:.1f}±{v['full_only_wins']['std']:.1f} | Oracle-only={v['oracle_only_wins']['mean']:.1f}±{v['oracle_only_wins']['std']:.1f}")


if __name__ == "__main__":
    main()
