"""Unified Diagnostic Probe: Same-Query Conflict Upper Bounds + Frozen DINOv3 Multi-Space Audit.

Zero-training, zero-re-extraction diagnostic on existing trained V3.1 checkpoints
(`cirr-v31-final` and `fiq-v31-final`) using assets already on disk (`global`, `raw`, `value`).

Part 1 — Same-Query Dual-Constraint Conflict & Reachable Upper Bounds (2026-12-18 Review §5.1):
  Compares three exact score matrices under identical preprocessing & QB-Norm:
    - C   : Pure CLIP + static train QB-Norm (beta=0.50)
    - S_P : Official V3.1 (C + gamma * (1 - prox^4) * W_perp)
    - S_E : V5c H2_full_ortho_CLIP_REAL (C + 0.20 * exec_dot + gamma * (1 - prox^4) * P_perp(T))
  Computes:
    (1) Fixed blends lambda in {0, 0.25, 0.50, 0.75, 1.0}
    (2) Exact per-query optimal lambda* in [0, 1] via sign-change event sweep (+ fallback to C)
    (3) Per-competitor conflict diagnosis (how many competitors beat target at BOTH endpoints vs
        require opposite lambda directions on the same query)
    (4) Per-candidate optimistic interpolation upper bound (both raw and row-centered deltas)

Part 2 — Frozen DINOv3 Multi-Space Audit (5 Representation Spaces + Strict Causal Controls):
  Uses already-cached `cls`, `dpatch_mid` (L18, 441x1024), `dpatch_last` (L24, 441x1024), and
  `cvalue` (256x1024):
    - Space 1: [CLS] raw / train-ZCA / W_perp
    - Space 2: Middle layer L18 (`dpatch_mid`) vs Last layer L24 (`dpatch_last`) pooled & patch
    - Space 3: INSID3 positional-subspace debiasing (I - B B^T) via synthetic-noise SVD (B_noise)
               AND train coordinate-mean SVD (B_train), strictly vs equal-rank random basis (B_rand)
    - Space 4: Full 21x21 (441-patch) correspondence & TRAIL Preservation-vs-Drift distribution
               (top-q preserved patches vs bottom-q locked-clone penalty) on Top-64 U CIRR-subset
    - Space 5: Talk2DINO-style train-fitted patch ridge map (CLIP -> debiased DINOv3 patch space)
               for text-guided preserve/edit weighting, strictly vs Uniform / Reversed / Shuffled
  Every visual branch is audited against matched-RMS Constant replacement, Random orthogonal basis,
  and Matched-bin Shuffled controls (preventing gate/offset artifacts).

Outputs strictly to `../CIR_data/analysis/probe_conflict_and_dino_spaces/<dataset>/`.

Examples (run from CIR_code/):
  python probes/probe_conflict_and_dino_spaces.py --dataset cirr --run cirr-v31-final --clean
  python probes/probe_conflict_and_dino_spaces.py --dataset fashioniq --run fiq-v31-final --clean
"""

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import assets
from backbone import DinoTower
from data import load_split
from data_v2 import OnlineImageRowDataset, V2SplitStore
from eval_v2 import active_protocols, compute_train_qb_biases, encode_unique_gallery, load_v2_checkpoint
from metrics import rank_query, summarize
from model_v2 import orthogonal_complement_cosine
from runtime import write_json
from spec import CLIP_GRID, DINO_GRID, DINO_RESOLUTION


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=["cirr", "fashioniq"])
    p.add_argument("--run", required=True)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-rank", type=int, default=8, help="Orthonormal rank for instruction subspace B(T).")
    p.add_argument("--pos-rank", type=int, default=16, help="Rank r for INSID3 positional bias subspace B.")
    p.add_argument("--topm", type=int, default=64, help="Candidate shortlist size (+ CIRR group) for 441-patch space.")
    p.add_argument("--train-fit-n", type=int, default=2048, help="Train images used for ZCA / B_train / Talk2DINO ridge.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    p.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    p.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis/probe_conflict_and_dino_spaces"))
    p.add_argument("--clip-path", type=Path, default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    p.add_argument("--dino-path", type=Path, default=Path("../CIR_data/pretrained/dinov3-vitl16-pretrain-lvd1689m"))
    p.add_argument("--clean", action="store_true")
    return p.parse_args()


# --------------------------------------------------------------------------- Token Subspace B(T)
def build_token_subspace_batch(word_vecs, mask, eos_vecs, max_rank=8):
    """Build padded orthonormal basis B [B, D, max_rank] and effective rank [B] per caption."""
    bsz, _, dim = word_vecs.shape
    bases = torch.zeros((bsz, dim, max_rank), dtype=torch.float32)
    ranks = torch.zeros((bsz,), dtype=torch.long)
    w_cpu = word_vecs.float().cpu()
    m_cpu = mask.bool().cpu()
    e_cpu = eos_vecs.float().cpu()
    for i in range(bsz):
        valid_len = int(m_cpu[i].sum().item())
        if valid_len > 2:
            toks = torch.cat([w_cpu[i, 1:valid_len - 1], e_cpu[i:i + 1]], dim=0)
        else:
            toks = e_cpu[i:i + 1]
        u, s, _ = torch.linalg.svd(toks.t(), full_matrices=False)
        keep = int((s > 1e-4 * s[0]).sum().item())
        r = max(1, min(max_rank, keep))
        bases[i, :, :r] = u[:, :r]
        ranks[i] = r
    return bases, ranks


@torch.inference_mode()
def encode_queries_full(model, store, queries, device, batch_size, num_workers, image_paths, max_rank):
    """Encode queries once, returning q_c, v_ref, gamma, text_eos, content-word tokens, and B(T)."""
    ref_rows = [store.row_of[q.reference] for q in queries]
    ds = OnlineImageRowDataset(store, image_paths, ref_rows)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    q_l, vr_l, gm_l, b_l, r_l, eos_l = [], [], [], [], [], []
    # Store compact per-query content-word lists (variable length) for Talk2DINO patch alignment.
    word_lists = []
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
            gam = model.hub_scorer.gamma(teos)
        b_ft, r_ft = build_token_subspace_batch(tw, tm, teos, max_rank=max_rank)
        tw_cpu = F.normalize(tw.float(), dim=-1).cpu()
        tm_cpu = tm.bool().cpu()
        teos_cpu = F.normalize(teos.float(), dim=-1).cpu()
        for i in range(bs):
            vl = int(tm_cpu[i].sum().item())
            if vl > 2:
                word_lists.append(tw_cpu[i, 1:vl - 1].half())
            else:
                word_lists.append(teos_cpu[i:i + 1].half())
        q_l.append(F.normalize(q_c.float(), dim=-1).cpu())
        vr_l.append(F.normalize(v_ref.float(), dim=-1).cpu())
        gm_l.append(gam.float().cpu())
        eos_l.append(teos_cpu)
        b_l.append(b_ft)
        r_l.append(r_ft)
    return {
        "q_c": torch.cat(q_l, dim=0),
        "v_ref": torch.cat(vr_l, dim=0),
        "gamma": torch.cat(gm_l, dim=0),
        "text_eos": torch.cat(eos_l, dim=0),
        "word_lists": word_lists,
        "b_ft": torch.cat(b_l, dim=0),
        "r_ft": torch.cat(r_l, dim=0),
        "ref_rows": ref_rows,
    }


@torch.inference_mode()
def compute_h2_ortho_components(qv, vr, gv, b_basis, self_mask, chunk=256):
    """Exact O(r) computation of V5c H2 components (exec_dot and P_perp(T) preservation)."""
    n_q, n_g = qv.shape[0], gv.shape[0]
    device = qv.device
    exec_dot = torch.empty((n_q, n_g), device=device, dtype=torch.float32)
    pres_perp = torch.empty((n_q, n_g), device=device, dtype=torch.float32)
    full_rg = vr @ gv.t()
    eps = 1e-6
    for s in range(0, n_q, chunk):
        e = min(s + chunk, n_q)
        b = b_basis[s:e].to(device)
        q_p = torch.einsum("cd,cdr->cr", qv[s:e], b)
        r_p = torch.einsum("cd,cdr->cr", vr[s:e], b)
        g_p = torch.einsum("gd,cdr->cgr", gv, b)
        dq = q_p - r_p
        dg = g_p - r_p.unsqueeze(1)
        dq_n = F.normalize(dq, dim=-1, eps=eps)
        exec_dot[s:e] = torch.einsum("cr,cgr->cg", dq_n, dg)
        par_rg = torch.einsum("cr,cgr->cg", r_p, g_p)
        r_perp_sq = (1.0 - r_p.square().sum(dim=-1)).clamp_min(eps)
        g_perp_sq = (1.0 - g_p.square().sum(dim=-1)).clamp_min(eps)
        pres_perp[s:e] = ((full_rg[s:e] - par_rg) / (r_perp_sq.sqrt().unsqueeze(1) * g_perp_sq.sqrt())).clamp(-1.0, 1.0)
    return exec_dot.masked_fill(self_mask, 0.0), pres_perp.masked_fill(self_mask, 0.0)


# --------------------------------------------------------------------------- Evaluation Helpers
def eval_score_dict(bench, cat_packs, score_fn, mask_ref):
    """Exact metrics matching official rank_query & summarize, vectorized on GPU (~1000x faster)."""
    is_cirr = (bench.dataset == "cirr")
    all_gr = []
    all_sr = []
    cat_metrics = {}
    for cat, pack in cat_packs.items():
        sc = score_fn(pack).detach().float()
        if mask_ref:
            sc = sc.clone()
            sc[pack["row_ar"], pack["src_pos"]] = -1e10
        y_pos = pack["tgt_pos"]
        sy = sc[pack["row_ar"], y_pos].unsqueeze(1)
        col_ar = pack["col_ar"]
        beat = (sc > sy) | ((sc == sy) & (col_ar < y_pos.unsqueeze(1)))
        if mask_ref:
            beat[pack["row_ar"], pack["src_pos"]] = False
        gr = (1 + beat.sum(dim=1)).cpu().numpy()
        all_gr.append(gr)
        if is_cirr:
            grp_idx = pack["grp_pos"]  # [N_q, 5]
            grp_beat = beat.gather(1, grp_idx)
            sr = (1 + grp_beat.sum(dim=1)).cpu().numpy()
            all_sr.append(sr)
        else:
            cat_metrics[cat] = {
                "R@1": 100.0 * float((gr <= 1).mean()),
                "R@10": 100.0 * float((gr <= 10).mean()),
                "R@50": 100.0 * float((gr <= 50).mean()),
            }
    gr_all = np.concatenate(all_gr, axis=0)
    if is_cirr:
        sr_all = np.concatenate(all_sr, axis=0)
        m = {
            "R@1": round(100.0 * float((gr_all <= 1).mean()), 2),
            "R@5": round(100.0 * float((gr_all <= 5).mean()), 2),
            "R@10": round(100.0 * float((gr_all <= 10).mean()), 2),
            "R@50": round(100.0 * float((gr_all <= 50).mean()), 2),
            "Rs@1": round(100.0 * float((sr_all <= 1).mean()), 2),
            "Rs@2": round(100.0 * float((sr_all <= 2).mean()), 2),
            "Rs@3": round(100.0 * float((sr_all <= 3).mean()), 2),
        }
        m["mean(R@5,Rs@1)"] = round(0.5 * (m["R@5"] + m["Rs@1"]), 2)
        return m, {"gr": gr_all, "sr": sr_all}
    r10 = float(np.mean([v["R@10"] for v in cat_metrics.values()]))
    r50 = float(np.mean([v["R@50"] for v in cat_metrics.values()]))
    m = {"R@10": round(r10, 2), "R@50": round(r50, 2), "mean(R@10,R@50)": round(0.5 * (r10 + r50), 2)}
    return m, {"gr": gr_all, "sr": None}


def transition_stats(base_recs, new_recs, dataset):
    """SPARC-style Deg. (correct->wrong), Rep. (wrong->correct), and net gain."""
    if dataset == "cirr":
        b_ok = (base_recs["sr"] == 1)
        n_ok = (new_recs["sr"] == 1)
        b_r5 = (base_recs["gr"] <= 5)
        n_r5 = (new_recs["gr"] <= 5)
        deg = int((b_ok & (~n_ok)).sum())
        rep = int(((~b_ok) & n_ok).sum())
        deg5 = int((b_r5 & (~n_r5)).sum())
        rep5 = int(((~b_r5) & n_r5).sum())
        return {
            "Rs1_deg_pct": round(100.0 * deg / max(1, int(b_ok.sum())), 2),
            "Rs1_rep_pct": round(100.0 * rep / max(1, int((~b_ok).sum())), 2),
            "Rs1_net": rep - deg,
            "R5_net": rep5 - deg5,
        }
    b_ok = (base_recs["gr"] <= 10)
    n_ok = (new_recs["gr"] <= 10)
    deg = int((b_ok & (~n_ok)).sum())
    rep = int(((~b_ok) & n_ok).sum())
    return {
        "R10_deg_pct": round(100.0 * deg / max(1, int(b_ok.sum())), 2),
        "R10_rep_pct": round(100.0 * rep / max(1, int((~b_ok).sum())), 2),
        "R10_net": rep - deg,
    }


# --------------------------------------------------------------------------- Part 1: Conflict Bounds
def compute_part1_conflict_bounds(bench, cat_packs, mask_ref, seed=42):
    """Exact same-query opposite-correction conflict & reachable upper bounds (2026-12-18 §5.1)."""
    rng = np.random.default_rng(seed)
    is_cirr = (bench.dataset == "cirr")

    # Pre-build per-category fixed 256-gallery anchor indices for row-centering verification.
    cat_results = {}
    all_fixed = {name: [] for name in ("C", "S_P", "S_E", "blend_0.25", "blend_0.50", "blend_0.75")}
    per_query_stats = []
    per_comp_stats = []
    per_cand_raw_stats = []
    per_cand_ctr_stats = []
    per_query_plus_C_stats = []

    conflict_summary = {
        "total_queries": 0,
        "missed_both_endpoints": 0,
        "solved_by_interior_lambda": 0,
        "true_opposite_conflict_queries": 0,
        "unavoidable_both_lose_queries": 0,
    }
    if is_cirr:
        conflict_summary.update({
            "rs1_missed_both": 0,
            "rs1_solved_interior": 0,
            "rs1_true_opposite_conflict": 0,
            "rs1_unavoidable_both_lose": 0,
        })

    for cat, pack in cat_packs.items():
        c_mat = pack["C"].detach().float().cpu().numpy()
        sp_mat = pack["S_P"].detach().float().cpu().numpy()
        se_mat = pack["S_E"].detach().float().cpu().numpy()
        n_q, n_g = c_mat.shape

        # Fixed subset of 256 gallery columns for zero-point row-centering check.
        anc = rng.choice(n_g, size=min(256, n_g), replace=False)
        dp = sp_mat - c_mat
        de = se_mat - c_mat
        dp_ctr = dp - dp[:, anc].mean(axis=1, keepdims=True)
        de_ctr = de - de[:, anc].mean(axis=1, keepdims=True)
        sp_ctr = c_mat + dp_ctr
        se_ctr = c_mat + de_ctr

        # Standard fixed evaluations.
        fixed_mats = {
            "C": c_mat,
            "S_P": sp_mat,
            "S_E": se_mat,
            "blend_0.25": 0.75 * sp_mat + 0.25 * se_mat,
            "blend_0.50": 0.50 * sp_mat + 0.50 * se_mat,
            "blend_0.75": 0.25 * sp_mat + 0.75 * se_mat,
        }
        for name, mat in fixed_mats.items():
            for li, qi in enumerate(pack["q_idx"]):
                all_fixed[name].append(
                    rank_query(bench.queries[qi], pack["names"], mat[li], pack["g_pos"], mask_reference=mask_ref)
                )

        # Exact per-query event sweep for lambda in [0, 1].
        for li, qi in enumerate(tqdm(pack["q_idx"], desc=f"Conflict sweep [{cat}]", leave=False)):
            q = bench.queries[qi]
            y = pack["g_pos"][q.target]
            src = pack["g_pos"][q.reference]
            valid = np.ones(n_g, dtype=bool)
            valid[y] = False
            if mask_ref:
                valid[src] = False

            sp_row = sp_mat[li]
            se_row = se_mat[li]
            c_row = c_mat[li]
            d_p = sp_row[y] - sp_row  # >0 means target beats j at lambda=0
            d_e = se_row[y] - se_row  # >0 means target beats j at lambda=1
            d_c = c_row[y] - c_row

            if is_cirr:
                grp_set = {pack["g_pos"][m] for m in q.group if m != q.reference and m != q.target}
                is_grp = np.zeros(n_g, dtype=bool)
                for gidx in grp_set:
                    is_grp[gidx] = True
            else:
                is_grp = np.zeros(n_g, dtype=bool)

            # Tie-safe beat indicator: j beats y if d < 0, or d == 0 and j < y (matching np.argsort stability).
            idx_all = np.arange(n_g)
            beat_p = valid & ((d_p < 0.0) | ((d_p == 0.0) & (idx_all < y)))
            beat_e = valid & ((d_e < 0.0) | ((d_e == 0.0) & (idx_all < y)))
            beat_c = valid & ((d_c < 0.0) | ((d_c == 0.0) & (idx_all < y)))

            rg0 = 1 + int(beat_p.sum())
            rg1 = 1 + int(beat_e.sum())
            rg_c = 1 + int(beat_c.sum())
            rs0 = (1 + int((beat_p & is_grp).sum())) if is_cirr else 0
            rs1 = (1 + int((beat_e & is_grp).sum())) if is_cirr else 0
            rs_c = (1 + int((beat_c & is_grp).sum())) if is_cirr else 0

            # Transition events strictly inside (0, 1):
            # Case A: beat at 0, lose at 1 -> crosses at lam = -d_p / (d_e - d_p), rank change = -1
            # Case B: lose at 0, beat at 1 -> crosses at lam = d_p / (d_p - d_e), rank change = +1
            to_lose = beat_p & (~beat_e)
            to_beat = (~beat_p) & beat_e & valid

            ev_lam, ev_dg, ev_ds = [], [], []
            if to_lose.any():
                j_idx = np.nonzero(to_lose)[0]
                denom = np.maximum(d_e[j_idx] - d_p[j_idx], 1e-12)
                lams = np.clip(-d_p[j_idx] / denom, 0.0, 1.0)
                ev_lam.append(lams)
                ev_dg.append(np.full(len(j_idx), -1, dtype=np.int32))
                ev_ds.append((-is_grp[j_idx].astype(np.int32)) if is_cirr else np.zeros(len(j_idx), dtype=np.int32))
            if to_beat.any():
                j_idx = np.nonzero(to_beat)[0]
                denom = np.maximum(d_p[j_idx] - d_e[j_idx], 1e-12)
                lams = np.clip(d_p[j_idx] / denom, 0.0, 1.0)
                ev_lam.append(lams)
                ev_dg.append(np.full(len(j_idx), 1, dtype=np.int32))
                ev_ds.append((is_grp[j_idx].astype(np.int32)) if is_cirr else np.zeros(len(j_idx), dtype=np.int32))

            def _util(rg, rs):
                if is_cirr:
                    return int(rg <= 5) + int(rs == 1), (int(rg <= 5), int(rs == 1))
                return int(rg <= 10) + int(rg <= 50), (int(rg <= 10), int(rg <= 50))

            best_u, best_pair = _util(rg0, rs0)
            u1, p1 = _util(rg1, rs1)
            if u1 > best_u:
                best_u, best_pair = u1, p1

            best_rs_single = min(rs0, rs1) if is_cirr else 0
            best_rg_single = min(rg0, rg1)

            if ev_lam:
                lams = np.concatenate(ev_lam)
                dgs = np.concatenate(ev_dg)
                dss = np.concatenate(ev_ds)
                order = np.argsort(lams, kind="mergesort")
                lams, dgs, dss = lams[order], dgs[order], dss[order]
                cur_rg, cur_rs = rg0, rs0
                k = 0
                n_ev = len(lams)
                while k < n_ev:
                    lam_val = lams[k]
                    while k < n_ev and lams[k] <= lam_val + 1e-9:
                        cur_rg += int(dgs[k])
                        cur_rs += int(dss[k])
                        k += 1
                    u_cur, pair_cur = _util(cur_rg, cur_rs)
                    if u_cur > best_u:
                        best_u, best_pair = u_cur, pair_cur
                    if cur_rg < best_rg_single:
                        best_rg_single = cur_rg
                    if is_cirr and cur_rs < best_rs_single:
                        best_rs_single = cur_rs

            # Fallback to C option
            uc, pc = _util(rg_c, rs_c)
            best_plus_c = pc if uc > best_u else best_pair

            # Per-competitor conflict diagnosis: competitor beats y only if it beats y at BOTH endpoints.
            both_beat = beat_p & beat_e
            rg_comp = 1 + int(both_beat.sum())
            rs_comp = (1 + int((both_beat & is_grp).sum())) if is_cirr else 0
            _, pair_comp = _util(rg_comp, rs_comp)

            # Per-candidate optimistic upper bound (raw and row-centered)
            cand_raw = np.minimum(sp_row, se_row)
            cand_raw[y] = max(sp_row[y], se_row[y])
            if mask_ref:
                cand_raw[src] = -1e10
            beat_cand_raw = valid & ((cand_raw[y] < cand_raw) | ((cand_raw[y] == cand_raw) & (idx_all < y)))
            rg_cr = 1 + int(beat_cand_raw.sum())
            rs_cr = (1 + int((beat_cand_raw & is_grp).sum())) if is_cirr else 0
            _, pair_cr = _util(rg_cr, rs_cr)

            sp_c = sp_ctr[li]
            se_c = se_ctr[li]
            cand_ctr = np.minimum(sp_c, se_c)
            cand_ctr[y] = max(sp_c[y], se_c[y])
            if mask_ref:
                cand_ctr[src] = -1e10
            beat_cand_ctr = valid & ((cand_ctr[y] < cand_ctr) | ((cand_ctr[y] == cand_ctr) & (idx_all < y)))
            rg_cc = 1 + int(beat_cand_ctr.sum())
            rs_cc = (1 + int((beat_cand_ctr & is_grp).sum())) if is_cirr else 0
            _, pair_cc = _util(rg_cc, rs_cc)

            per_query_stats.append((cat, best_pair[0], best_pair[1]))
            per_query_plus_C_stats.append((cat, best_plus_c[0], best_plus_c[1]))
            per_comp_stats.append((cat, pair_comp[0], pair_comp[1]))
            per_cand_raw_stats.append((cat, pair_cr[0], pair_cr[1]))
            per_cand_ctr_stats.append((cat, pair_cc[0], pair_cc[1]))

            # Conflict breakdown on primary recall cutoff (CIRR R@5 / FIQ R@10)
            conflict_summary["total_queries"] += 1
            cut = 5 if is_cirr else 10
            if rg0 > cut and rg1 > cut:
                conflict_summary["missed_both_endpoints"] += 1
                if best_rg_single <= cut:
                    conflict_summary["solved_by_interior_lambda"] += 1
                elif rg_comp <= cut:
                    conflict_summary["true_opposite_conflict_queries"] += 1
                else:
                    conflict_summary["unavoidable_both_lose_queries"] += 1
            if is_cirr and rs0 > 1 and rs1 > 1:
                conflict_summary["rs1_missed_both"] += 1
                if best_rs_single == 1:
                    conflict_summary["rs1_solved_interior"] += 1
                elif rs_comp == 1:
                    conflict_summary["rs1_true_opposite_conflict"] += 1
                else:
                    conflict_summary["rs1_unavoidable_both_lose"] += 1

    def _agg_pairs(rows):
        if is_cirr:
            r5 = 100.0 * np.mean([r[1] for r in rows])
            rs1 = 100.0 * np.mean([r[2] for r in rows])
            both = int(sum(1 for r in rows if r[1] and r[2]))
            return {
                "R@5": round(float(r5), 2),
                "Rs@1": round(float(rs1), 2),
                "mean(R@5,Rs@1)": round(float(0.5 * (r5 + rs1)), 2),
                "both_hit_count": both,
            }
        cats = sorted({r[0] for r in rows})
        r10_list, r50_list = [], []
        for c_name in cats:
            sub = [r for r in rows if r[0] == c_name]
            r10_list.append(100.0 * np.mean([r[1] for r in sub]))
            r50_list.append(100.0 * np.mean([r[2] for r in sub]))
        r10, r50 = float(np.mean(r10_list)), float(np.mean(r50_list))
        return {
            "R@10": round(r10, 2),
            "R@50": round(r50, 2),
            "mean(R@10,R@50)": round(0.5 * (r10 + r50), 2),
        }

    out = {"fixed_baselines": {}, "upper_bounds": {}, "conflict_breakdown": conflict_summary}
    for name, recs in all_fixed.items():
        rep = summarize(bench.dataset, recs)["metrics"]
        entry = {k: round(float(v), 2) for k, v in rep.items()}
        if is_cirr:
            entry["both_hit_count"] = int(sum(1 for r in recs if r["global_rank"] <= 5 and r["subset_rank"] == 1))
        out["fixed_baselines"][name] = entry
    out["upper_bounds"]["per_query_lambda_01"] = _agg_pairs(per_query_stats)
    out["upper_bounds"]["per_query_lambda_01_or_C"] = _agg_pairs(per_query_plus_C_stats)
    out["upper_bounds"]["per_competitor_max_margin"] = _agg_pairs(per_comp_stats)
    out["upper_bounds"]["per_candidate_raw_minmax"] = _agg_pairs(per_cand_raw_stats)
    out["upper_bounds"]["per_candidate_row_centered_minmax"] = _agg_pairs(per_cand_ctr_stats)
    return out


# --------------------------------------------------------------------------- Part 2: DINO Spaces
def fit_zca(x, eps=1e-2):
    """Regularized ZCA whitening fitted strictly on train split."""
    x64 = F.normalize(x.double(), dim=-1)
    mu = x64.mean(0)
    xc = x64 - mu
    cov = xc.t() @ xc / max(1, len(x64) - 1)
    evals, evecs = torch.linalg.eigh(cov)
    evals = evals.clamp_min(0.0)
    shrink = eps * float(evals.mean())
    w = evecs @ torch.diag((evals + shrink).rsqrt()) @ evecs.t()
    return mu.float(), w.float()


@torch.inference_mode()
def estimate_insid3_noise_basis(dino_path, device, pos_rank=16, n_images=16, seed=42):
    """INSID3 (CVPR'26 Oral): estimate positional bias subspace B from synthetic Gaussian-noise images."""
    rng = np.random.default_rng(seed)
    dino = DinoTower(dino_path).to(device).eval()
    imgs = []
    for i in range(n_images):
        if i < n_images // 2:
            # Smooth Gaussian noise images centered at distinct constant colors.
            base_rgb = rng.uniform(40, 215, size=(1, 1, 3))
            arr = np.clip(base_rgb + rng.normal(0, 18.0, size=(DINO_RESOLUTION, DINO_RESOLUTION, 3)), 0, 255).astype(np.uint8)
        else:
            # High-entropy iid Gaussian noise.
            arr = rng.integers(0, 256, size=(DINO_RESOLUTION, DINO_RESOLUTION, 3), dtype=np.uint8)
        imgs.append(Image.fromarray(arr))
    _, mid, last = dino.encode(imgs, device, need_parts=True)  # [N, 441, 1024]
    del dino
    torch.cuda.empty_cache()

    bases = {}
    stats = {}
    for name, feat in (("mid18", mid.float()), ("last24", last.float())):
        # Mean across synthetic images isolates pure spatial-coordinate positional bias.
        coord_mean = feat.mean(dim=0)  # [441, 1024]
        centered = coord_mean - coord_mean.mean(dim=0, keepdim=True)
        _, s, vh = torch.linalg.svd(centered, full_matrices=False)
        energy = (s.square().cumsum(0) / s.square().sum().clamp_min(1e-12))
        bases[name] = vh[:pos_rank].t().contiguous().cpu()  # [1024, r]
        stats[name] = {
            "top_r_energy": round(float(energy[pos_rank - 1].item()), 4),
            "top4_energy": round(float(energy[3].item()), 4),
        }
    return bases, stats


def estimate_train_pos_basis_and_talk2dino(assets_root, dataset, pos_rank, n_sample, device, seed=42):
    """Strictly on train split: fit (1) empirical coordinate-mean positional basis B_train,
    (2) equal-rank random orthogonal control B_rand, (3) ZCA whiteners for pooled L18/L24,
    (4) Talk2DINO patch-level ridge map W_c2d: CLIP cvalue (1024) -> INSID3-debiased DINO patch (1024).
    """
    raw_dir = assets.split_dir(assets_root, dataset, "raw", "train")
    val_dir = assets.split_dir(assets_root, dataset, "value", "train")
    glob_dir = assets.split_dir(assets_root, dataset, "global", "train")
    ids = assets.read_index(raw_dir)
    if assets.read_index(val_dir) != ids or assets.read_index(glob_dir) != ids:
        raise ValueError(f"Mismatched train asset indices across raw/value/global for {dataset}.")
    n_tot = len(ids)

    rng = np.random.default_rng(seed)
    take = np.sort(rng.choice(n_tot, size=min(n_sample, n_tot), replace=False))

    mm_mid = assets.open_rows(raw_dir, "dpatch_mid", n_tot)
    mm_last = assets.open_rows(raw_dir, "dpatch_last", n_tot)
    mm_cval = assets.open_rows(val_dir, "cvalue", n_tot)
    mm_cls = assets.open_rows(glob_dir, "cls", n_tot)

    # First pass: compute per-coordinate mean [441, 1024] on train sample -> B_train.
    sum_mid = torch.zeros((441, 1024), dtype=torch.float64, device=device)
    sum_last = torch.zeros((441, 1024), dtype=torch.float64, device=device)
    cls_list, mid_mean_list, last_mean_list = [], [], []

    for s in tqdm(range(0, len(take), 256), desc=f"Train stats [{dataset}]", leave=False):
        idx = take[s:s + 256]
        m_b = torch.from_numpy(np.array(mm_mid[idx], dtype=np.float32)).to(device)
        l_b = torch.from_numpy(np.array(mm_last[idx], dtype=np.float32)).to(device)
        c_b = torch.from_numpy(np.array(mm_cls[idx], dtype=np.float32))
        sum_mid += m_b.double().sum(dim=0)
        sum_last += l_b.double().sum(dim=0)
        cls_list.append(c_b)
        mid_mean_list.append(F.normalize(m_b.mean(dim=1), dim=-1).cpu())
        last_mean_list.append(F.normalize(l_b.mean(dim=1), dim=-1).cpu())

    b_train, train_stats = {}, {}
    for name, s_mat in (("mid18", sum_mid), ("last24", sum_last)):
        cm = (s_mat / len(take)).float()
        centered = cm - cm.mean(dim=0, keepdim=True)
        _, sv, vh = torch.linalg.svd(centered, full_matrices=False)
        en = sv.square().cumsum(0) / sv.square().sum().clamp_min(1e-12)
        b_train[name] = vh[:pos_rank].t().contiguous().cpu()
        train_stats[name] = {"top_r_energy": round(float(en[pos_rank - 1].item()), 4)}

    # Equal-rank random orthogonal control (seed=42)
    gen = torch.Generator().manual_seed(seed + 777)
    g_mat = torch.randn(1024, pos_rank, generator=gen)
    b_rand, _ = torch.linalg.qr(g_mat)

    # Fit Talk2DINO-style patch ridge regression: CLIP cvalue (16x16) -> DINO patch pooled to 16x16.
    # Accumulated in FP64 normal equations: X^T X (1024x1024) and X^T Y (1024x1024).
    xtx = torch.zeros((1024, 1024), dtype=torch.float64, device=device)
    xty_last = torch.zeros((1024, 1024), dtype=torch.float64, device=device)
    xty_mid = torch.zeros((1024, 1024), dtype=torch.float64, device=device)
    n_tok_tot = 0
    for s in tqdm(range(0, len(take), 128), desc=f"Fit Talk2DINO ridge [{dataset}]", leave=False):
        idx = take[s:s + 128]
        cv = F.normalize(torch.from_numpy(np.array(mm_cval[idx], dtype=np.float32)).to(device), dim=-1)  # [b, 256, 1024]
        dl = torch.from_numpy(np.array(mm_last[idx], dtype=np.float32)).to(device)
        dm = torch.from_numpy(np.array(mm_mid[idx], dtype=np.float32)).to(device)
        b_sz = dl.shape[0]
        dl16 = F.adaptive_avg_pool2d(dl.reshape(b_sz, DINO_GRID, DINO_GRID, 1024).permute(0, 3, 1, 2), CLIP_GRID)
        dl16 = F.normalize(dl16.permute(0, 2, 3, 1).reshape(-1, 1024), dim=-1).double()
        dm16 = F.adaptive_avg_pool2d(dm.reshape(b_sz, DINO_GRID, DINO_GRID, 1024).permute(0, 3, 1, 2), CLIP_GRID)
        dm16 = F.normalize(dm16.permute(0, 2, 3, 1).reshape(-1, 1024), dim=-1).double()
        cv_f = cv.reshape(-1, 1024).double()
        xtx += cv_f.t() @ cv_f
        xty_last += cv_f.t() @ dl16
        xty_mid += cv_f.t() @ dm16
        n_tok_tot += cv_f.shape[0]

    ridge = 1e-2 * float(torch.trace(xtx).item() / 1024.0)
    a_mat = xtx + ridge * torch.eye(1024, dtype=torch.float64, device=device)
    w_c2d_last = torch.linalg.solve(a_mat, xty_last).float().cpu()
    w_c2d_mid = torch.linalg.solve(a_mat, xty_mid).float().cpu()

    return {
        "b_train": b_train,
        "b_rand": b_rand.cpu(),
        "train_pos_stats": train_stats,
        "w_c2d_last": w_c2d_last,
        "w_c2d_mid": w_c2d_mid,
        "zca_cls": fit_zca(torch.cat(cls_list, dim=0)),
        "zca_mid_raw": fit_zca(torch.cat(mid_mean_list, dim=0)),
        "zca_last_raw": fit_zca(torch.cat(last_mean_list, dim=0)),
        "train_take": take,
    }


def apply_proj_out(x, basis):
    """Project out orthonormal subspace B [D, r] from tensor [..., D] and re-normalize."""
    proj = x @ basis
    return F.normalize(x - proj @ basis.t(), dim=-1, eps=1e-6)


def fit_debiased_mean_zca(assets_root, dataset, take, field, basis, device):
    """Fit ZCA on train pooled embeddings AFTER projecting out subspace B."""
    raw_dir = assets.split_dir(assets_root, dataset, "raw", "train")
    ids = assets.read_index(raw_dir)
    mm = assets.open_rows(raw_dir, field, len(ids))
    b_dev = basis.to(device)
    vecs = []
    for s in range(0, len(take), 256):
        idx = take[s:s + 256]
        t = torch.from_numpy(np.array(mm[idx], dtype=np.float32)).to(device)
        t_clean = apply_proj_out(t, b_dev)
        vecs.append(F.normalize(t_clean.mean(dim=1), dim=-1).cpu())
    return fit_zca(torch.cat(vecs, dim=0))


@torch.inference_mode()
def compute_val_pooled_spaces(assets_root, dataset, unique_rows, b_noise, b_train, b_rand,
                              zca_dict, device):
    """Compute single-vector global/pooled DINOv3 representations for all unique val gallery images."""
    raw_dir = assets.split_dir(assets_root, dataset, "raw", "val")
    glob_dir = assets.split_dir(assets_root, dataset, "global", "val")
    ids = assets.read_index(raw_dir)
    mm_mid = assets.open_rows(raw_dir, "dpatch_mid", len(ids))
    mm_last = assets.open_rows(raw_dir, "dpatch_last", len(ids))
    mm_cls = assets.open_rows(glob_dir, "cls", len(ids))

    b_nm = b_noise["mid18"].to(device)
    b_nl = b_noise["last24"].to(device)
    b_tm = b_train["mid18"].to(device)
    b_tl = b_train["last24"].to(device)
    b_r = b_rand.to(device)

    out_lists = {k: [] for k in (
        "cls_raw", "cls_zca",
        "mid18_raw", "mid18_zca", "mid18_insid3_noise", "mid18_insid3_train", "mid18_rand",
        "last24_raw", "last24_zca", "last24_insid3_noise", "last24_insid3_train", "last24_rand",
    )}

    def _apply_zca(x_cpu, key):
        mu, w = zca_dict[key]
        return F.normalize((x_cpu.float() - mu) @ w, dim=-1)

    for s in tqdm(range(0, len(unique_rows), 256), desc=f"Val pooled DINO spaces [{dataset}]", leave=False):
        idx = unique_rows[s:s + 256]
        c = F.normalize(torch.from_numpy(np.array(mm_cls[idx], dtype=np.float32)), dim=-1)
        m = torch.from_numpy(np.array(mm_mid[idx], dtype=np.float32)).to(device)
        l = torch.from_numpy(np.array(mm_last[idx], dtype=np.float32)).to(device)

        out_lists["cls_raw"].append(c)
        out_lists["cls_zca"].append(_apply_zca(c, "cls"))

        m_raw = F.normalize(m.mean(dim=1), dim=-1).cpu()
        l_raw = F.normalize(l.mean(dim=1), dim=-1).cpu()
        out_lists["mid18_raw"].append(m_raw)
        out_lists["mid18_zca"].append(_apply_zca(m_raw, "mid_raw"))
        out_lists["last24_raw"].append(l_raw)
        out_lists["last24_zca"].append(_apply_zca(l_raw, "last_raw"))

        out_lists["mid18_insid3_noise"].append(_apply_zca(F.normalize(apply_proj_out(m, b_nm).mean(dim=1), dim=-1).cpu(), "mid_noise"))
        out_lists["mid18_insid3_train"].append(_apply_zca(F.normalize(apply_proj_out(m, b_tm).mean(dim=1), dim=-1).cpu(), "mid_train"))
        out_lists["mid18_rand"].append(_apply_zca(F.normalize(apply_proj_out(m, b_r).mean(dim=1), dim=-1).cpu(), "mid_rand"))

        out_lists["last24_insid3_noise"].append(_apply_zca(F.normalize(apply_proj_out(l, b_nl).mean(dim=1), dim=-1).cpu(), "last_noise"))
        out_lists["last24_insid3_train"].append(_apply_zca(F.normalize(apply_proj_out(l, b_tl).mean(dim=1), dim=-1).cpu(), "last_train"))
        out_lists["last24_rand"].append(_apply_zca(F.normalize(apply_proj_out(l, b_r).mean(dim=1), dim=-1).cpu(), "last_rand"))

    return {k: torch.cat(v, dim=0) for k, v in out_lists.items()}


def matched_bin_shuffle(mat, ref_sim, self_mask, seed=42):
    """Shuffle visual scores strictly inside matched reference-similarity quantile bins per row."""
    rng = np.random.default_rng(seed)
    n_q, n_g = mat.shape
    out = mat.clone()
    # Global quantile bin edges on reference similarity (5 bins)
    rs_cpu = ref_sim.detach().float().cpu().numpy()
    mat_cpu = mat.detach().float().cpu().numpy()
    sm_cpu = self_mask.detach().bool().cpu().numpy()
    res = mat_cpu.copy()
    edges = np.quantile(rs_cpu[~sm_cpu], [0.2, 0.4, 0.6, 0.8])
    for i in range(n_q):
        bins = np.digitize(rs_cpu[i], edges)
        for b in range(5):
            cols = np.nonzero((bins == b) & (~sm_cpu[i]))[0]
            if len(cols) > 1:
                perm = rng.permutation(cols)
                res[i, cols] = mat_cpu[i, perm]
    out.copy_(torch.from_numpy(res).to(mat.device))
    return out.masked_fill(self_mask, 0.0)


@torch.inference_mode()
def compute_patch_space_features_topm(
    bench, cat, pack, mm_patch, basis_proj, w_c2d, word_lists_cat,
    topm, mask_ref, device, seed=42,
):
    """Full 21x21 (441-patch) DINOv3 correspondence, TRAIL preserve/drift quantiles, and Talk2DINO scores
    computed on Top-M candidates (+ all CIRR 5-subset members) per query.
    """
    c_mat = pack["C"]
    self_m = pack["self_m"]
    n_q, n_g = c_mat.shape
    s_for_top = c_mat.masked_fill(self_m, float("-inf")) if mask_ref else c_mat
    m_eff = min(topm, n_g)
    top_idx = torch.topk(s_for_top, m_eff, dim=-1).indices.cpu().numpy()  # [N_q, M]

    # Ensure CIRR 5-subset members are always inside the evaluated shortlist (up to M+5).
    is_cirr = (bench.dataset == "cirr")
    cand_lists = []
    max_m = m_eff
    for li, qi in enumerate(pack["q_idx"]):
        row_c = top_idx[li].tolist()
        if is_cirr:
            seen = set(row_c)
            for m_name in bench.queries[qi].group:
                if m_name != bench.queries[qi].reference:
                    gpos = pack["g_pos"][m_name]
                    if gpos not in seen:
                        row_c.append(gpos)
                        seen.add(gpos)
        if len(row_c) > max_m:
            max_m = len(row_c)
        cand_lists.append(row_c)

    cand_idx = np.zeros((n_q, max_m), dtype=np.int64)
    cand_valid = np.zeros((n_q, max_m), dtype=bool)
    for li, row_c in enumerate(cand_lists):
        cand_idx[li, :len(row_c)] = row_c
        cand_valid[li, :len(row_c)] = True

    # Load all gallery patch tensors for this category ONCE into GPU fp16 (max ~5.7 GB on 32 GB RTX 4080).
    g_rows = np.array(pack["g_rows"], dtype=np.int64)
    r_rows = np.array(pack["r_rows"], dtype=np.int64)
    all_rows = np.unique(np.concatenate([g_rows, r_rows]))
    row_to_local = {int(r): i for i, r in enumerate(all_rows)}

    b_dev = basis_proj.to(device) if basis_proj is not None else None
    patches_gpu = torch.empty((len(all_rows), 441, 1024), dtype=torch.float16, device=device)
    for s in range(0, len(all_rows), 256):
        e = min(s + 256, len(all_rows))
        t = torch.from_numpy(np.array(mm_patch[all_rows[s:e]], dtype=np.float32)).to(device)
        if b_dev is not None:
            t = apply_proj_out(t, b_dev)
        else:
            t = F.normalize(t, dim=-1, eps=1e-6)
        patches_gpu[s:e] = t.half()

    g_loc = torch.tensor([row_to_local[int(r)] for r in g_rows], dtype=torch.long, device=device)
    r_loc = torch.tensor([row_to_local[int(r)] for r in r_rows], dtype=torch.long, device=device)

    # Precompute sharp Talk2DINO text-to-reference-patch masks [N_q, 441] (real + shuffled).
    w_dev = w_c2d.to(device)
    w_edit_real = torch.empty((n_q, 441), dtype=torch.float32, device=device)
    w_comp_real = torch.empty((n_q, 441), dtype=torch.float32, device=device)
    for i in range(n_q):
        tw = word_lists_cat[i].float().to(device)  # [L, 1024]
        t_dino = F.normalize(tw @ w_dev, dim=-1, eps=1e-6)
        if b_dev is not None:
            t_dino = apply_proj_out(t_dino, b_dev)
        ref_p = patches_gpu[r_loc[i]].float()  # [441, 1024]
        aff = (ref_p @ t_dino.t()).max(dim=-1).values  # [441]
        aff_z = (aff - aff.mean()) / aff.std().clamp_min(1e-6)
        # Sigmoid mask isolates top ~30% text-referenced edit patches vs ~70% unmentioned preserve patches.
        m_edit = torch.sigmoid(2.0 * (aff_z - 0.5))
        w_edit_real[i] = m_edit / m_edit.sum().clamp_min(1e-6)
        m_comp = (1.0 - m_edit).clamp_min(1e-6)
        w_comp_real[i] = m_comp / m_comp.sum().clamp_min(1e-6)

    rng = np.random.default_rng(seed + 101)
    shuf_perm = torch.from_numpy(rng.permutation(n_q)).to(device)
    w_comp_shuf = w_comp_real[shuf_perm]

    # Output score matrices (stored only on shortlist positions, 0 elsewhere; centered per row on shortlist).
    keys = (
        "chamfer_mean", "pres_top60", "lock_bot15", "trail_nonlinear",
        "t2d_comp_real", "t2d_edit_real",
        "t2d_comp_rev", "t2d_comp_shuf",
    )
    raw_short = {k: torch.zeros((n_q, max_m), dtype=torch.float32, device=device) for k in keys}

    cand_idx_t = torch.from_numpy(cand_idx).to(device)
    cand_valid_t = torch.from_numpy(cand_valid).to(device)

    # Stream in small query chunks (chunk=8 -> 8 * 69 * 441 * 441 * 2B ~= 215 MB VRAM).
    q_chunk = 8
    for s in tqdm(range(0, n_q, q_chunk), desc=f"441-patch matching [{cat}]", leave=False):
        e = min(s + q_chunk, n_q)
        ref_p = patches_gpu[r_loc[s:e]]                    # [c, 441, 1024] fp16
        c_loc = g_loc[cand_idx_t[s:e]]                     # [c, M]
        gal_p = patches_gpu[c_loc]                         # [c, M, 441, 1024] fp16

        # Batched cuBLAS HGEMM: [c, 1, 441, 1024] @ [c, M, 1024, 441] -> [c, M, 441, 441]
        sim_mat = torch.matmul(ref_p.unsqueeze(1), gal_p.transpose(-1, -2))
        a_ref = sim_mat.max(dim=-1).values.float()         # [c, M, 441]: each ref patch's best match in cand
        b_gal = sim_mat.max(dim=-2).values.float()         # [c, M, 441]: each cand patch's best match in ref
        del sim_mat

        chamfer = 0.5 * (a_ref.mean(dim=-1) + b_gal.mean(dim=-1))  # [c, M]
        a_sorted, _ = torch.sort(a_ref, dim=-1)            # ascending [c, M, 441]
        # Bottom 15% (~66 patches): measures whether the LEAST matching region stayed locked (unedited twin!)
        bot15 = a_sorted[..., :66].mean(dim=-1)
        # Top 60% (~265 patches): measures preserved visual identity ignoring edited regions!
        top60 = a_sorted[..., 176:].mean(dim=-1)

        we_r = w_edit_real[s:e].unsqueeze(1)               # [c, 1, 441]
        wc_r = w_comp_real[s:e].unsqueeze(1)               # [c, 1, 441]
        wc_s = w_comp_shuf[s:e].unsqueeze(1)               # [c, 1, 441]

        raw_short["chamfer_mean"][s:e] = chamfer
        raw_short["pres_top60"][s:e] = top60
        raw_short["lock_bot15"][s:e] = bot15
        # Nonlinear TRAIL preservation-vs-clone score: rewards high preserved patches while
        # quadratically penalizing clones whose least-matching 15% patches remain near 1.0.
        raw_short["trail_nonlinear"][s:e] = top60 - bot15.clamp_min(0.0).pow(2)
        raw_short["t2d_comp_real"][s:e] = (wc_r * a_ref).sum(dim=-1)
        raw_short["t2d_edit_real"][s:e] = (we_r * a_ref).sum(dim=-1)
        raw_short["t2d_comp_rev"][s:e] = (we_r * a_ref).sum(dim=-1)  # Reversed: weight edited regions HIGHER
        raw_short["t2d_comp_shuf"][s:e] = (wc_s * a_ref).sum(dim=-1)

    del patches_gpu
    torch.cuda.empty_cache()

    # Scatter row-centered shortlist bonuses back into [N_q, N_g] tensors (0 outside shortlist).
    full_mats = {}
    row_ar = torch.arange(n_q, device=device).unsqueeze(1).expand(-1, max_m)
    for k, sm in raw_short.items():
        # Center strictly over valid shortlist entries so zero-point shift cannot leak between shortlist & tail.
        v_f = cand_valid_t.float()
        mean_v = (sm * v_f).sum(dim=-1, keepdim=True) / v_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        centered = (sm - mean_v) * v_f
        full = torch.zeros((n_q, n_g), dtype=torch.float32, device=device)
        full[row_ar[cand_valid_t], cand_idx_t[cand_valid_t]] = centered[cand_valid_t]
        full_mats[k] = full.masked_fill(self_m, 0.0)
    return full_mats


# --------------------------------------------------------------------------- Main
def main():
    t0 = time.perf_counter()
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")

    out_dir = args.output_root / args.dataset
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bench = load_split(args.data_root, args.dataset, "val", 0, show_progress=False, combiner_training=True)
    ckpt = args.runs_root / args.dataset / args.run / "train" / "best.pt"
    model, _ = load_v2_checkpoint(ckpt, args.clip_path, device)
    store = V2SplitStore(
        args.assets_root, args.dataset, "val",
        need_clip_cache=False, need_dino_cls=True, need_hub=True, basis="static",
    )

    print(f"\n[1/5] Encoding V3.1 queries, gallery, and static train QB-Norm ({args.dataset}/{args.run})...", flush=True)
    q_pack = encode_queries_full(
        model, store, bench.queries, device, args.batch_size, args.num_workers, bench.image_paths, args.max_rank,
    )
    union_gal = bench.index_galleries if (bench.dataset == "fashioniq" and bench.index_galleries) else bench.galleries
    gal_u = encode_unique_gallery(
        model, store, union_gal, device, args.batch_size, args.num_workers, show_progress=True, image_paths=bench.image_paths,
    )
    compute_train_qb_biases(
        model, args.data_root, args.assets_root, args.dataset, gal_u, device,
        args.batch_size, args.num_workers, 4096, 14.0, "lse", "static", False,
    )

    print(f"[2/5] Estimating INSID3 positional subspaces (B_noise, B_train, B_rand) & Talk2DINO ridge map...", flush=True)
    b_noise, noise_stats = estimate_insid3_noise_basis(args.dino_path, device, pos_rank=args.pos_rank, seed=args.seed)
    tr_fit = estimate_train_pos_basis_and_talk2dino(
        args.assets_root, args.dataset, args.pos_rank, args.train_fit_n, device, seed=args.seed,
    )
    # Check subspace overlap (mean squared principal cosine) between B_noise and B_train vs B_rand!
    subspace_overlap = {}
    for lvl in ("mid18", "last24"):
        s_nt = torch.linalg.svdvals(b_noise[lvl].t() @ tr_fit["b_train"][lvl])
        s_nr = torch.linalg.svdvals(b_noise[lvl].t() @ tr_fit["b_rand"])
        subspace_overlap[lvl] = {
            "noise_vs_train_mean_cos": round(float(s_nt.mean().item()), 4),
            "noise_vs_train_top3": [round(float(x), 4) for x in s_nt[:3]],
            "noise_vs_rand_mean_cos": round(float(s_nr.mean().item()), 4),
        }
    print("  INSID3 subspace overlap:", json.dumps(subspace_overlap), flush=True)

    zca_dict = {
        "cls": tr_fit["zca_cls"],
        "mid_raw": tr_fit["zca_mid_raw"],
        "last_raw": tr_fit["zca_last_raw"],
        "mid_noise": fit_debiased_mean_zca(args.assets_root, args.dataset, tr_fit["train_take"], "dpatch_mid", b_noise["mid18"], device),
        "mid_train": fit_debiased_mean_zca(args.assets_root, args.dataset, tr_fit["train_take"], "dpatch_mid", tr_fit["b_train"]["mid18"], device),
        "mid_rand": fit_debiased_mean_zca(args.assets_root, args.dataset, tr_fit["train_take"], "dpatch_mid", tr_fit["b_rand"], device),
        "last_noise": fit_debiased_mean_zca(args.assets_root, args.dataset, tr_fit["train_take"], "dpatch_last", b_noise["last24"], device),
        "last_train": fit_debiased_mean_zca(args.assets_root, args.dataset, tr_fit["train_take"], "dpatch_last", tr_fit["b_train"]["last24"], device),
        "last_rand": fit_debiased_mean_zca(args.assets_root, args.dataset, tr_fit["train_take"], "dpatch_last", tr_fit["b_rand"], device),
    }

    # Build pooled DINOv3 space embeddings for all unique val rows once.
    all_val_rows = sorted({store.row_of[n] for names in union_gal.values() for n in names} | set(q_pack["ref_rows"]))
    val_row_to_u = {r: i for i, r in enumerate(all_val_rows)}
    pooled_dino = compute_val_pooled_spaces(
        args.assets_root, args.dataset, all_val_rows, b_noise, tr_fit["b_train"], tr_fit["b_rand"], zca_dict, device,
    )

    raw_val_dir = assets.split_dir(args.assets_root, args.dataset, "raw", "val")
    val_ids = assets.read_index(raw_val_dir)
    if val_ids != store.ids:
        raise ValueError(f"Mismatched val asset indices between raw and global for {args.dataset}.")
    mm_val_last = assets.open_rows(raw_val_dir, "dpatch_last", len(val_ids))
    mm_val_mid = assets.open_rows(raw_val_dir, "dpatch_mid", len(val_ids))

    out = {
        "dataset": args.dataset,
        "run": args.run,
        "pos_rank": args.pos_rank,
        "topm": args.topm,
        "insid3_noise_stats": noise_stats,
        "insid3_train_stats": tr_fit["train_pos_stats"],
        "insid3_subspace_overlap": subspace_overlap,
        "protocols": {},
    }

    for pname, mask_ref in active_protocols(bench.dataset, "both"):
        print(f"\n[3/5] Building score matrices for protocol [{args.dataset}/{pname}] (mask_ref={mask_ref})...", flush=True)
        g_dict = bench.index_galleries if (bench.dataset == "fashioniq" and pname == "standard") else bench.galleries
        cat_packs = {}
        for cat, names in g_dict.items():
            q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
            u_pos = gal_u[cat]["pos"]
            take = torch.tensor([u_pos[n] for n in names], dtype=torch.long)
            g_rows = [store.row_of[n] for n in names]
            r_rows = [q_pack["ref_rows"][i] for i in q_idx]

            qv = q_pack["q_c"][q_idx].to(device)
            vr = q_pack["v_ref"][q_idx].to(device)
            gv = gal_u[cat]["vec"][take.to(device)]
            gam = q_pack["gamma"][q_idx].to(device)
            qb = gal_u[cat]["qb_bias"][take.to(device)].unsqueeze(0)
            b_ft = q_pack["b_ft"][q_idx]

            s_clip = qv @ gv.t()
            s_c = s_clip - 0.50 * qb
            prox = (vr @ gv.t()).clamp(0.0, 1.0)
            anneal = 1.0 - prox.pow(4)
            # Voronoi edit-progress ratio eta in [-1, 1] (clipped to [0, 1] for ReLU gate)
            qr = (qv * vr).sum(dim=-1, keepdim=True)
            eta = ((s_clip - (vr @ gv.t())) / (1.0 - qr).clamp_min(1e-4)).clamp(-1.0, 1.0)
            vor_relu = eta.clamp(0.0, 1.0)

            self_m = torch.as_tensor(r_rows, device=device).unsqueeze(1) == torch.as_tensor(g_rows, device=device).unsqueeze(0)
            rhub = store.hub_slice(r_rows, device)
            ghub = store.hub_slice(g_rows, device)
            p_wperp = orthogonal_complement_cosine(rhub, ghub).masked_fill(self_m, 0.0)
            s_p = s_c + gam * anneal * p_wperp

            ed_real, pp_real = compute_h2_ortho_components(qv, vr, gv, b_ft, self_m)
            s_e = s_c + 0.20 * ed_real + gam * anneal * pp_real

            # Pooled DINOv3 cosine matrices for this category.
            r_u = torch.tensor([val_row_to_u[r] for r in r_rows], dtype=torch.long)
            g_u = torch.tensor([val_row_to_u[r] for r in g_rows], dtype=torch.long)
            pooled_sims = {}
            for skey, emb in pooled_dino.items():
                sim_d = (emb[r_u].to(device) @ emb[g_u].to(device).t()).masked_fill(self_m, 0.0)
                pooled_sims[skey] = sim_d

            g_pos_map = {n: i for i, n in enumerate(names)}
            src_pos = torch.tensor([g_pos_map[bench.queries[i].reference] for i in q_idx], dtype=torch.long, device=device)
            tgt_pos = torch.tensor([g_pos_map[bench.queries[i].target] for i in q_idx], dtype=torch.long, device=device)
            grp_pos = None
            if bench.dataset == "cirr":
                grp_pos = torch.tensor(
                    [[g_pos_map[m] for m in bench.queries[i].group if m != bench.queries[i].reference] for i in q_idx],
                    dtype=torch.long, device=device,
                )

            cat_packs[cat] = {
                "q_idx": q_idx, "names": names, "g_pos": g_pos_map,
                "g_rows": g_rows, "r_rows": r_rows,
                "row_ar": torch.arange(len(q_idx), dtype=torch.long, device=device),
                "col_ar": torch.arange(len(names), dtype=torch.long, device=device).unsqueeze(0),
                "src_pos": src_pos, "tgt_pos": tgt_pos, "grp_pos": grp_pos,
                "C": s_c, "S_P": s_p, "S_E": s_e,
                "gam": gam, "anneal": anneal, "vor_relu": vor_relu, "prox": prox, "self_m": self_m,
                "p_wperp": p_wperp, "pooled": pooled_sims,
                "words": [q_pack["word_lists"][i] for i in q_idx],
            }

        # -------------------- PART 1 --------------------
        print(f"[4/5] Running Part 1: Same-Query Conflict & Reachable Upper Bounds [{pname}]...", flush=True)
        part1 = compute_part1_conflict_bounds(bench, cat_packs, mask_ref, seed=args.seed)

        # -------------------- PART 2A (Global / Pooled Spaces + Strict Controls) --------------------
        print(f"[5/5] Running Part 2: Frozen DINOv3 Multi-Space Audit [{pname}]...", flush=True)
        base_m, base_recs = eval_score_dict(bench, cat_packs, lambda p: p["C"], mask_ref)
        part2a = {"00_pure_clip_C": {"metrics": base_m, "trans": transition_stats(base_recs, base_recs, args.dataset)}}

        def _reg_2a(label, fn):
            m, recs = eval_score_dict(bench, cat_packs, fn, mask_ref)
            part2a[label] = {"metrics": m, "trans": transition_stats(base_recs, recs, args.dataset)}

        # Test under BOTH official V3.1 gate (gam * anneal) AND Voronoi ReLU gate (gam * vor_relu).
        # Crucially include Constant replacement (both unit & RMS-matched to cls_zca) & Matched-bin Shuffled!
        for gname, gkey in (("ann4", "anneal"), ("vorRelu", "vor_relu")):
            _reg_2a(f"{gname}__CTRL_const_1", lambda p, gk=gkey: p["C"] + p["gam"] * p[gk] * (1.0 - p["self_m"].float()))
            _reg_2a(
                f"{gname}__CTRL_const_rms",
                lambda p, gk=gkey: p["C"] + p["gam"] * p[gk] * (
                    float(p["pooled"]["cls_zca"][~p["self_m"]].square().mean().sqrt().item()) * (1.0 - p["self_m"].float())
                ),
            )
            _reg_2a(f"{gname}__A0_wperp_v31", lambda p, gk=gkey: p["C"] + p["gam"] * p[gk] * p["p_wperp"])
            for skey in (
                "cls_raw", "cls_zca",
                "mid18_raw", "mid18_zca", "mid18_insid3_noise", "mid18_insid3_train", "mid18_rand",
                "last24_raw", "last24_zca", "last24_insid3_noise", "last24_insid3_train", "last24_rand",
            ):
                _reg_2a(f"{gname}__{skey}", lambda p, gk=gkey, sk=skey: p["C"] + p["gam"] * p[gk] * p["pooled"][sk])
            # Matched-bin shuffled control on best candidate (last24_insid3_noise)
            shuf_cache = {
                cat: matched_bin_shuffle(p["pooled"]["last24_insid3_noise"], p["prox"], p["self_m"], seed=args.seed)
                for cat, p in cat_packs.items()
            }
            _reg_2a(
                f"{gname}__CTRL_matched_shuf_last24",
                lambda p, gk=gkey, sc=shuf_cache: p["C"] + p["gam"] * p[gk] * sc[bench.queries[p["q_idx"][0]].category],
            )

        # -------------------- PART 2B (Full 441-Patch Spaces: Raw vs INSID3 vs Rand, L24 vs L18, TRAIL & Talk2DINO)
        part2b = {}
        patch_configs = [
            ("L24_raw", mm_val_last, None, tr_fit["w_c2d_last"]),
            ("L24_INSID3_noise", mm_val_last, b_noise["last24"], tr_fit["w_c2d_last"]),
            ("L24_INSID3_train", mm_val_last, tr_fit["b_train"]["last24"], tr_fit["w_c2d_last"]),
            ("L24_CTRL_rand", mm_val_last, tr_fit["b_rand"], tr_fit["w_c2d_last"]),
            ("L18_INSID3_noise", mm_val_mid, b_noise["mid18"], tr_fit["w_c2d_mid"]),
        ]
        # Skip duplicate 441-patch runs on FIQ combiner if already computed on standard? No, combiner has
        # different shortlist & mask_ref=True so computing cleanly per protocol keeps protocols 100% independent.
        for cfg_name, mm_p, b_proj, w_map in patch_configs:
            cat_patch = {}
            for cat, p in cat_packs.items():
                cat_patch[cat] = compute_patch_space_features_topm(
                    bench, cat, p, mm_p, b_proj, w_map, p["words"],
                    args.topm, mask_ref, device, seed=args.seed,
                )

            def _reg_2b(sub_label, fn):
                m, recs = eval_score_dict(bench, cat_packs, fn, mask_ref)
                part2b[f"{cfg_name}__{sub_label}"] = {
                    "metrics": m, "trans": transition_stats(base_recs, recs, args.dataset),
                }

            # Fixed moderate weight w_patch = 0.08 (and also gamma-scaled) — zero tuning!
            for w_tag, w_fn in (("g_ann4", lambda p: p["gam"] * p["anneal"]), ("w008", lambda p: 0.08)):
                _reg_2b(f"{w_tag}__B1_chamfer", lambda p, wf=w_fn, cp=cat_patch: p["C"] + wf(p) * cp[bench.queries[p["q_idx"][0]].category]["chamfer_mean"])
                _reg_2b(f"{w_tag}__B2_pres_top60", lambda p, wf=w_fn, cp=cat_patch: p["C"] + wf(p) * cp[bench.queries[p["q_idx"][0]].category]["pres_top60"])
            # B3: TRAIL Preservation-vs-Lock (linear & quadratic clone penalty!)
            _reg_2b(
                "w008__B3_trail_nonlinear_top60_minus_bot15sq",
                lambda p, cp=cat_patch: p["C"] + 0.08 * cp[bench.queries[p["q_idx"][0]].category]["trail_nonlinear"],
            )
            for alpha_lock in (0.5, 1.0, 1.5):
                _reg_2b(
                    f"w008__B3_trail_top60_minus_{alpha_lock:.1f}_bot15",
                    lambda p, al=alpha_lock, cp=cat_patch: p["C"] + 0.08 * (
                        cp[bench.queries[p["q_idx"][0]].category]["pres_top60"]
                        - al * cp[bench.queries[p["q_idx"][0]].category]["lock_bot15"]
                    ),
                )
            # B4: Talk2DINO text-to-DINO-patch (Real complement, Real comp-minus-edit, Reversed mask, Shuffled text)
            _reg_2b("w008__B4_t2d_comp_REAL", lambda p, cp=cat_patch: p["C"] + 0.08 * cp[bench.queries[p["q_idx"][0]].category]["t2d_comp_real"])
            _reg_2b(
                "w008__B4_t2d_comp_minus_edit_REAL",
                lambda p, cp=cat_patch: p["C"] + 0.08 * (
                    cp[bench.queries[p["q_idx"][0]].category]["t2d_comp_real"]
                    - cp[bench.queries[p["q_idx"][0]].category]["t2d_edit_real"]
                ),
            )
            _reg_2b("w008__B4_t2d_REV_ctrl", lambda p, cp=cat_patch: p["C"] + 0.08 * cp[bench.queries[p["q_idx"][0]].category]["t2d_comp_rev"])
            _reg_2b("w008__B4_t2d_SHUF_ctrl", lambda p, cp=cat_patch: p["C"] + 0.08 * cp[bench.queries[p["q_idx"][0]].category]["t2d_comp_shuf"])

        out["protocols"][pname] = {
            "part1_conflict_bounds": part1,
            "part2a_pooled_dino_spaces": part2a,
            "part2b_patch441_dino_spaces": part2b,
        }

        # Print concise human-readable report
        print(f"\n================ [{args.dataset} / {pname}] PART 1: Conflict Bounds ================", flush=True)
        print("Fixed:", json.dumps(part1["fixed_baselines"], indent=2), flush=True)
        print("Bounds:", json.dumps(part1["upper_bounds"], indent=2), flush=True)
        print("Breakdown:", json.dumps(part1["conflict_breakdown"], indent=2), flush=True)
        print(f"\n================ [{args.dataset} / {pname}] PART 2A: Pooled DINO Spaces ================", flush=True)
        for k, v in part2a.items():
            print(f"  {k:40s} | {v['metrics']} | {v['trans']}", flush=True)
        print(f"\n================ [{args.dataset} / {pname}] PART 2B: 441-Patch DINO Spaces ================", flush=True)
        for k, v in part2b.items():
            print(f"  {k:52s} | {v['metrics']} | {v['trans']}", flush=True)

    out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    write_json(out_dir / "summary.json", out)
    print(f"\nAll done in {out['elapsed_sec']}s -> {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
