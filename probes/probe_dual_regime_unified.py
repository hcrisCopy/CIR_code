"""Unified Dual-Regime Diagnostic Probe across CIRR, FashionIQ, and Shoes.

Tests whether ONE single dataset-agnostic formulation combining the two causally
verified signals — (1) single-vector train-ZCA frozen DINOv3 visual preservation S_P,
and (2) CLIP instruction-subspace B(T) edit-execution verification S_E — can
simultaneously hold firm and beat both pure CLIP and V3.1 across ALL benchmarks.

Tests four clean, zero-leakage mechanisms with strict counterfactual controls:
  Group A (M1): Dual Complementary Proximity Partition
      S(q, j) = C(q, j) + a_P * (1 - pi(r, j)) * S_P^ZCA(r, j) + a_E * pi(r, j) * S_E^{B(T)}(q, j)
      Audited against: B_SHUF, B_RAND, CTRL_const_1, CTRL_shuf_dino, const-pi, and (1-pi)*S_E!
  Group B (M2): Top-M Shortlist-Localized S_E (+ Proximity Gating) + Global S_P^ZCA
      Audited against: B_SHUF and B_RAND.
  Group C (M3): Query-Intrinsic Regime Geometry Distribution & Closed-Form Routing
      Measures 6 zero-label query-observable geometric cues (twin crowding in gallery &
      Top-10 retrieved pool, edit shift, B(T) subspace energy, CLIP Top1-Top5 margin),
      checks separation between S_E-wins vs S_P-wins queries for paper Figure 2, and
      audits closed-form routing against a PERMUTED-lambda(q) counterfactual control.
  Group D (M4): Training-Paradigm Stop-Gradient `loss_gate` Simulation (train -> val)
      Fits decoupled dual-constraint calibration gates strictly on the train split via
      in-batch InfoNCE (exact `model_v21.py` stop-gradient paradigm with text_eos.detach()),
      evaluating both in-domain val and saving domain-invariant geometric gate weights for
      cross-dataset zero-shot transfer verification.

Outputs strictly to `../CIR_data/analysis/probe_dual_regime_unified/<dataset>/`.

Examples (run from CIR_code/):
  python probes/probe_dual_regime_unified.py --dataset cirr --run cirr-v31-final --clean
  python probes/probe_dual_regime_unified.py --dataset fashioniq --run fiq-v31-final --clean
  python probes/probe_dual_regime_unified.py --dataset shoes --run shoes-v31-final --clean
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import assets
from data import load_split
from data_v2 import OnlineImageRowDataset, V2SplitStore
from eval_v2 import active_protocols, compute_train_qb_biases, encode_unique_gallery, load_v2_checkpoint
from model_v2 import orthogonal_complement_cosine
from runtime import write_json


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=["cirr", "fashioniq", "shoes"])
    p.add_argument("--run", required=True)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-rank", type=int, default=8, help="Orthonormal rank for instruction subspace B(T).")
    p.add_argument("--zca-eps", type=float, default=0.05, help="Train-only ZCA shrinkage epsilon.")
    p.add_argument("--train-gate-n", type=int, default=4096, help="Train queries for M4 loss_gate simulation.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    p.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    p.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis/probe_dual_regime_unified"))
    p.add_argument("--clip-path", type=Path, default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    p.add_argument("--clean", action="store_true")
    return p.parse_args()


# --------------------------------------------------------------------------- ZCA & B(T) Utilities
def fit_train_cls_zca(assets_root, dataset, eps=0.05):
    """Fit single-vector ZCA whitening strictly on train global/train/cls.f16 (zero val leakage)."""
    tr_dir = assets.split_dir(assets_root, dataset, "global", "train")
    tr_ids = assets.read_index(tr_dir)
    x = F.normalize(torch.from_numpy(np.array(assets.open_rows(tr_dir, "cls", len(tr_ids)), dtype=np.float32)), dim=-1)
    mu = x.mean(dim=0, keepdim=True)
    xc = x - mu
    cov = (xc.t() @ xc) / max(1, x.shape[0] - 1)
    evals, evecs = torch.linalg.eigh(cov.double())
    evals = evals.clamp_min(0.0)
    lam = float(eps) * float(evals.mean().item())
    inv_sqrt = (evals + lam).rsqrt()
    w = (evecs * inv_sqrt.unsqueeze(0)) @ evecs.t()
    return mu.squeeze(0).float(), w.float()


def apply_zca(x, mu, w):
    return F.normalize((x.float() - mu.to(x.device)) @ w.to(x.device), dim=-1)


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


def build_random_matched_bases(ranks, dim, max_rank, seed=42):
    """Build random orthonormal bases with identical per-query rank distribution as B(T)."""
    gen = torch.Generator().manual_seed(seed)
    n_q = int(ranks.shape[0])
    out = torch.zeros((n_q, dim, max_rank), dtype=torch.float32)
    for i in range(n_q):
        r = int(ranks[i].item())
        mat = torch.randn((dim, r), generator=gen, dtype=torch.float32)
        q_mat, _ = torch.linalg.qr(mat, mode="reduced")
        out[i, :, :r] = q_mat
    return out


@torch.inference_mode()
def encode_queries_pack(model, store, queries, device, batch_size, num_workers, image_paths, max_rank):
    """Encode queries once, returning q_c, v_ref, gamma, text_eos, B(T), and ranks."""
    ref_rows = [store.row_of[q.reference] for q in queries]
    ds = OnlineImageRowDataset(store, image_paths, ref_rows)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    q_l, vr_l, gm_l, b_l, r_l, eos_l = [], [], [], [], [], []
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
        q_l.append(F.normalize(q_c.float(), dim=-1).cpu())
        vr_l.append(F.normalize(v_ref.float(), dim=-1).cpu())
        gm_l.append(gam.float().cpu())
        eos_l.append(F.normalize(teos.float(), dim=-1).cpu())
        b_l.append(b_ft)
        r_l.append(r_ft)
    return {
        "q_c": torch.cat(q_l, dim=0),
        "v_ref": torch.cat(vr_l, dim=0),
        "gamma": torch.cat(gm_l, dim=0),
        "text_eos": torch.cat(eos_l, dim=0),
        "b_ft": torch.cat(b_l, dim=0),
        "r_ft": torch.cat(r_l, dim=0),
        "ref_rows": ref_rows,
    }


@torch.inference_mode()
def compute_subspace_edit_scores(qv, vr, gv, b_basis, self_mask, chunk=256):
    """Compute exact B(T) edit-execution scores: exec_dot, exec_cos, exec_smooth(tau), and pres_perp."""
    n_q, n_g = qv.shape[0], gv.shape[0]
    device = qv.device
    exec_dot = torch.empty((n_q, n_g), device=device, dtype=torch.float32)
    exec_cos = torch.empty((n_q, n_g), device=device, dtype=torch.float32)
    exec_sm15 = torch.empty((n_q, n_g), device=device, dtype=torch.float32)
    exec_sm25 = torch.empty((n_q, n_g), device=device, dtype=torch.float32)
    pres_perp = torch.empty((n_q, n_g), device=device, dtype=torch.float32)
    sub_ratio = torch.empty((n_q,), device=device, dtype=torch.float32)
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
        dq_full = qv[s:e] - vr[s:e]
        sub_ratio[s:e] = dq.norm(dim=-1) / dq_full.norm(dim=-1).clamp_min(eps)

        dq_n = F.normalize(dq, dim=-1, eps=eps)
        dot = torch.einsum("cr,cgr->cg", dq_n, dg)
        dg_sq = dg.square().sum(dim=-1)
        exec_dot[s:e] = dot
        exec_cos[s:e] = dot / dg_sq.clamp_min(eps).sqrt()
        exec_sm15[s:e] = dot / (dg_sq + 0.15 * 0.15).sqrt()
        exec_sm25[s:e] = dot / (dg_sq + 0.25 * 0.25).sqrt()

        par_rg = torch.einsum("cr,cgr->cg", r_p, g_p)
        r_perp_sq = (1.0 - r_p.square().sum(dim=-1)).clamp_min(eps)
        g_perp_sq = (1.0 - g_p.square().sum(dim=-1)).clamp_min(eps)
        pres_perp[s:e] = ((full_rg[s:e] - par_rg) / (r_perp_sq.sqrt().unsqueeze(1) * g_perp_sq.sqrt())).clamp(-1.0, 1.0)

    return {
        "exec_dot": exec_dot.masked_fill(self_mask, 0.0),
        "exec_cos": exec_cos.masked_fill(self_mask, 0.0),
        "exec_sm15": exec_sm15.masked_fill(self_mask, 0.0),
        "exec_sm25": exec_sm25.masked_fill(self_mask, 0.0),
        "pres_perp": pres_perp.masked_fill(self_mask, 0.0),
        "sub_ratio": sub_ratio,
    }


def shortlist_center(score_mat, base_mat, top_m, mask_ref, src_pos, row_ar):
    """Apply row-centered score_mat strictly inside Top-M candidates of base_mat (0 outside)."""
    n_q, n_g = base_mat.shape
    b = base_mat
    if mask_ref:
        b = base_mat.clone()
        b[row_ar, src_pos] = -1e10
    k = min(int(top_m), n_g)
    top_idx = torch.topk(b, k=k, dim=1).indices
    vals = score_mat.gather(1, top_idx)
    centered = vals - vals.mean(dim=1, keepdim=True)
    out = torch.zeros_like(score_mat)
    out.scatter_(1, top_idx, centered)
    return out


# --------------------------------------------------------------------------- Vectorized Exact Eval
def eval_score_dict(bench, cat_packs, score_fn, mask_ref):
    """Exact GPU-vectorized metrics matching official rank_query & summarize (handles Shoes ref==tgt)."""
    ds = bench.dataset
    all_gr, all_sr = [], []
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
        gr = (1 + beat.sum(dim=1))
        if mask_ref:
            # Match rank_query: if reference == target and reference is masked, rank = len(names).
            same_rt = (pack["src_pos"] == y_pos)
            if same_rt.any():
                gr = torch.where(same_rt, torch.full_like(gr, len(pack["names"])), gr)
        gr_np = gr.cpu().numpy()
        all_gr.append(gr_np)
        if ds == "cirr":
            grp_beat = beat.gather(1, pack["grp_pos"])
            sr_np = (1 + grp_beat.sum(dim=1)).cpu().numpy()
            all_sr.append(sr_np)
        elif ds == "fashioniq":
            cat_metrics[cat] = {
                "R@1": 100.0 * float((gr_np <= 1).mean()),
                "R@10": 100.0 * float((gr_np <= 10).mean()),
                "R@50": 100.0 * float((gr_np <= 50).mean()),
            }
    gr_all = np.concatenate(all_gr, axis=0)
    if ds == "cirr":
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
        m["Avg"] = round(0.5 * (m["R@5"] + m["Rs@1"]), 2)
        return m, {"gr": gr_all, "sr": sr_all}
    if ds == "shoes":
        m = {
            "R@1": round(100.0 * float((gr_all <= 1).mean()), 2),
            "R@10": round(100.0 * float((gr_all <= 10).mean()), 2),
            "R@50": round(100.0 * float((gr_all <= 50).mean()), 2),
        }
        m["Avg"] = round((m["R@1"] + m["R@10"] + m["R@50"]) / 3.0, 2)
        return m, {"gr": gr_all, "sr": None}
    r10 = float(np.mean([v["R@10"] for v in cat_metrics.values()]))
    r50 = float(np.mean([v["R@50"] for v in cat_metrics.values()]))
    m = {"R@10": round(r10, 2), "R@50": round(r50, 2), "Avg": round(0.5 * (r10 + r50), 2)}
    return m, {"gr": gr_all, "sr": None}


def primary_hit_vec(ds, recs):
    if ds == "cirr":
        return (recs["gr"] <= 5).astype(np.int32) + (recs["sr"] == 1).astype(np.int32)
    if ds == "shoes":
        return (recs["gr"] <= 1).astype(np.int32) + (recs["gr"] <= 10).astype(np.int32) + (recs["gr"] <= 50).astype(np.int32)
    return (recs["gr"] <= 10).astype(np.int32) + (recs["gr"] <= 50).astype(np.int32)


# --------------------------------------------------------------------------- M3 Geometry Features
def compute_query_geometry_cues(pack, mask_ref):
    """Compute 6 purely query-observable, zero-label geometric cues per query [N_q, 6]."""
    c_mat = pack["C"]
    prox = pack["prox"]
    dino = pack["dino_zca"]
    self_m = pack["self_m"]
    qv = pack["qv"]
    vr = pack["vr"]

    # Mask self reference from neighborhood crowding calculations.
    prox_m = prox.masked_fill(self_m, -1e4)
    dino_m = dino.masked_fill(self_m, -1e4)
    c_m = c_mat.masked_fill(self_m, -1e4) if mask_ref else c_mat

    crowd_clip_top5 = torch.topk(prox_m, k=min(5, prox_m.shape[1]), dim=1).values.mean(dim=1)
    crowd_dino_top5 = torch.topk(dino_m, k=min(5, dino_m.shape[1]), dim=1).values.mean(dim=1)

    top10_idx = torch.topk(c_m, k=min(10, c_m.shape[1]), dim=1).indices
    crowd_ret_top10 = prox.gather(1, top10_idx).mean(dim=1)
    crowd_ret_dino10 = dino.gather(1, top10_idx).mean(dim=1)

    top5_c = torch.topk(c_m, k=min(5, c_m.shape[1]), dim=1).values
    sim_margin = top5_c[:, 0] - top5_c[:, -1]

    edit_shift = 1.0 - (qv * vr).sum(dim=-1).clamp(-1.0, 1.0)
    sub_ratio = pack["sub_real"]["sub_ratio"]

    # Stack exact 6 domain-invariant cues:
    #   [crowd_clip_top5, crowd_dino_top5, crowd_ret_top10, crowd_ret_dino10, edit_shift, sub_ratio]
    feats = torch.stack([
        crowd_clip_top5, crowd_dino_top5, crowd_ret_top10, crowd_ret_dino10, edit_shift, sub_ratio,
    ], dim=1)
    return {
        "feats": feats,
        "names": ["crowd_clip_top5", "crowd_dino_top5", "crowd_ret_top10", "crowd_ret_dino10", "edit_shift", "sub_ratio"],
        "sim_margin": sim_margin,
    }


# --------------------------------------------------------------------------- M4 Train-Only Gate Sim
def simulate_train_loss_gate(model, args, zca_mu, zca_w, device):
    """Fit decoupled dual-constraint gates strictly on train split (zero val leakage)."""
    tr_bench = load_split(args.data_root, args.dataset, "train", 0, show_progress=False, combiner_training=True)
    tr_store = V2SplitStore(
        args.assets_root, args.dataset, "train",
        need_clip_cache=False, need_dino_cls=True, need_hub=False, basis="static",
    )
    rng = np.random.default_rng(args.seed)
    n_tot = len(tr_bench.queries)
    take = rng.choice(n_tot, size=min(args.train_gate_n, n_tot), replace=False)
    sub_q = [tr_bench.queries[int(i)] for i in take]

    # Encode train queries (ref + text + B(T)) and unique train targets once.
    q_tr = encode_queries_pack(
        model, tr_store, sub_q, device, args.batch_size, args.num_workers, tr_bench.image_paths, args.max_rank,
    )
    tgt_rows = [tr_store.row_of[q.target] for q in sub_q]
    uniq_tgt = sorted(set(tgt_rows))
    t_pos = {r: i for i, r in enumerate(uniq_tgt)}
    ds_t = OnlineImageRowDataset(tr_store, tr_bench.image_paths, uniq_tgt)
    ld_t = DataLoader(ds_t, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    vt_l = []
    with torch.inference_mode():
        for batch in tqdm(ld_t, desc="Encoding train targets (M4)", leave=False):
            px = batch["pixel"].to(device, dtype=torch.bfloat16, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                vt, _ = model.encode_gallery_batch(pixel_values=px)
            vt_l.append(F.normalize(vt.float(), dim=-1).cpu())
    vt_u = torch.cat(vt_l, dim=0)
    vt_all = vt_u[torch.tensor([t_pos[r] for r in tgt_rows], dtype=torch.long)]

    # Precompute ZCA DINO for train refs & targets.
    dino_all = apply_zca(tr_store.dino_cls, zca_mu, zca_w).cpu()
    dr_all = dino_all[torch.tensor(q_tr["ref_rows"], dtype=torch.long)]
    dt_all = dino_all[torch.tensor(tgt_rows, dtype=torch.long)]

    n = len(sub_q)
    # Clone out of inference_mode so autograd can differentiate through loss_gate.
    qv_all = q_tr["q_c"].clone()
    vr_all = q_tr["v_ref"].clone()
    vt_all = vt_all.clone()
    dr_all = dr_all.clone()
    dt_all = dt_all.clone()
    teos_all = q_tr["text_eos"].clone()
    b_all = q_tr["b_ft"].clone()
    r_row_t = torch.tensor(q_tr["ref_rows"], dtype=torch.long)
    t_row_t = torch.tensor(tgt_rows, dtype=torch.long)
    scale_val = float(model.scale.detach().float().item())

    # Fit two decoupled stop-gradient calibration heads using exact in-batch InfoNCE (`loss_gate`)
    # over two regimes: full batch (B=128) and hard top-16 boundary (`gate_topk=16`).
    # Architecture:
    #   - scalar_gate: 2 global non-negative weights (alpha_P, alpha_E)
    #   - text_gate:   tiny linear(1024 -> 2) on text_eos.detach() (exact V3.1 style extended to 2 spaces)
    fitted = {}
    for mode_name, topk_gate, use_prox_pi, edit_kind in [
        ("fullB_pi2_sm25", 0, 2.0, "sm25"),
        ("top16_pi2_sm25", 16, 2.0, "sm25"),
        ("top16_pi2_edot", 16, 2.0, "edot"),
        ("top16_raw_ecos", 16, 0.0, "ecos"),
    ]:
        torch.manual_seed(args.seed)
        a_p_logit = nn.Parameter(torch.tensor(-1.5, device=device))  # softplus/sigmoid -> ~0.045
        a_e_logit = nn.Parameter(torch.tensor(-1.5, device=device))
        text_head = nn.Linear(teos_all.shape[1], 2, device=device)
        nn.init.zeros_(text_head.weight)
        nn.init.constant_(text_head.bias, -1.5)

        opt_s = torch.optim.AdamW([a_p_logit, a_e_logit], lr=0.05, weight_decay=0.0)
        opt_t = torch.optim.AdamW(text_head.parameters(), lr=3e-3, weight_decay=1e-2)

        bs = 128
        for ep in range(8):
            perm = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed + ep))
            for s in range(0, n - bs + 1, bs):
                idx = perm[s:s + bs]
                qv = qv_all[idx].to(device)
                vr = vr_all[idx].to(device)
                vt = vt_all[idx].to(device)
                dr = dr_all[idx].to(device)
                dt = dt_all[idx].to(device)
                te = teos_all[idx].to(device)
                bb = b_all[idx].to(device)
                rr = r_row_t[idx].to(device)
                tr = t_row_t[idx].to(device)

                eye = torch.eye(bs, dtype=torch.bool, device=device)
                dup_t = (tr.unsqueeze(1) == tr.unsqueeze(0)) & (~eye)
                dup_r = (tr.unsqueeze(1) == rr.unsqueeze(0))
                self_m = (rr.unsqueeze(1) == tr.unsqueeze(0))

                sim_qt = qv @ vt.t()
                sim_qr = qv @ vr.t()
                prox = (vr @ vt.t()).clamp(0.0, 1.0)
                s_p = ((1.0 - prox.pow(4)) * (dr @ dt.t())).masked_fill(self_m, 0.0)

                q_p = torch.einsum("bd,bdr->br", qv, bb)
                r_p = torch.einsum("bd,bdr->br", vr, bb)
                g_p = torch.einsum("gd,bdr->bgr", vt, bb)
                dq_n = F.normalize(q_p - r_p, dim=-1, eps=1e-6)
                dg = g_p - r_p.unsqueeze(1)
                dot = torch.einsum("br,bgr->bg", dq_n, dg)
                dg_sq = dg.square().sum(dim=-1)
                if edit_kind == "edot":
                    s_e_raw = dot
                elif edit_kind == "ecos":
                    s_e_raw = dot / dg_sq.clamp_min(1e-6).sqrt()
                else:
                    s_e_raw = dot / (dg_sq + 0.25 * 0.25).sqrt()
                if use_prox_pi > 0.0:
                    s_e = (prox.pow(use_prox_pi) * s_e_raw).masked_fill(self_m, 0.0)
                else:
                    s_e = s_e_raw.masked_fill(self_m, 0.0)

                labels = torch.arange(bs, device=device)
                if topk_gate > 0:
                    neg_clip = sim_qt.masked_fill(eye | dup_t, float("-inf"))
                    k_sel = min(topk_gate, bs - 1)
                    top_idx = torch.topk(neg_clip, k_sel, dim=-1).indices
                    sel = torch.cat([labels.unsqueeze(1), top_idx], dim=1)
                    valid_sel = torch.cat([
                        torch.ones((bs, 1), dtype=torch.bool, device=device),
                        torch.isfinite(neg_clip.gather(1, top_idx)),
                    ], dim=1)
                    b_base = sim_qt.gather(1, sel)
                    b_sp = s_p.gather(1, sel)
                    b_se = s_e.gather(1, sel)
                    lbl = torch.zeros(bs, dtype=torch.long, device=device)

                    # Update scalar gate
                    opt_s.zero_grad()
                    ap = 0.25 * torch.sigmoid(a_p_logit)
                    ae = 0.30 * torch.sigmoid(a_e_logit)
                    logits_s = ((b_base + ap * b_sp + ae * b_se) * scale_val).masked_fill(~valid_sel, float("-inf"))
                    loss_s = F.cross_entropy(logits_s, lbl, label_smoothing=0.05)
                    loss_s.backward()
                    opt_s.step()

                    # Update text gate
                    opt_t.zero_grad()
                    gt = text_head(te)
                    ap_t = 0.25 * torch.sigmoid(gt[:, 0:1])
                    ae_t = 0.30 * torch.sigmoid(gt[:, 1:2])
                    logits_t = ((b_base + ap_t * b_sp + ae_t * b_se) * scale_val).masked_fill(~valid_sel, float("-inf"))
                    loss_t = F.cross_entropy(logits_t, lbl, label_smoothing=0.05)
                    loss_t.backward()
                    opt_t.step()
                else:
                    valid_q2t = torch.cat([~dup_t, ~dup_r], dim=1)
                    opt_s.zero_grad()
                    ap = 0.25 * torch.sigmoid(a_p_logit)
                    ae = 0.30 * torch.sigmoid(a_e_logit)
                    fused_s = torch.cat([sim_qt + ap * s_p + ae * s_e, sim_qr], dim=1) * scale_val
                    loss_s = F.cross_entropy(fused_s.masked_fill(~valid_q2t, float("-inf")), labels, label_smoothing=0.05)
                    loss_s.backward()
                    opt_s.step()

                    opt_t.zero_grad()
                    gt = text_head(te)
                    ap_t = 0.25 * torch.sigmoid(gt[:, 0:1])
                    ae_t = 0.30 * torch.sigmoid(gt[:, 1:2])
                    fused_t = torch.cat([sim_qt + ap_t * s_p + ae_t * s_e, sim_qr], dim=1) * scale_val
                    loss_t = F.cross_entropy(fused_t.masked_fill(~valid_q2t, float("-inf")), labels, label_smoothing=0.05)
                    loss_t.backward()
                    opt_t.step()

        fitted[mode_name] = {
            "alpha_P": round(float((0.25 * torch.sigmoid(a_p_logit)).item()), 4),
            "alpha_E": round(float((0.30 * torch.sigmoid(a_e_logit)).item()), 4),
            "text_head": text_head.eval(),
            "use_prox_pi": use_prox_pi,
            "edit_kind": edit_kind,
        }
    return fitted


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

    print(f"\n[1/4] Fitting train-only cls_zca & encoding val ({args.dataset}/{args.run})...", flush=True)
    zca_mu, zca_w = fit_train_cls_zca(args.assets_root, args.dataset, eps=args.zca_eps)
    val_dino_zca = apply_zca(store.dino_cls, zca_mu, zca_w).to(device)

    q_pack = encode_queries_pack(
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

    # Precompute shuffled & random B(T) bases per query (deterministic seed=42).
    rng = np.random.default_rng(args.seed)
    shuf_perm = torch.from_numpy(rng.permutation(len(bench.queries))).long()
    b_shuf_all = q_pack["b_ft"][shuf_perm]
    b_rand_all = build_random_matched_bases(q_pack["r_ft"], q_pack["q_c"].shape[1], args.max_rank, seed=args.seed + 7)

    print(f"[2/4] Simulating train-only stop-gradient `loss_gate` (M4, N={args.train_gate_n})...", flush=True)
    m4_fitted = simulate_train_loss_gate(model, args, zca_mu, zca_w, device)
    print("  M4 train-fitted scalar gates:", {
        k: (v["alpha_P"], v["alpha_E"]) for k, v in m4_fitted.items()
    }, flush=True)

    summary_out = {
        "dataset": args.dataset,
        "run": args.run,
        "m4_train_fitted_scalars": {
            k: {"alpha_P": v["alpha_P"], "alpha_E": v["alpha_E"]} for k, v in m4_fitted.items()
        },
        "protocols": {},
    }

    for pname, mask_ref in active_protocols(bench.dataset, "both"):
        print(f"\n[3/4] Building unified matrices & geometry cues [{args.dataset}/{pname}]...", flush=True)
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
            teos = q_pack["text_eos"][q_idx].to(device)
            qb = gal_u[cat]["qb_bias"][take.to(device)].unsqueeze(0)

            s_c = (qv @ gv.t()) - 0.50 * qb
            prox = (vr @ gv.t()).clamp(0.0, 1.0)
            ann4 = 1.0 - prox.pow(4)
            self_m = torch.as_tensor(r_rows, device=device).unsqueeze(1) == torch.as_tensor(g_rows, device=device).unsqueeze(0)

            rhub = store.hub_slice(r_rows, device)
            ghub = store.hub_slice(g_rows, device)
            p_wperp = orthogonal_complement_cosine(rhub, ghub).masked_fill(self_m, 0.0)

            r_t = torch.tensor(r_rows, dtype=torch.long, device=device)
            g_t = torch.tensor(g_rows, dtype=torch.long, device=device)
            dino_zca = (val_dino_zca[r_t] @ val_dino_zca[g_t].t()).masked_fill(self_m, 0.0)
            g_shuf = g_t[torch.from_numpy(rng.permutation(len(g_rows))).to(device)]
            dino_shuf = (val_dino_zca[r_t] @ val_dino_zca[g_shuf].t()).masked_fill(self_m, 0.0)
            dino_rms = float(dino_zca.pow(2).mean().sqrt().item())

            sub_real = compute_subspace_edit_scores(qv, vr, gv, q_pack["b_ft"][q_idx], self_m)
            sub_shuf = compute_subspace_edit_scores(qv, vr, gv, b_shuf_all[q_idx], self_m)
            sub_rand = compute_subspace_edit_scores(qv, vr, gv, b_rand_all[q_idx], self_m)

            g_pos_map = {n: i for i, n in enumerate(names)}
            src_pos = torch.tensor([g_pos_map[bench.queries[i].reference] for i in q_idx], dtype=torch.long, device=device)
            tgt_pos = torch.tensor([g_pos_map[bench.queries[i].target] for i in q_idx], dtype=torch.long, device=device)
            grp_pos = None
            if bench.dataset == "cirr":
                grp_pos = torch.tensor(
                    [[g_pos_map[m] for m in bench.queries[i].group if m != bench.queries[i].reference] for i in q_idx],
                    dtype=torch.long, device=device,
                )

            pack = {
                "q_idx": q_idx, "names": names, "g_pos": g_pos_map,
                "row_ar": torch.arange(len(q_idx), dtype=torch.long, device=device),
                "col_ar": torch.arange(len(names), dtype=torch.long, device=device).unsqueeze(0),
                "src_pos": src_pos, "tgt_pos": tgt_pos, "grp_pos": grp_pos,
                "qv": qv, "vr": vr, "gv": gv, "gam": gam, "teos": teos,
                "C": s_c, "prox": prox, "ann4": ann4, "self_m": self_m,
                "p_wperp": p_wperp, "dino_zca": dino_zca, "dino_shuf": dino_shuf, "dino_rms": dino_rms,
                "sub_real": sub_real, "sub_shuf": sub_shuf, "sub_rand": sub_rand,
            }
            pack["geom"] = compute_query_geometry_cues(pack, mask_ref)
            # Precompute Top-50 centered shortlist edit bonuses (REAL, SHUF, RAND).
            for tag_s, sd in [("real", sub_real), ("shuf", sub_shuf), ("rand", sub_rand)]:
                for ek in ("exec_cos", "exec_sm25", "exec_dot"):
                    pack[f"top50_{tag_s}_{ek}"] = shortlist_center(sd[ek], s_c, 50, mask_ref, src_pos, pack["row_ar"])
                    pack[f"top50_{tag_s}_{ek}_pi2"] = shortlist_center(
                        prox.pow(2) * sd[ek], s_c, 50, mask_ref, src_pos, pack["row_ar"]
                    )
            cat_packs[cat] = pack

        print(f"[4/4] Evaluating Groups A–D + strict counterfactual controls [{pname}]...", flush=True)
        res = {}

        def _reg(name, fn):
            m, recs = eval_score_dict(bench, cat_packs, fn, mask_ref)
            res[name] = m
            print(f"  {name:48s} | {m}", flush=True)
            return recs

        # ---------------- Baselines ----------------
        rec_c = _reg("00_pure_clip_C", lambda p: p["C"])
        rec_v31 = _reg("01_v31_official_wperp", lambda p: p["C"] + p["gam"] * p["ann4"] * p["p_wperp"])
        rec_sp = _reg("02_cls_zca_gam_ann4", lambda p: p["C"] + p["gam"] * p["ann4"] * p["dino_zca"])
        _reg("02b_cls_zca_fixed_006_ann4", lambda p: p["C"] + 0.06 * p["ann4"] * p["dino_zca"])
        _reg("02c_cls_zca_fixed_008_ann4", lambda p: p["C"] + 0.08 * p["ann4"] * p["dino_zca"])
        rec_se = _reg("03_S_E_H2_full_ortho_REAL", lambda p: p["C"] + 0.20 * p["sub_real"]["exec_dot"] + p["gam"] * p["ann4"] * p["sub_real"]["pres_perp"])

        # ---------------- Group A (M1): Dual Complementary Proximity Partition ----------------
        # Formula: C + gam * (1 - prox^4) * cls_zca + a_E * prox^k * S_E^{B(T)}
        print("\n--- Group A (M1): Dual Complementary Proximity Partition ---", flush=True)
        for k_pi in (1, 2, 4):
            for ek, a_list in [
                ("exec_dot", (0.15, 0.25, 0.35)),
                ("exec_sm25", (0.08, 0.14, 0.20)),
                ("exec_sm15", (0.08, 0.14)),
                ("exec_cos", (0.06, 0.10)),
            ]:
                for ae in a_list:
                    _reg(
                        f"M1_gamZCA_pi{k_pi}_{ek}_a{ae:.2f}",
                        lambda p, k=k_pi, e=ek, a=ae: (
                            p["C"] + p["gam"] * p["ann4"] * p["dino_zca"] + a * p["prox"].pow(k) * p["sub_real"][e]
                        ),
                    )
        # Also test fully unified (NO gam!) fixed-alpha symmetric partition
        for ae in (0.14, 0.20, 0.28):
            _reg(
                f"M1_NOgam_aP006_pi2_sm25_aE{ae:.2f}",
                lambda p, a=ae: (
                    p["C"] + 0.06 * p["ann4"] * p["dino_zca"] + a * p["prox"].pow(2) * p["sub_real"]["exec_sm25"]
                ),
            )
            _reg(
                f"M1_NOgam_aP006_pi2_edot_aE{ae:.2f}",
                lambda p, a=ae: (
                    p["C"] + 0.06 * p["ann4"] * p["dino_zca"] + a * p["prox"].pow(2) * p["sub_real"]["exec_dot"]
                ),
            )
        # DINO-proximity gating: pi_D = clip(dino_zca, 0, 1)^2
        for ae in (0.14, 0.25):
            _reg(
                f"M1_gamZCA_piDINO2_sm25_a{ae:.2f}",
                lambda p, a=ae: (
                    p["C"] + p["gam"] * p["ann4"] * p["dino_zca"] + a * p["dino_zca"].clamp(0.0, 1.0).pow(2) * p["sub_real"]["exec_sm25"]
                ),
            )

        # Strict causal controls on representative M1 (pi^2, exec_sm25, a=0.14 & exec_dot, a=0.25)
        print("\n--- Group A Controls (SHUF / RAND / const-pi / inverted-(1-pi) / const-DINO / shuf-DINO) ---", flush=True)
        for ek, ae in [("exec_sm25", 0.14), ("exec_dot", 0.25)]:
            _reg(
                f"CTRL_M1_{ek}_B_SHUF",
                lambda p, e=ek, a=ae: p["C"] + p["gam"] * p["ann4"] * p["dino_zca"] + a * p["prox"].pow(2) * p["sub_shuf"][e],
            )
            _reg(
                f"CTRL_M1_{ek}_B_RAND",
                lambda p, e=ek, a=ae: p["C"] + p["gam"] * p["ann4"] * p["dino_zca"] + a * p["prox"].pow(2) * p["sub_rand"][e],
            )
            _reg(
                f"CTRL_M1_{ek}_CONST_pi",
                lambda p, e=ek, a=ae: (
                    p["C"] + p["gam"] * p["ann4"] * p["dino_zca"]
                    + a * p["prox"].pow(2).mean(dim=1, keepdim=True) * p["sub_real"][e]
                ),
            )
            _reg(
                f"CTRL_M1_{ek}_INVERT_1minus_pi",
                lambda p, e=ek, a=ae: (
                    p["C"] + p["gam"] * p["ann4"] * p["dino_zca"]
                    + a * (1.0 - p["prox"].pow(2)) * p["sub_real"][e]
                ),
            )
            _reg(
                f"CTRL_M1_{ek}_DINO_SHUF",
                lambda p, e=ek, a=ae: p["C"] + p["gam"] * p["ann4"] * p["dino_shuf"] + a * p["prox"].pow(2) * p["sub_real"][e],
            )
            _reg(
                f"CTRL_M1_{ek}_DINO_CONST1",
                lambda p, e=ek, a=ae: p["C"] + p["gam"] * p["ann4"] * (~p["self_m"]).float() + a * p["prox"].pow(2) * p["sub_real"][e],
            )

        # ---------------- Group B (M2): Top-50 Shortlist-Localized S_E + Global ZCA S_P ----------------
        print("\n--- Group B (M2): Top-50 Shortlist-Localized S_E (+ pi^2) + Global ZCA ---", flush=True)
        for ek, a_list in [("exec_cos", (0.04, 0.06, 0.08)), ("exec_sm25", (0.06, 0.10, 0.14)), ("exec_dot", (0.12, 0.20))]:
            for ae in a_list:
                _reg(
                    f"M2_top50_{ek}_a{ae:.2f}",
                    lambda p, k=f"top50_real_{ek}", a=ae: p["C"] + p["gam"] * p["ann4"] * p["dino_zca"] + a * p[k],
                )
                _reg(
                    f"M2_top50_{ek}_pi2_a{ae:.2f}",
                    lambda p, k=f"top50_real_{ek}_pi2", a=ae: p["C"] + p["gam"] * p["ann4"] * p["dino_zca"] + a * p[k],
                )
        for ek, ae in [("exec_sm25", 0.10), ("exec_cos", 0.06)]:
            _reg(
                f"CTRL_M2_top50_{ek}_pi2_SHUF",
                lambda p, k=f"top50_shuf_{ek}_pi2", a=ae: p["C"] + p["gam"] * p["ann4"] * p["dino_zca"] + a * p[k],
            )
            _reg(
                f"CTRL_M2_top50_{ek}_pi2_RAND",
                lambda p, k=f"top50_rand_{ek}_pi2", a=ae: p["C"] + p["gam"] * p["ann4"] * p["dino_zca"] + a * p[k],
            )

        # ---------------- Group C (M3): Query-Intrinsic Geometry Distribution & Closed-Form Routing ----------------
        print("\n--- Group C (M3): Query-Intrinsic Regime Geometry & Closed-Form Routing ---", flush=True)
        all_geom = torch.cat([p["geom"]["feats"] for p in cat_packs.values()], dim=0).cpu().numpy()
        cue_names = next(iter(cat_packs.values()))["geom"]["names"]
        h_sp = primary_hit_vec(bench.dataset, rec_sp)
        h_se = primary_hit_vec(bench.dataset, rec_se)
        sp_wins = (h_sp > h_se)
        se_wins = (h_se > h_sp)
        geom_audit = {
            "n_total": int(len(h_sp)),
            "n_sp_wins": int(sp_wins.sum()),
            "n_se_wins": int(se_wins.sum()),
            "cues": {},
        }
        for ci, cname in enumerate(cue_names):
            v = all_geom[:, ci]
            geom_audit["cues"][cname] = {
                "mean": round(float(v.mean()), 4),
                "p25": round(float(np.percentile(v, 25)), 4),
                "p50": round(float(np.percentile(v, 50)), 4),
                "p75": round(float(np.percentile(v, 75)), 4),
                "mean_sp_wins": round(float(v[sp_wins].mean()), 4) if sp_wins.any() else None,
                "mean_se_wins": round(float(v[se_wins].mean()), 4) if se_wins.any() else None,
                "diff_se_minus_sp": round(float(v[se_wins].mean() - v[sp_wins].mean()), 4) if (sp_wins.any() and se_wins.any()) else None,
            }
        print("  Query Geometry Separation (S_E-wins minus S_P-wins):", json.dumps(geom_audit, indent=2), flush=True)
        np.savez_compressed(
            out_dir / f"geom_cues_{pname}.npz",
            feats=all_geom,
            cue_names=np.array(cue_names),
            sp_wins=sp_wins,
            se_wins=se_wins,
        )

        # Closed-form query-intrinsic crowding router (100% domain-agnostic, zero dataset flags!):
        # High crowd_ret_top10 (or crowd_clip_top5) => twins crowded => boost S_E, dampen S_P!
        for cue_idx, cue_tag, thr, temp in [
            (2, "crowdRet10", 0.55, 0.08),
            (2, "crowdRet10", 0.60, 0.08),
            (0, "crowdClip5", 0.72, 0.08),
            (0, "crowdClip5", 0.78, 0.08),
        ]:
            # Compute deterministic permutation of query weights for causal PERM_lambda control.
            def _make_route(c_i=cue_idx, t0=thr, tp=temp, permute=False, use_pi2=True, a_e_max=0.22):
                def _fn(p):
                    c_val = p["geom"]["feats"][:, c_i:c_i + 1]
                    lam_q = torch.sigmoid((c_val - t0) / tp)
                    if permute:
                        perm_q = torch.randperm(lam_q.shape[0], generator=torch.Generator().manual_seed(args.seed + 99)).to(lam_q.device)
                        lam_q = lam_q[perm_q]
                    s_e_term = (p["prox"].pow(2) if use_pi2 else 1.0) * p["sub_real"]["exec_sm25"]
                    return (
                        p["C"]
                        + (1.0 - 0.5 * lam_q) * p["gam"] * p["ann4"] * p["dino_zca"]
                        + a_e_max * lam_q * s_e_term
                    )
                return _fn

            _reg(f"M3_route_{cue_tag}_t{thr:.2f}_pi2_REAL", _make_route(permute=False, use_pi2=True))
            _reg(f"CTRL_M3_route_{cue_tag}_t{thr:.2f}_pi2_PERM", _make_route(permute=True, use_pi2=True))
            _reg(f"M3_route_{cue_tag}_t{thr:.2f}_raw_REAL", _make_route(permute=False, use_pi2=False))
            _reg(f"CTRL_M3_route_{cue_tag}_t{thr:.2f}_raw_PERM", _make_route(permute=True, use_pi2=False))

        # ---------------- Group D (M4): Train-Only Stop-Gradient `loss_gate` Eval ----------------
        print("\n--- Group D (M4): Train-Only Stop-Gradient `loss_gate` Out-of-Sample Val ---", flush=True)
        for mname, fd in m4_fitted.items():
            ap_s, ae_s = fd["alpha_P"], fd["alpha_E"]
            pi_k = fd["use_prox_pi"]
            ek_map = {"edot": "exec_dot", "ecos": "exec_cos", "sm25": "exec_sm25"}
            ek = ek_map[fd["edit_kind"]]
            thead = fd["text_head"]

            _reg(
                f"M4_trainScalar_{mname}",
                lambda p, ap=ap_s, ae=ae_s, pk=pi_k, e=ek: (
                    p["C"]
                    + ap * p["ann4"] * p["dino_zca"]
                    + ae * (p["prox"].pow(pk) if pk > 0 else 1.0) * p["sub_real"][e]
                ),
            )

            def _make_text_gate(th=thead, pk=pi_k, e=ek, use_shuf=False):
                def _fn(p):
                    with torch.inference_mode():
                        gt = th(p["teos"])
                        ap_t = 0.25 * torch.sigmoid(gt[:, 0:1])
                        ae_t = 0.30 * torch.sigmoid(gt[:, 1:2])
                    sd = p["sub_shuf"] if use_shuf else p["sub_real"]
                    return (
                        p["C"]
                        + ap_t * p["ann4"] * p["dino_zca"]
                        + ae_t * (p["prox"].pow(pk) if pk > 0 else 1.0) * sd[e]
                    )
                return _fn

            _reg(f"M4_trainTextGate_{mname}_REAL", _make_text_gate(use_shuf=False))
            _reg(f"CTRL_M4_trainTextGate_{mname}_B_SHUF", _make_text_gate(use_shuf=True))

        summary_out["protocols"][pname] = {
            "metrics": res,
            "query_geometry_audit": geom_audit,
        }

    summary_out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    write_json(out_dir / "summary.json", summary_out)
    print(f"\nAll done in {summary_out['elapsed_sec']}s -> {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
