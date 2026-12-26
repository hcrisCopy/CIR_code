"""Verify Off-Plane Spectral Over-Dispersion across 3 seeds, Plain baseline, and Train-vs-Val MRI.

Tests three scientific hypotheses on pure single-backbone CLIP-ViT-H/14 (ZERO Pillar 2 / DINOv3):
  1. Overfitting-Lives-in-P_perp MRI (Train vs Val on Seed 42):
     Compares in-plane cos(q_par, v_t_par) vs off-plane cos(q_perp, v_t_perp) between train and
     validation triplets to test whether CIR small-sample overfitting concentrates in the 1022-D
     orthogonal complement P_perp(r, T).
  2. Multi-Seed Statistical Proof (v41_ours pure CLIP branch, Seeds 42/43/44):
     Sweeps lambda_perp in {0.00, 0.25, 0.50, 0.75, 1.00, 1.25} under both raw cosine (no QB)
     and exact bidirectional Gibbs dual-partition scoring (beta=0.50, tau=tau_train, T=1), with
     2,000-draw cluster-paired Bootstrap 95% confidence intervals and out-of-fold 5-fold Fisher-LDA
     shrinkage estimation (zero validation leakage).
  3. Cross-Architecture Generality (v41_plain global MLP baseline):
     Tests whether off-plane over-dispersion also occurs in a standard global MLP CIR combiner.

Example (run from CIR_code/):
  python probes/probe_plane_shrinkage_3seed.py --datasets cirr,shoes,fashioniq --clean
"""

import argparse
from collections import defaultdict
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import assets
from backbone import ClipTower
from data import load_split
from data_v2 import OnlineImageRowDataset, V2SplitStore
from eval_v2 import active_protocols, build_v2_model
from metrics import rank_query, summarize
from runtime import write_json


SEED_RUNS = {
    "cirr": {
        "s42": "cirr-v41-ours",
        "s43": "cirr-v41-ours-s43",
        "s44": "cirr-v41-ours-s44",
        "plain": "cirr-v41-plain",
    },
    "fashioniq": {
        "s42": "fiq-v41-ours-nodict",
        "s43": "fiq-v41-ours-nodict-s43",
        "s44": "fiq-v41-ours-nodict-s44",
        "plain": "fiq-v41-plain-nodict",
    },
    "shoes": {
        "s42": "shoes-v41-ours",
        "s43": "shoes-v41-ours-s43",
        "s44": "shoes-v41-ours-s44",
        "plain": "shoes-v41-plain",
    },
}

LAMBDAS = (0.0, 0.25, 0.50, 0.75, 1.0, 1.25)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", default="cirr,shoes,fashioniq")
    parser.add_argument("--qb-size", type=int, default=4096)
    parser.add_argument("--cal-size", type=int, default=2048,
                        help="Number of train triplets for Train-vs-Val off-plane overfitting MRI.")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    parser.add_argument("--clip-path", type=Path,
                        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--output-root", type=Path,
                        default=Path("../CIR_data/analysis/plane_shrinkage_3seed"))
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_v2_checkpoint(ckpt_path, clip_path, device):
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = payload["meta"]
    clip_tower = ClipTower(clip_path, device=device)
    model = build_v2_model(meta, clip_tower).to(device)
    model.load_exported_state(payload["model"])
    model.eval()
    return model, meta


def project_plane(vecs, a1, a2, eps=1e-6):
    """Exact Gram-Schmidt decomposition onto P = span(a1, a2) and orthogonal complement P_perp."""
    x = vecs.float()
    u1 = F.normalize(a1.float(), dim=-1, eps=eps)
    v2 = a2.float() - (a2.float() * u1).sum(dim=-1, keepdim=True) * u1
    v2_norm = v2.norm(dim=-1, keepdim=True)
    u2 = torch.where(v2_norm > 1e-5, v2 / v2_norm.clamp_min(eps), torch.zeros_like(v2))
    c1 = (x * u1).sum(dim=-1, keepdim=True)
    c2 = (x * u2).sum(dim=-1, keepdim=True)
    x_par = c1 * u1 + c2 * u2
    x_perp = x - x_par
    return x_par, x_perp


@torch.inference_mode()
def encode_unique_images_once(model, store, image_paths, unique_rows, batch_size, num_workers,
                              device, desc, spatial_rows=None):
    """Single-pass ViT-H forward returning gallery vectors and spatial caches (strictly for ref rows)."""
    row_to_pos = {r: i for i, r in enumerate(unique_rows)}
    ds = OnlineImageRowDataset(store, image_paths, unique_rows)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)

    is_plain = bool(getattr(model, "plain_composer", False))
    need_sp = (not is_plain) and (spatial_rows is None or len(spatial_rows) > 0)
    sp_set = set(spatial_rows) if spatial_rows is not None else None
    sp_pos_map = {}
    v_gal_list, g_list = [], []
    f_vis_list, sp256_list = [], []

    offset = 0
    for batch in tqdm(loader, desc=desc, leave=False):
        px = batch["pixel"].to(device, dtype=torch.bfloat16, non_blocking=True)
        bs = px.shape[0]
        batch_rows = unique_rows[offset:offset + bs]
        offset += bs
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            g, p, v = model.clip.encode_images_online(px)
            if is_plain:
                v_gal, _ = model.composer.encode_gallery(g)
            else:
                f_vis, g_j, sp256, _ = model.visual(g, p, v, return_spatial=True)
                v_gal, _ = model.composer.encode_gallery(f_vis, g_j)
                if need_sp:
                    if sp_set is None:
                        keep_local = list(range(bs))
                    else:
                        keep_local = [i for i, r in enumerate(batch_rows) if r in sp_set]
                    if keep_local:
                        idx_t = torch.tensor(keep_local, dtype=torch.long, device=device)
                        base_idx = sum(x.shape[0] for x in f_vis_list)
                        for k_i, loc_i in enumerate(keep_local):
                            sp_pos_map[batch_rows[loc_i]] = base_idx + k_i
                        f_vis_list.append(f_vis.index_select(0, idx_t).to(torch.float16).cpu())
                        sp256_list.append(sp256.index_select(0, idx_t).to(torch.float16).cpu())
        v_gal_list.append(F.normalize(v_gal.float(), dim=-1).cpu())
        g_list.append(F.normalize(g.float(), dim=-1).cpu())

    cache = {
        "row_to_pos": row_to_pos,
        "sp_pos_map": sp_pos_map,
        "v_gal": torch.cat(v_gal_list, dim=0),
        "g": torch.cat(g_list, dim=0),
        "f_vis": torch.cat(f_vis_list, dim=0) if f_vis_list else None,
        "sp256": torch.cat(sp256_list, dim=0) if sp256_list else None,
    }
    return cache


@torch.inference_mode()
def encode_queries_from_cache(model, queries, store, img_cache, batch_size, device):
    """Compose queries directly from pre-encoded visual cache (pure text tower + composer)."""
    is_plain = bool(getattr(model, "plain_composer", False))
    row_to_pos = img_cache["row_to_pos"]
    sp_pos_map = img_cache["sp_pos_map"]
    ref_rows = [store.row_of[q.reference] for q in queries]
    ref_pos = [row_to_pos[r] for r in ref_rows]
    ref_sp_pos = [sp_pos_map[r] for r in ref_rows] if not is_plain else None

    q_list, vr_list, eos_list = [], [], []
    n = len(queries)
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        caps = [queries[i].caption for i in range(s, e)]
        idx = torch.tensor(ref_pos[s:e], dtype=torch.long)
        g = img_cache["g"][idx].to(device, dtype=torch.bfloat16)
        v_r = img_cache["v_gal"][idx].to(device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            text_words, text_mask, text_eos = model.clip.encode_text(caps, device)
            if is_plain:
                q_c, _, _ = model.composer.compose_query(g, text_eos)
            else:
                sp_idx = torch.tensor(ref_sp_pos[s:e], dtype=torch.long)
                f_ref = img_cache["f_vis"][sp_idx].to(device, dtype=torch.bfloat16)
                sp256 = img_cache["sp256"][sp_idx].to(device, dtype=torch.bfloat16)
                pmask = torch.ones((e - s, sp256.shape[1]), dtype=torch.bool, device=device)
                f_mod = model.text_enc(text_eos, text_words, text_mask)
                q_c, _, _ = model.composer.compose_query(
                    f_ref, g, sp256, pmask, f_mod, text_words, text_mask, text_eos,
                )
        q_list.append(F.normalize(q_c.float(), dim=-1).cpu())
        vr_list.append(F.normalize(v_r.float(), dim=-1).cpu())
        eos_list.append(F.normalize(text_eos.float(), dim=-1).cpu())

    return {
        "q": torch.cat(q_list, dim=0),
        "v_ref": torch.cat(vr_list, dim=0),
        "text_eos": torch.cat(eos_list, dim=0),
    }


def compute_dual_potential_t1(bank_q, gal_vec, tau, device):
    """Exact 1-step bidirectional Gibbs column dual potential b_j = (1/tau)*log E_q[exp(tau q^T v_j)]."""
    b_q = bank_q.float().to(device)
    g_v = gal_vec.float().to(device)
    sim = b_q @ g_v.t()
    tau_f = float(tau)
    b = (torch.logsumexp(tau_f * sim, dim=0) - math.log(b_q.shape[0])) / tau_f
    return b.detach().cpu()


def gpu_exact_ranks(bench, q_vecs, gal_by_cat, proto_list, bias_by_cat=None, beta=0.0,
                    device="cuda", verify_reference=False):
    """Bit-exact GPU-vectorized ranking matching metrics.rank_query (optionally cross-checked)."""
    out_ranks = {}
    out_metrics = {}
    for pname, mask_ref in proto_list:
        g_dict = (
            bench.index_galleries
            if (bench.dataset == "fashioniq" and pname == "standard")
            else bench.galleries
        )
        n_q = len(bench.queries)
        g_ranks = np.empty(n_q, dtype=np.int64)
        s_ranks = np.empty(n_q, dtype=np.int64) if bench.dataset == "cirr" else None
        records = []

        for cat in dict.fromkeys(q.category for q in bench.queries):
            q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
            u_entry = gal_by_cat[cat]
            names = g_dict[cat]
            if names is u_entry["names"] or len(names) == len(u_entry["names"]):
                g_mat = u_entry["vec"].to(device)
                g_pos = u_entry["pos"]
                b_vec = bias_by_cat[cat].to(device) if (bias_by_cat is not None and beta != 0.0) else None
            else:
                take = torch.tensor([u_entry["pos"][n] for n in names], dtype=torch.long)
                g_mat = u_entry["vec"][take].to(device)
                g_pos = {n: i for i, n in enumerate(names)}
                b_vec = bias_by_cat[cat][take].to(device) if (bias_by_cat is not None and beta != 0.0) else None

            qv = q_vecs[q_idx].to(device).float()
            scores = qv @ g_mat.float().t()
            if b_vec is not None:
                scores = scores - float(beta) * b_vec.float().unsqueeze(0)

            ref_i = torch.tensor([g_pos[bench.queries[qi].reference] for qi in q_idx],
                                 dtype=torch.long, device=device)
            tgt_i = torch.tensor([g_pos[bench.queries[qi].target] for qi in q_idx],
                                 dtype=torch.long, device=device)
            rows = torch.arange(len(q_idx), device=device)
            if mask_ref:
                scores[rows, ref_i] = -10e10

            tgt_s = scores[rows, tgt_i].unsqueeze(1)
            col_idx = torch.arange(scores.shape[1], device=device).unsqueeze(0)
            greater = scores > tgt_s
            tie_earlier = (scores == tgt_s) & (col_idx < tgt_i.unsqueeze(1))
            if mask_ref:
                is_ref_col = (col_idx == ref_i.unsqueeze(1))
                greater = greater & (~is_ref_col)
                tie_earlier = tie_earlier & (~is_ref_col)
            rank_t = 1 + (greater | tie_earlier).sum(dim=1)
            if mask_ref:
                same_rt = (ref_i == tgt_i)
                rank_t = torch.where(same_rt, torch.full_like(rank_t, scores.shape[1]), rank_t)

            rank_np = rank_t.cpu().numpy()
            for loc, qi in enumerate(q_idx):
                g_ranks[qi] = int(rank_np[loc])

            if bench.dataset == "cirr":
                # Compute exact subset rank on GPU over each query's 5 non-reference group members.
                sub_scores_cpu = scores.cpu().numpy()
                for loc, qi in enumerate(q_idx):
                    q = bench.queries[qi]
                    grp = [g_pos[m] for m in q.group if m != q.reference]
                    ti = g_pos[q.target]
                    ts = sub_scores_cpu[loc, ti]
                    better = sum(
                        1 for m in grp
                        if (sub_scores_cpu[loc, m] > ts) or (sub_scores_cpu[loc, m] == ts and m < ti)
                    )
                    s_ranks[qi] = 1 + better

            if verify_reference:
                # Bit-exactness audit against official metrics.rank_query on first 200 queries.
                sc_cpu = scores.cpu().numpy()
                for loc in range(min(200, len(q_idx))):
                    qi = q_idx[loc]
                    # Pass unmasked score copy to metrics.rank_query so it applies its own mask.
                    raw_row = (qv[loc:loc + 1] @ g_mat.float().t()).squeeze(0)
                    if b_vec is not None:
                        raw_row = raw_row - float(beta) * b_vec.float()
                    ref_rec = rank_query(bench.queries[qi], names, raw_row, g_pos, mask_reference=mask_ref)
                    if int(ref_rec["global_rank"]) != int(g_ranks[qi]):
                        raise AssertionError(
                            f"Rank mismatch on {bench.dataset}/{pname} query {qi}: "
                            f"official={ref_rec['global_rank']} vs gpu={g_ranks[qi]}"
                        )
                    if bench.dataset == "cirr" and int(ref_rec["subset_rank"]) != int(s_ranks[qi]):
                        raise AssertionError(
                            f"Subset rank mismatch on CIRR query {qi}: "
                            f"official={ref_rec['subset_rank']} vs gpu={s_ranks[qi]}"
                        )

        for qi, q in enumerate(bench.queries):
            rec = {"key": q.key, "category": q.category, "global_rank": int(g_ranks[qi])}
            if bench.dataset == "cirr":
                rec["subset_rank"] = int(s_ranks[qi])
            records.append(rec)
        rep = summarize(bench.dataset, records)
        out_metrics[pname] = {k: round(float(v), 4) for k, v in rep["metrics"].items()}
        out_ranks[pname] = {"global_rank": g_ranks, "subset_rank": s_ranks}
    return out_metrics, out_ranks


def primary_from_ranks(dataset, queries, g_ranks, s_ranks=None):
    """Vectorized primary score for fast 2,000-draw cluster-paired bootstrap."""
    if dataset == "cirr":
        r5 = 100.0 * float((g_ranks <= 5).mean())
        rs1 = 100.0 * float((s_ranks <= 1).mean())
        return 0.5 * (r5 + rs1)
    if dataset == "shoes":
        r1 = 100.0 * float((g_ranks <= 1).mean())
        r10 = 100.0 * float((g_ranks <= 10).mean())
        r50 = 100.0 * float((g_ranks <= 50).mean())
        return (r1 + r10 + r50) / 3.0
    # FashionIQ: equal-weight macro average across 3 categories.
    cats = sorted({q.category for q in queries})
    cat_arr = np.array([q.category for q in queries])
    means = []
    for c in cats:
        m = (cat_arr == c)
        r10 = 100.0 * float((g_ranks[m] <= 10).mean())
        r50 = 100.0 * float((g_ranks[m] <= 50).mean())
        means.append(0.5 * (r10 + r50))
    return float(sum(means) / len(means))


def build_clusters(dataset, queries):
    """Build non-overlapping statistical clusters (CIRR group / FIQ (cat, ref) / Shoes ref)."""
    by_cluster = defaultdict(list)
    for i, q in enumerate(queries):
        if dataset == "cirr":
            cid = tuple(sorted(q.group))
        elif dataset == "fashioniq":
            cid = (q.category, q.reference)
        else:
            cid = q.reference
        by_cluster[cid].append(i)
    return [np.asarray(idxs, dtype=np.int64) for idxs in by_cluster.values()]


def paired_cluster_bootstrap(dataset, queries, ranks_a, ranks_b, n_boot=2000, seed=42):
    """Compute paired cluster-bootstrap delta = metric(A) - metric(B) and 95% CI."""
    ga, sa = ranks_a["global_rank"], ranks_a["subset_rank"]
    gb, sb = ranks_b["global_rank"], ranks_b["subset_rank"]
    point = primary_from_ranks(dataset, queries, ga, sa) - primary_from_ranks(dataset, queries, gb, sb)

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)

    if dataset == "fashioniq":
        # Stratified cluster bootstrap per category so all 3 categories stay populated in every draw.
        cat_clusters = {}
        for cat in sorted({q.category for q in queries}):
            by_c = defaultdict(list)
            for i, q in enumerate(queries):
                if q.category == cat:
                    by_c[q.reference].append(i)
            cat_clusters[cat] = [np.asarray(v, dtype=np.int64) for v in by_c.values()]

        a_hit10, a_hit50 = (ga <= 10).astype(np.float64), (ga <= 50).astype(np.float64)
        b_hit10, b_hit50 = (gb <= 10).astype(np.float64), (gb <= 50).astype(np.float64)
        cat_arrays = {}
        for cat, clist in cat_clusters.items():
            # Pre-aggregate per-cluster sums & counts for instant O(n_clusters) bootstrap!
            sz = np.array([len(c) for c in clist], dtype=np.float64)
            da = np.array([0.5 * (a_hit10[c].sum() + a_hit50[c].sum()) for c in clist], dtype=np.float64)
            db = np.array([0.5 * (b_hit10[c].sum() + b_hit50[c].sum()) for c in clist], dtype=np.float64)
            cat_arrays[cat] = (len(clist), sz, da, db)

        for b in range(n_boot):
            cat_d = 0.0
            for cat, (nc, sz, da, db) in cat_arrays.items():
                draw = rng.integers(0, nc, size=nc)
                tot = sz[draw].sum()
                cat_d += 100.0 * (da[draw].sum() - db[draw].sum()) / tot
            deltas[b] = cat_d / len(cat_arrays)
    else:
        clist = build_clusters(dataset, queries)
        nc = len(clist)
        sz = np.array([len(c) for c in clist], dtype=np.float64)
        if dataset == "cirr":
            xa = 0.5 * ((ga <= 5).astype(np.float64) + (sa <= 1).astype(np.float64))
            xb = 0.5 * ((gb <= 5).astype(np.float64) + (sb <= 1).astype(np.float64))
        else:
            xa = ((ga <= 1).astype(np.float64) + (ga <= 10).astype(np.float64) + (ga <= 50).astype(np.float64)) / 3.0
            xb = ((gb <= 1).astype(np.float64) + (gb <= 10).astype(np.float64) + (gb <= 50).astype(np.float64)) / 3.0
        da = np.array([xa[c].sum() for c in clist], dtype=np.float64)
        db = np.array([xb[c].sum() for c in clist], dtype=np.float64)
        for b in range(n_boot):
            draw = rng.integers(0, nc, size=nc)
            deltas[b] = 100.0 * (da[draw].sum() - db[draw].sum()) / sz[draw].sum()

    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "delta": round(float(point), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "gt_zero": bool(lo > 0.0),
    }


def compute_subspace_alignment_stats(q_pack, tgt_vecs):
    """Measure exact in-plane vs off-plane alignment with targets for Train-vs-Val overfitting MRI."""
    q_par, q_perp = project_plane(q_pack["q"], q_pack["v_ref"], q_pack["text_eos"])
    vt_par, vt_perp = project_plane(tgt_vecs, q_pack["v_ref"], q_pack["text_eos"])

    q_par_u = F.normalize(q_par, dim=-1, eps=1e-6)
    q_perp_u = F.normalize(q_perp, dim=-1, eps=1e-6)
    vt_par_u = F.normalize(vt_par, dim=-1, eps=1e-6)
    vt_perp_u = F.normalize(vt_perp, dim=-1, eps=1e-6)

    cos_full = (F.normalize(q_pack["q"].float(), dim=-1) * F.normalize(tgt_vecs.float(), dim=-1)).sum(dim=-1)
    cos_par = (q_par_u * vt_par_u).sum(dim=-1)
    cos_perp = (q_perp_u * vt_perp_u).sum(dim=-1)
    dot_par = (q_par * vt_par).sum(dim=-1)
    dot_perp = (q_perp * vt_perp).sum(dim=-1)

    return {
        "n": int(tgt_vecs.shape[0]),
        "norm_q_par": round(float(q_par.norm(dim=-1).mean().item()), 4),
        "norm_q_perp": round(float(q_perp.norm(dim=-1).mean().item()), 4),
        "norm_vt_par": round(float(vt_par.norm(dim=-1).mean().item()), 4),
        "norm_vt_perp": round(float(vt_perp.norm(dim=-1).mean().item()), 4),
        "cos_full": round(float(cos_full.mean().item()), 4),
        "cos_par_unit": round(float(cos_par.mean().item()), 4),
        "cos_perp_unit": round(float(cos_perp.mean().item()), 4),
        "dot_par_contrib": round(float(dot_par.mean().item()), 4),
        "dot_perp_contrib": round(float(dot_perp.mean().item()), 4),
    }


def fit_fisher_lda_lambda(q_par, q_perp, gal_vecs, tgt_idx, ref_idx, top_m=50, device="cuda"):
    """Closed-form 2-channel Fisher-LDA lambda_perp on hard top-M distractors (zero iteration)."""
    qp = q_par.float().to(device)
    qo = q_perp.float().to(device)
    gv = gal_vecs.float().to(device)

    s_par = qp @ gv.t()   # [N, M]
    s_perp = qo @ gv.t()  # [N, M]
    rows = torch.arange(qp.shape[0], device=device)
    ti = torch.as_tensor(tgt_idx, dtype=torch.long, device=device)
    ri = torch.as_tensor(ref_idx, dtype=torch.long, device=device)

    pos_par = s_par[rows, ti]
    pos_perp = s_perp[rows, ti]

    # Select hard distractors ranked by in-plane score s_par (excluding target and reference).
    neg_par_rank = s_par.clone()
    neg_par_rank[rows, ti] = -1e9
    neg_par_rank[rows, ri] = -1e9
    k = min(int(top_m), gv.shape[0] - 2)
    hard_idx = torch.topk(neg_par_rank, k=k, dim=1).indices  # [N, k]

    d_par = pos_par.unsqueeze(1) - s_par.gather(1, hard_idx)    # [N, k]
    d_perp = pos_perp.unsqueeze(1) - s_perp.gather(1, hard_idx) # [N, k]
    mat = torch.stack([d_par.reshape(-1), d_perp.reshape(-1)], dim=1)  # [N*k, 2]

    mu = mat.mean(dim=0)
    centered = mat - mu.unsqueeze(0)
    cov = (centered.t() @ centered) / max(1, mat.shape[0] - 1)
    cov = cov + 1e-6 * torch.eye(2, device=device)
    w = torch.linalg.solve(cov, mu)
    lam_lda = float((w[1] / w[0].clamp_min(1e-6)).item())
    return {
        "lam_lda": round(max(0.0, min(1.5, lam_lda)), 4),
        "raw_lam_lda": round(lam_lda, 4),
        "mu_par": round(float(mu[0].item()), 4),
        "mu_perp": round(float(mu[1].item()), 4),
        "std_par": round(float(cov[0, 0].sqrt().item()), 4),
        "std_perp": round(float(cov[1, 1].sqrt().item()), 4),
        "corr_par_perp": round(float((cov[0, 1] / (cov[0, 0].sqrt() * cov[1, 1].sqrt())).item()), 4),
    }


def oof_5fold_fisher_lda_eval(bench, q_pack, gal_by_cat, proto_list, bank_by_cat, tau_model,
                              device, seed=42):
    """Strictly out-of-fold 5-fold cluster-grouped Fisher-LDA lambda_perp evaluation."""
    q_par, q_perp = project_plane(q_pack["q"], q_pack["v_ref"], q_pack["text_eos"])
    clusters = build_clusters(bench.dataset, bench.queries)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(clusters))
    fold_of_q = np.empty(len(bench.queries), dtype=np.int64)
    for fi, ci in enumerate(order):
        fold_of_q[clusters[ci]] = fi % 5

    q_shrunk_oof = torch.empty_like(q_pack["q"])
    fold_lams = []
    for f in range(5):
        fit_mask = (fold_of_q != f)
        eval_mask = (fold_of_q == f)
        # Fit Fisher-LDA per category on the 4 training folds and average cleanly.
        cat_lams = []
        for cat in dict.fromkeys(q.category for q in bench.queries):
            idx = [i for i, q in enumerate(bench.queries) if q.category == cat and fit_mask[i]]
            u = gal_by_cat[cat]
            ti = [u["pos"][bench.queries[i].target] for i in idx]
            ri = [u["pos"][bench.queries[i].reference] for i in idx]
            st = fit_fisher_lda_lambda(q_par[idx], q_perp[idx], u["vec"], ti, ri, top_m=50, device=device)
            cat_lams.append(st["lam_lda"])
        lam_f = float(sum(cat_lams) / len(cat_lams))
        fold_lams.append(round(lam_f, 4))
        ev_idx = np.where(eval_mask)[0]
        q_shrunk_oof[ev_idx] = F.normalize(q_par[ev_idx] + lam_f * q_perp[ev_idx], dim=-1)

    m_noqb, r_noqb = gpu_exact_ranks(bench, q_shrunk_oof, gal_by_cat, proto_list, device=device)
    mean_lam = float(sum(fold_lams) / len(fold_lams))
    m_qb, r_qb = None, None
    if bank_by_cat is not None:
        matched_b = {}
        for cat, u in gal_by_cat.items():
            bp, bo = project_plane(bank_by_cat[cat]["q"], bank_by_cat[cat]["v_ref"], bank_by_cat[cat]["text_eos"])
            b_shrunk = F.normalize(bp + mean_lam * bo, dim=-1)
            matched_b[cat] = compute_dual_potential_t1(b_shrunk, u["vec"], tau=tau_model, device=device)
        m_qb, r_qb = gpu_exact_ranks(bench, q_shrunk_oof, gal_by_cat, proto_list,
                                     bias_by_cat=matched_b, beta=0.50, device=device)
    return {
        "fold_lams": fold_lams,
        "mean_lam": round(mean_lam, 4),
        "no_qb": m_noqb,
        "qb_matched": m_qb,
        "ranks_no_qb": r_noqb,
        "ranks_qb_matched": r_qb,
    }


def evaluate_checkpoint(dataset, tag, run_name, args, device, need_qb=True, run_train_mri=False):
    t0 = time.perf_counter()
    ckpt = args.runs_root / dataset / run_name / "train" / "best.pt"
    model, meta = load_v2_checkpoint(ckpt, args.clip_path, device)
    tau_model = float(model.scale.detach().item())
    use_dict = bool(meta.get("use_dict", True))

    bench = load_split(args.data_root, dataset, "val", 0, show_progress=False, combiner_text=use_dict)
    store = V2SplitStore(args.assets_root, dataset, "val", need_clip_cache=False)
    proto_list = active_protocols(dataset, "both")
    union_gal = bench.index_galleries if (dataset == "fashioniq" and bench.index_galleries) else bench.galleries

    # Single-pass encoding for ALL unique val images (gallery + query refs + query targets).
    val_ref_rows = {store.row_of[q.reference] for q in bench.queries}
    val_rows = sorted(
        {store.row_of[n] for names in union_gal.values() for n in names}
        | val_ref_rows
        | {store.row_of[q.target] for q in bench.queries}
    )
    val_cache = encode_unique_images_once(
        model, store, bench.image_paths, val_rows, args.batch_size, args.num_workers,
        device, desc=f"{dataset}/{tag} val imgs", spatial_rows=val_ref_rows,
    )
    gal_by_cat = {}
    for cat, names in union_gal.items():
        take = torch.tensor([val_cache["row_to_pos"][store.row_of[n]] for n in names], dtype=torch.long)
        gal_by_cat[cat] = {
            "names": names,
            "pos": {n: i for i, n in enumerate(names)},
            "vec": val_cache["v_gal"][take],
        }

    q_pack = encode_queries_from_cache(model, bench.queries, store, val_cache, args.batch_size, device)
    # Free large spatial tensors immediately before encoding train bank.
    val_cache["f_vis"] = None
    val_cache["sp256"] = None
    q_par, q_perp = project_plane(q_pack["q"], q_pack["v_ref"], q_pack["text_eos"])

    # Optional train bank + Train-vs-Val overfitting MRI (encoded via single-pass unique train images).
    bank_by_cat = None
    mri = None
    if need_qb or run_train_mri:
        tr_bench = load_split(args.data_root, dataset, "train", 0, show_progress=False, combiner_text=use_dict)
        tr_store = V2SplitStore(args.assets_root, dataset, "train", need_clip_cache=False)
        rng = np.random.default_rng(args.seed)
        pool_by_cat = {}
        chosen = set()
        for cat in sorted(gal_by_cat.keys()):
            c_all = [i for i, q in enumerate(tr_bench.queries) if q.category == cat]
            n_c = min(int(args.qb_size), len(c_all))
            picked = rng.choice(c_all, size=n_c, replace=False).tolist()
            pool_by_cat[cat] = picked
            chosen.update(picked)

        mri_idx = []
        if run_train_mri:
            all_chosen = sorted(chosen)
            n_m = min(int(args.cal_size), len(all_chosen))
            mri_idx = rng.choice(all_chosen, size=n_m, replace=False).tolist()

        unique_tr_q = sorted(chosen)
        q_pos_map = {orig: i for i, orig in enumerate(unique_tr_q)}
        tr_sub_queries = [tr_bench.queries[i] for i in unique_tr_q]
        tr_ref_rows = {tr_store.row_of[q.reference] for q in tr_sub_queries}
        tr_img_rows = sorted(
            tr_ref_rows
            | ({tr_store.row_of[tr_bench.queries[i].target] for i in mri_idx} if run_train_mri else set())
        )
        tr_cache = encode_unique_images_once(
            model, tr_store, tr_bench.image_paths, tr_img_rows, args.batch_size, args.num_workers,
            device, desc=f"{dataset}/{tag} train imgs", spatial_rows=tr_ref_rows,
        )
        tr_q_pack = encode_queries_from_cache(model, tr_sub_queries, tr_store, tr_cache, args.batch_size, device)
        tr_cache["f_vis"] = None
        tr_cache["sp256"] = None

        if need_qb:
            bank_by_cat = {}
            for cat, orig_list in pool_by_cat.items():
                take = torch.tensor([q_pos_map[i] for i in orig_list], dtype=torch.long)
                bank_by_cat[cat] = {k: v[take] for k, v in tr_q_pack.items()}

        if run_train_mri:
            val_tgt_pos = torch.tensor([val_cache["row_to_pos"][store.row_of[q.target]] for q in bench.queries],
                                       dtype=torch.long)
            val_tgt_vecs = val_cache["v_gal"][val_tgt_pos]
            val_align = compute_subspace_alignment_stats(q_pack, val_tgt_vecs)

            mri_q_take = torch.tensor([q_pos_map[i] for i in mri_idx], dtype=torch.long)
            tr_mri_pack = {k: v[mri_q_take] for k, v in tr_q_pack.items()}
            tr_tgt_pos = torch.tensor(
                [tr_cache["row_to_pos"][tr_store.row_of[tr_bench.queries[i].target]] for i in mri_idx],
                dtype=torch.long,
            )
            tr_tgt_vecs = tr_cache["v_gal"][tr_tgt_pos]
            tr_align = compute_subspace_alignment_stats(tr_mri_pack, tr_tgt_vecs)

            # In-sample Fisher-LDA on train split (to explicitly contrast against OOF val LDA).
            tr_qp, tr_qo = project_plane(tr_mri_pack["q"], tr_mri_pack["v_ref"], tr_mri_pack["text_eos"])
            tr_ref_pos = torch.tensor(
                [tr_cache["row_to_pos"][tr_store.row_of[tr_bench.queries[i].reference]] for i in mri_idx],
                dtype=torch.long,
            )
            in_sample_lda = fit_fisher_lda_lambda(
                tr_qp, tr_qo, tr_cache["v_gal"], tr_tgt_pos, tr_ref_pos, top_m=50, device=device,
            )
            mri = {
                "train": tr_align,
                "val": val_align,
                "gap_cos_par": round(tr_align["cos_par_unit"] - val_align["cos_par_unit"], 4),
                "gap_cos_perp": round(tr_align["cos_perp_unit"] - val_align["cos_perp_unit"], 4),
                "gap_ratio_perp_over_par": round(
                    (tr_align["cos_perp_unit"] - val_align["cos_perp_unit"])
                    / max(1e-6, tr_align["cos_par_unit"] - val_align["cos_par_unit"]),
                    2,
                ),
                "train_in_sample_fisher_lda": in_sample_lda,
            }

    # Sweep lambda_perp (bit-exact audit against official metrics.rank_query on lam=1.00).
    sweep = {}
    ranks_store = {"no_qb": {}, "qb_matched": {}}
    for lam in LAMBDAS:
        q_s = F.normalize(q_par + float(lam) * q_perp, dim=-1)
        verify = (lam == 1.0 and tag == "s42")
        m0, r0 = gpu_exact_ranks(bench, q_s, gal_by_cat, proto_list, device=device, verify_reference=verify)
        ranks_store["no_qb"][lam] = r0
        m_qb = None
        if bank_by_cat is not None:
            matched_b = {}
            for cat, u in gal_by_cat.items():
                bp, bo = project_plane(bank_by_cat[cat]["q"], bank_by_cat[cat]["v_ref"], bank_by_cat[cat]["text_eos"])
                b_s = F.normalize(bp + float(lam) * bo, dim=-1)
                matched_b[cat] = compute_dual_potential_t1(b_s, u["vec"], tau=tau_model, device=device)
            m_qb, r_qb = gpu_exact_ranks(bench, q_s, gal_by_cat, proto_list,
                                         bias_by_cat=matched_b, beta=0.50, device=device, verify_reference=verify)
            ranks_store["qb_matched"][lam] = r_qb
        sweep[f"lam_{lam:.2f}"] = {"no_qb": m0, "qb_matched": m_qb}

    # Paired cluster-bootstrap 95% CI: lam=0.50 vs lam=1.00 (and lam=0.75 vs 1.00).
    bootstrap = {}
    for pname, _ in proto_list:
        bootstrap[pname] = {
            "no_qb_0.50_vs_1.00": paired_cluster_bootstrap(
                dataset, bench.queries, ranks_store["no_qb"][0.50][pname],
                ranks_store["no_qb"][1.0][pname], n_boot=args.n_boot, seed=args.seed,
            ),
            "no_qb_0.75_vs_1.00": paired_cluster_bootstrap(
                dataset, bench.queries, ranks_store["no_qb"][0.75][pname],
                ranks_store["no_qb"][1.0][pname], n_boot=args.n_boot, seed=args.seed,
            ),
        }
        if bank_by_cat is not None:
            bootstrap[pname]["qb_0.50_vs_1.00"] = paired_cluster_bootstrap(
                dataset, bench.queries, ranks_store["qb_matched"][0.50][pname],
                ranks_store["qb_matched"][1.0][pname], n_boot=args.n_boot, seed=args.seed,
            )
            bootstrap[pname]["qb_0.75_vs_1.00"] = paired_cluster_bootstrap(
                dataset, bench.queries, ranks_store["qb_matched"][0.75][pname],
                ranks_store["qb_matched"][1.0][pname], n_boot=args.n_boot, seed=args.seed,
            )

    # Strictly out-of-fold 5-fold Fisher-LDA lambda_perp.
    oof_lda = oof_5fold_fisher_lda_eval(
        bench, q_pack, gal_by_cat, proto_list, bank_by_cat, tau_model, device, seed=args.seed,
    )
    for pname, _ in proto_list:
        bootstrap[pname]["no_qb_oof_lda_vs_1.00"] = paired_cluster_bootstrap(
            dataset, bench.queries, oof_lda["ranks_no_qb"][pname],
            ranks_store["no_qb"][1.0][pname], n_boot=args.n_boot, seed=args.seed,
        )
        if bank_by_cat is not None:
            bootstrap[pname]["qb_oof_lda_vs_1.00"] = paired_cluster_bootstrap(
                dataset, bench.queries, oof_lda["ranks_qb_matched"][pname],
                ranks_store["qb_matched"][1.0][pname], n_boot=args.n_boot, seed=args.seed,
            )
    oof_lda.pop("ranks_no_qb")
    oof_lda.pop("ranks_qb_matched")

    return {
        "dataset": dataset,
        "tag": tag,
        "run": run_name,
        "epoch": meta.get("epoch"),
        "tau_model": round(tau_model, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "norm_q_par": round(float(q_par.norm(dim=-1).mean().item()), 4),
        "norm_q_perp": round(float(q_perp.norm(dim=-1).mean().item()), 4),
        "mri_train_vs_val": mri,
        "sweep": sweep,
        "oof_fisher_lda": oof_lda,
        "bootstrap": bootstrap,
    }


def _p(dataset, metrics_dict, pname=None):
    if dataset == "cirr":
        return metrics_dict["cirr"]["mean(R@5,Rs@1)"]
    if dataset == "shoes":
        return metrics_dict["shoes"]["mean(R@1,R@10,R@50)"]
    p = pname or "standard"
    return metrics_dict[p]["mean(R@10,R@50)"]


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.clean and args.output_root.exists():
        shutil.rmtree(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    all_summary = {}
    for ds in datasets:
        ds_file = args.output_root / f"{ds}.json"
        if ds_file.exists() and not args.clean:
            import json
            ds_res = json.loads(ds_file.read_text(encoding="utf-8"))
            all_summary[ds] = ds_res
            print(f"\n[Resumed cached {ds} from {ds_file}]", flush=True)
            continue

        print(f"\n================ {ds.upper()} ================", flush=True)
        ds_res = {}
        for tag in ("s42", "s43", "s44", "plain"):
            run_name = SEED_RUNS[ds][tag]
            need_qb = (tag != "plain")
            run_mri = (tag == "s42")
            res = evaluate_checkpoint(ds, tag, run_name, args, device, need_qb=need_qb, run_train_mri=run_mri)
            ds_res[tag] = res

            pname = "standard" if ds == "fashioniq" else ds
            s100 = _p(ds, res["sweep"]["lam_1.00"]["no_qb"], pname)
            s050 = _p(ds, res["sweep"]["lam_0.50"]["no_qb"], pname)
            s075 = _p(ds, res["sweep"]["lam_0.75"]["no_qb"], pname)
            slda = _p(ds, res["oof_fisher_lda"]["no_qb"], pname)
            b50 = res["bootstrap"][pname]["no_qb_0.50_vs_1.00"]
            line = (
                f"  {tag:5s} ({res['elapsed_sec']:5.1f}s) | noQB: "
                f"1.00={s100:.2f} -> 0.50={s050:.2f} ({b50['delta']:+.2f} {b50['ci95']}) "
                f"0.75={s075:.2f} OOF-LDA(lam={res['oof_fisher_lda']['mean_lam']:.2f})={slda:.2f}"
            )
            if need_qb:
                q100 = _p(ds, res["sweep"]["lam_1.00"]["qb_matched"], pname)
                q050 = _p(ds, res["sweep"]["lam_0.50"]["qb_matched"], pname)
                q075 = _p(ds, res["sweep"]["lam_0.75"]["qb_matched"], pname)
                qlda = _p(ds, res["oof_fisher_lda"]["qb_matched"], pname)
                bq50 = res["bootstrap"][pname]["qb_0.50_vs_1.00"]
                line += (
                    f" || Dual: 1.00={q100:.2f} -> 0.50={q050:.2f} ({bq50['delta']:+.2f} {bq50['ci95']}) "
                    f"0.75={q075:.2f} LDA={qlda:.2f}"
                )
            print(line, flush=True)
            if ds == "fashioniq":
                c100 = _p(ds, res["sweep"]["lam_1.00"]["no_qb"], "combiner")
                c050 = _p(ds, res["sweep"]["lam_0.50"]["no_qb"], "combiner")
                bc50 = res["bootstrap"]["combiner"]["no_qb_0.50_vs_1.00"]
                cline = f"        [FIQ 8.6k] noQB: 1.00={c100:.2f} -> 0.50={c050:.2f} ({bc50['delta']:+.2f} {bc50['ci95']})"
                if need_qb:
                    qc100 = _p(ds, res["sweep"]["lam_1.00"]["qb_matched"], "combiner")
                    qc050 = _p(ds, res["sweep"]["lam_0.50"]["qb_matched"], "combiner")
                    bqc50 = res["bootstrap"]["combiner"]["qb_0.50_vs_1.00"]
                    cline += f" || Dual: 1.00={qc100:.2f} -> 0.50={qc050:.2f} ({bqc50['delta']:+.2f} {bqc50['ci95']})"
                print(cline, flush=True)

            if run_mri and res["mri_train_vs_val"] is not None:
                m = res["mri_train_vs_val"]
                print(
                    f"  [Overfitting MRI s42] "
                    f"cos_par: train={m['train']['cos_par_unit']:.4f} val={m['val']['cos_par_unit']:.4f} (gap={m['gap_cos_par']:+.4f}) | "
                    f"cos_perp: train={m['train']['cos_perp_unit']:.4f} val={m['val']['cos_perp_unit']:.4f} (gap={m['gap_cos_perp']:+.4f}) | "
                    f"gap_ratio={m['gap_ratio_perp_over_par']:.2f}x | "
                    f"train_LDA_lam={m['train_in_sample_fisher_lda']['lam_lda']:.3f}",
                    flush=True,
                )

        # Print 3-seed mean summary.
        pnames = ["standard", "combiner"] if ds == "fashioniq" else [ds]
        ds_res["mean_3seed"] = {}
        for pn in pnames:
            noqb_100 = float(np.mean([_p(ds, ds_res[s]["sweep"]["lam_1.00"]["no_qb"], pn) for s in ("s42", "s43", "s44")]))
            noqb_050 = float(np.mean([_p(ds, ds_res[s]["sweep"]["lam_0.50"]["no_qb"], pn) for s in ("s42", "s43", "s44")]))
            noqb_075 = float(np.mean([_p(ds, ds_res[s]["sweep"]["lam_0.75"]["no_qb"], pn) for s in ("s42", "s43", "s44")]))
            noqb_lda = float(np.mean([_p(ds, ds_res[s]["oof_fisher_lda"]["no_qb"], pn) for s in ("s42", "s43", "s44")]))
            qb_100 = float(np.mean([_p(ds, ds_res[s]["sweep"]["lam_1.00"]["qb_matched"], pn) for s in ("s42", "s43", "s44")]))
            qb_050 = float(np.mean([_p(ds, ds_res[s]["sweep"]["lam_0.50"]["qb_matched"], pn) for s in ("s42", "s43", "s44")]))
            qb_075 = float(np.mean([_p(ds, ds_res[s]["sweep"]["lam_0.75"]["qb_matched"], pn) for s in ("s42", "s43", "s44")]))
            qb_lda = float(np.mean([_p(ds, ds_res[s]["oof_fisher_lda"]["qb_matched"], pn) for s in ("s42", "s43", "s44")]))
            sig_noqb = sum(1 for s in ("s42", "s43", "s44") if ds_res[s]["bootstrap"][pn]["no_qb_0.50_vs_1.00"]["gt_zero"])
            sig_qb = sum(1 for s in ("s42", "s43", "s44") if ds_res[s]["bootstrap"][pn]["qb_0.50_vs_1.00"]["gt_zero"])
            ds_res["mean_3seed"][pn] = {
                "no_qb_1.00": round(noqb_100, 3),
                "no_qb_0.50": round(noqb_050, 3),
                "no_qb_0.75": round(noqb_075, 3),
                "no_qb_oof_lda": round(noqb_lda, 3),
                "no_qb_delta_0.50": round(noqb_050 - noqb_100, 3),
                "no_qb_sig_seeds": sig_noqb,
                "qb_1.00": round(qb_100, 3),
                "qb_0.50": round(qb_050, 3),
                "qb_0.75": round(qb_075, 3),
                "qb_oof_lda": round(qb_lda, 3),
                "qb_delta_0.50": round(qb_050 - qb_100, 3),
                "qb_sig_seeds": sig_qb,
            }
            print(
                f"  [3-Seed Mean {pn}] "
                f"noQB: {noqb_100:.2f} -> 0.50={noqb_050:.2f} ({noqb_050-noqb_100:+.2f}, {sig_noqb}/3 CI>0) "
                f"0.75={noqb_075:.2f} LDA={noqb_lda:.2f} || "
                f"Dual: {qb_100:.2f} -> 0.50={qb_050:.2f} ({qb_050-qb_100:+.2f}, {sig_qb}/3 CI>0) "
                f"0.75={qb_075:.2f} LDA={qb_lda:.2f}",
                flush=True,
            )

        write_json(ds_file, ds_res)
        all_summary[ds] = ds_res

    write_json(args.output_root / "summary.json", all_summary)
    print(f"\nSaved 3-seed shrinkage & MRI summary to {args.output_root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
