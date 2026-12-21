"""Round-2 Post-Hoc Rigorous Analysis for V4.1 (PPDS-CIR).

Zero retraining; 100% bit-exact parity with `eval_v2.py` + `metrics.py` via
`probe_v41_rigorous_audit.py` helpers. Produces:
  1. Grouped 5-Fold Out-of-Fold Cross-Validation for Query-Shared Baselines:
     - `cv_shared_global`:         C + a*P + b*E
     - `cv_shared_qgate`:          C + a*gamma(T)*P + b*E
     - `cv_shared_global_plus_cp`: C + a*P + b*E + c*p
     - `cv_shared_qgate_plus_cp`:  C + a*gamma(T)*P + b*E + c*p
     (plus full grid table for cross-dataset universal single-(a,b,c) evaluation).
  2. Exact Boundary-Crossing Candidate Flip Analysis & U/V/S Margin Decomposition:
     - U_j = C_j + gamma*P_j, V_j = C_j + alpha*E_j, S_j = (1-p_j)*U_j + p_j*V_j
     - Delta S = [(1 - p_bar)*Delta U + p_bar*Delta V] + Delta p*(V_bar - U_bar)
     - Decomposes the ACTUAL competitor(s) that crossed cutoff K (R@1/R@5/Rs@1 on CIRR;
       R@10/R@50 on FIQ; R@1/R@10 on Shoes) when moving from C (and C+P) to Full.
  3. Symmetric Endpoint-Infeasible Positive & Negative Case Mining:
     - Positive (`both_endpoints_lose_full_wins`): Full hits R@1 while some competitor f*
       beats target under BOTH U and V (Delta U < 0 and Delta V < 0 -> unreachable by any
       shared lambda in [0, 1]), yet Delta S > 0.
     - Negative (`both_endpoints_win_full_loses`): Both U and V hit R@1 (every shared lambda
       in [0, 1] hits R@1), yet Full misses R@1 (Delta S < 0 vs the new Full Top-1).
     - Exports top visually inspectable candidates with exact image paths and exact U/V/S terms.
  4. Strict Same-Reference Different-Caption Different-Target Subspace Control:
     - Evaluates True B(T) vs SameRef_DiffCap_DiffTgt B(T') strictly on the query subset
       that has an eligible peer (zero fallback to global shuffle).
  5. FIQ Strict Full-Train-Gallery ASIN Disjoint Subset (covering ZCA fit visibility).

Examples (run from CIR_code/):
  python probes/probe_v41_round2_addon.py --dataset cirr --runs cirr-v41-ours cirr-v41-ours-s43 cirr-v41-ours-s44 --clean
  python probes/probe_v41_round2_addon.py --dataset fashioniq --runs fiq-v41-ours-nodict fiq-v41-ours-nodict-s43 fiq-v41-ours-nodict-s44 --clean
  python probes/probe_v41_round2_addon.py --dataset shoes --runs shoes-v41-ours shoes-v41-ours-s43 shoes-v41-ours-s44 --clean
"""

import argparse
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import assets
from data import FASHION_CATEGORIES, load_split
from data_v2 import V2SplitStore
from eval_v2 import active_protocols, encode_unique_gallery, load_v2_checkpoint
from probe_v41_rigorous_audit import (
    apply_qb_bank_to_gallery,
    compute_edit_matrix,
    encode_qb_bank_once,
    encode_queries_full_pack,
    eval_subset_from_records,
    metrics_compact,
    project_edit_dir,
    rank_pack_exact,
)
from runtime import write_json


def cluster_id_for_query(dataset, q):
    """Canonical cluster key: CIRR image-group tuple, or reference image ID on FIQ / Shoes."""
    if dataset == "cirr":
        return tuple(sorted(q.group))
    return q.reference


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=["cirr", "fashioniq", "shoes"])
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--qb-beta", type=float, default=0.50)
    p.add_argument("--qb-tau", type=float, default=14.0)
    p.add_argument("--qb-size", type=int, default=4096)
    p.add_argument("--bootstrap-n", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    p.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    p.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis/v41_round2_addon"))
    p.add_argument("--clip-path", type=Path,
                   default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    p.add_argument("--clean", action="store_true")
    return p.parse_args()


def compute_paired_ci_fixed(dataset, queries, ranks_a, ranks_b, n_boot=2000, seed=42):
    """Clustered paired bootstrap 95% CI with tie-aware two-sided p-value (zeros count 0.5)."""
    keys = [q.key for q in queries]
    gr_a = np.array([ranks_a[k][0] for k in keys], dtype=np.int32)
    gr_b = np.array([ranks_b[k][0] for k in keys], dtype=np.int32)

    if dataset == "cirr":
        sr_a = np.array([ranks_a[k][1] for k in keys], dtype=np.int32)
        sr_b = np.array([ranks_b[k][1] for k in keys], dtype=np.int32)
        specs = [("R@1", gr_a <= 1, gr_b <= 1), ("R@5", gr_a <= 5, gr_b <= 5), ("Rs@1", sr_a <= 1, sr_b <= 1)]
    elif dataset == "shoes":
        specs = [("R@1", gr_a <= 1, gr_b <= 1), ("R@10", gr_a <= 10, gr_b <= 10), ("R@50", gr_a <= 50, gr_b <= 50)]
    else:
        specs = [("R@10", gr_a <= 10, gr_b <= 10), ("R@50", gr_a <= 50, gr_b <= 50)]

    n = len(queries)
    hits = {}
    for name, ha, hb in specs:
        fixed = int(((~ha) & hb).sum())
        broken = int((ha & (~hb)).sum())
        hits[name] = {"fixed": fixed, "broken": broken, "net": fixed - broken,
                      "delta_pp": round(100.0 * (fixed - broken) / n, 4)}

    rng = np.random.default_rng(seed)
    boot_deltas = {}
    if dataset in ("cirr", "shoes"):
        c_map = defaultdict(list)
        for i, q in enumerate(queries):
            c_map[cluster_id_for_query(dataset, q)].append(i)
        clist = [np.array(v, dtype=np.int32) for v in c_map.values()]
        c_lens = np.array([len(c) for c in clist], dtype=np.float64)
        n_c = len(clist)
        draw = rng.integers(0, n_c, size=(n_boot, n_c))
        denom = c_lens[draw].sum(axis=1)
        for name, ha, hb in specs:
            diff = hb.astype(np.float64) - ha.astype(np.float64)
            per_c = np.array([diff[idx].sum() for idx in clist], dtype=np.float64)
            boot_deltas[name] = 100.0 * per_c[draw].sum(axis=1) / denom
        if dataset == "cirr":
            boot_deltas["Avg"] = 0.5 * (boot_deltas["R@5"] + boot_deltas["Rs@1"])
        else:
            boot_deltas["Avg"] = (boot_deltas["R@1"] + boot_deltas["R@10"] + boot_deltas["R@50"]) / 3.0
    else:
        cat_boot = {name: [] for name, _, _ in specs}
        for c in FASHION_CATEGORIES:
            c_map = defaultdict(list)
            for i, q in enumerate(queries):
                if q.category == c:
                    c_map[cluster_id_for_query(dataset, q)].append(i)
            clist = [np.array(v, dtype=np.int32) for v in c_map.values()]
            c_lens = np.array([len(cl) for cl in clist], dtype=np.float64)
            n_c = len(clist)
            draw = rng.integers(0, n_c, size=(n_boot, n_c))
            denom = c_lens[draw].sum(axis=1)
            for name, ha, hb in specs:
                diff = hb.astype(np.float64) - ha.astype(np.float64)
                csum = np.array([diff[idx].sum() for idx in clist], dtype=np.float64)
                cat_boot[name].append(100.0 * csum[draw].sum(axis=1) / denom)
        for name in cat_boot:
            boot_deltas[name] = np.mean(cat_boot[name], axis=0)
        boot_deltas["Avg"] = 0.5 * (boot_deltas["R@10"] + boot_deltas["R@50"])

    ci_out = {}
    for name, arr in boot_deltas.items():
        lo, hi = np.quantile(arr, [0.025, 0.975])
        # Count exact zeros as 0.5 on each side so constant-zero diffs yield p = 1.0.
        p_pos = float((arr > 0.0).mean() + 0.5 * (arr == 0.0).mean())
        p_neg = float((arr < 0.0).mean() + 0.5 * (arr == 0.0).mean())
        ci_out[name] = {
            "mean": round(float(arr.mean()), 4),
            "ci95_lo": round(float(lo), 4),
            "ci95_hi": round(float(hi), 4),
            "p_two_sided": round(float(min(1.0, 2.0 * min(p_pos, p_neg))), 4),
        }
    return {"hits": hits, "clustered_bootstrap_ci95": ci_out}


def assign_grouped_folds(dataset, queries, n_folds=5, seed=42):
    """Deterministically assign each query to a fold keeping clusters intact (stratified by category on FIQ)."""
    rng = np.random.default_rng(seed)
    fold_of_key = {}
    if dataset == "fashioniq":
        for cat in FASHION_CATEGORIES:
            cmap = defaultdict(list)
            for q in queries:
                if q.category == cat:
                    cmap[cluster_id_for_query(dataset, q)].append(q.key)
            cids = sorted(cmap.keys())
            rng.shuffle(cids)
            for idx, cid in enumerate(cids):
                f = idx % n_folds
                for k in cmap[cid]:
                    fold_of_key[k] = f
    else:
        cmap = defaultdict(list)
        for q in queries:
            cmap[cluster_id_for_query(dataset, q)].append(q.key)
        cids = sorted(cmap.keys())
        rng.shuffle(cids)
        for idx, cid in enumerate(cids):
            f = idx % n_folds
            for k in cmap[cid]:
                fold_of_key[k] = f
    return fold_of_key


def fast_query_avg_vec(dataset, pack, sc, mask_ref):
    """Return per-query primary metric value in [0, 100] on GPU for ultra-fast CV inner selection."""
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
        same_rt = pack["src_pos"] == y_pos
        gr = torch.where(same_rt, torch.full_like(gr, sc.shape[1]), gr)

    if dataset == "cirr":
        grp_gt = gt.gather(1, pack["grp_pos"])
        sr = 1 + grp_gt.sum(dim=1)
        return 50.0 * ((gr <= 5).float() + (sr <= 1).float())
    if dataset == "shoes":
        return (100.0 / 3.0) * ((gr <= 1).float() + (gr <= 10).float() + (gr <= 50).float())
    return 50.0 * ((gr <= 10).float() + (gr <= 50).float())


def run_grouped_cv_family(dataset, bench, cat_packs, fold_of_key, n_folds, mask_ref,
                          use_qgate, grid_a, grid_b, grid_c, ex_Full, bootstrap_n, seed):
    """Run grouped K-fold CV for both 2-param (c=0) and 3-param (+c*p) query-shared families.

    Also returns the full grid mean Avg across all queries so a universal cross-dataset
    (a, b) / (a, b, c) can be evaluated post-hoc without any additional GPU pass.
    """
    cats = list(cat_packs.keys())
    fold_arr = {c: np.array([fold_of_key[q.key] for q in cat_packs[c]["queries"]], dtype=np.int32) for c in cats}
    grid_pts = [(a, b, c) for a in grid_a for b in grid_b for c in grid_c]

    # Precompute per-category per-fold sum and count for each grid point in one GPU pass.
    # For FIQ, macro average across categories is maintained inside each fold!
    fold_train_scores = np.zeros((n_folds, len(grid_pts)), dtype=np.float64)
    full_grid_scores = np.zeros(len(grid_pts), dtype=np.float64)

    p_term = {c: (cat_packs[c]["gamma"] * cat_packs[c]["P_raw"] if use_qgate else cat_packs[c]["P_raw"]) for c in cats}
    for gi, (a, b, c_val) in enumerate(tqdm(grid_pts, desc=f"CV grid (qgate={use_qgate})", leave=False)):
        cat_vals = {}
        for cat in cats:
            p = cat_packs[cat]
            sc = p["C"]
            if a != 0.0:
                sc = sc + a * p_term[cat]
            if b != 0.0:
                sc = sc + b * p["E_raw"]
            if c_val != 0.0:
                sc = sc + c_val * p["prox"]
            cat_vals[cat] = fast_query_avg_vec(dataset, p, sc, mask_ref).cpu().numpy()

        full_grid_scores[gi] = float(np.mean([cat_vals[cat].mean() for cat in cats]))
        for f in range(n_folds):
            fold_cat_means = [float(cat_vals[cat][fold_arr[cat] != f].mean()) for cat in cats]
            fold_train_scores[f, gi] = float(np.mean(fold_cat_means))

    idx_c0 = [gi for gi, (_, _, cv) in enumerate(grid_pts) if cv == 0.0]

    def assemble_oof(allowed_indices):
        chosen = []
        oof_scores = {cat: torch.empty_like(cat_packs[cat]["C"]) for cat in cats}
        for f in range(n_folds):
            best_local = max(allowed_indices, key=lambda gi: fold_train_scores[f, gi])
            a, b, cv = grid_pts[best_local]
            chosen.append({"fold": f, "a": a, "b": b, "c": cv, "tr_avg": round(float(fold_train_scores[f, best_local]), 4)})
            for cat in cats:
                p = cat_packs[cat]
                mask_f = torch.as_tensor(fold_arr[cat] == f, device=p["C"].device)
                sc_f = p["C"][mask_f]
                if a != 0.0:
                    sc_f = sc_f + a * p_term[cat][mask_f]
                if b != 0.0:
                    sc_f = sc_f + b * p["E_raw"][mask_f]
                if cv != 0.0:
                    sc_f = sc_f + cv * p["prox"][mask_f]
                oof_scores[cat][mask_f] = sc_f
        m_oof, ex_oof = rank_pack_exact(dataset, cat_packs, oof_scores, mask_ref)
        ci = compute_paired_ci_fixed(dataset, bench.queries, ex_oof["ranks_by_key"], ex_Full["ranks_by_key"],
                                     n_boot=bootstrap_n, seed=seed)
        return {
            "metrics": metrics_compact(m_oof, ex_oof),
            "fold_params": chosen,
            "Full_minus_oof_ci95": ci,
        }

    out_2p = assemble_oof(idx_c0)
    out_3p = assemble_oof(list(range(len(grid_pts))))
    grid_table = {f"{a:.3g}|{b:.3g}|{cv:.3g}": round(float(full_grid_scores[gi]), 4)
                  for gi, (a, b, cv) in enumerate(grid_pts)}
    return out_2p, out_3p, grid_table


def analyze_boundary_flips_and_uvs(dataset, cat_packs, alpha_e, mask_ref,
                                   base_mode="C", export_top_cases=False, image_paths=None):
    """Exact U/V/S decomposition on ACTUAL boundary-crossing competitors and symmetric case mining.

    Endpoints:
      U_j = C_j + gamma * P_j
      V_j = C_j + alpha * E_j
      S_j = (1 - p_j) * U_j + p_j * V_j
    For target t and competitor f:
      Delta S = [(1 - p_bar)*Delta U + p_bar*Delta V] + Delta p*(V_bar - U_bar)
    """
    cutoffs = [("R@1", 1), ("R@5", 5)] if dataset == "cirr" else (
        [("R@1", 1), ("R@10", 10)] if dataset == "shoes" else [("R@10", 10), ("R@50", 50)]
    )

    def summarize_entries(entries):
        if not entries:
            return {"count": 0}
        du = np.array([e["dU"] for e in entries])
        dv = np.array([e["dV"] for e in entries])
        sh = np.array([e["shared_at_pbar"] for e in entries])
        wd = np.array([e["weight_diff"] for e in entries])
        ds = np.array([e["dS"] for e in entries])
        dr = np.array([e["dir_term"] for e in entries])
        pr = np.array([e["prox_term"] for e in entries])
        return {
            "count": len(entries),
            "mean_dU": round(float(du.mean()), 5),
            "mean_dV": round(float(dv.mean()), 5),
            "mean_shared_at_pbar": round(float(sh.mean()), 5),
            "mean_weight_diff": round(float(wd.mean()), 5),
            "mean_dS": round(float(ds.mean()), 5),
            "pct_both_endpoints_neg": round(100.0 * float(((du < 0) & (dv < 0)).mean()), 2),
            "pct_both_endpoints_pos": round(100.0 * float(((du > 0) & (dv > 0)).mean()), 2),
            "pct_weight_diff_pos": round(100.0 * float((wd > 0).mean()), 2),
            "pct_weight_diff_dominates_abs": round(100.0 * float((np.abs(wd) > np.abs(sh)).mean()), 2),
            "pct_dir_dominates_edit_abs": round(100.0 * float((np.abs(dr) > np.abs(pr)).mean()), 2),
            "pct_dir_pos": round(100.0 * float((dr > 0).mean()), 2),
            "pct_prox_pos": round(100.0 * float((pr > 0).mean()), 2),
        }

    flips_by_cut = {name: {"fixed": [], "broken": []} for name, _ in cutoffs}
    if dataset == "cirr":
        flips_by_cut["Rs@1"] = {"fixed": [], "broken": []}

    sym_pos_cases = []
    sym_neg_cases = []
    sym_counts = {
        "n_full_r1": 0,
        "n_both_endpoints_lose_full_wins_r1": 0,
        "n_both_endpoints_win_r1": 0,
        "n_both_endpoints_win_full_loses_r1": 0,
    }

    for cat, pack in cat_packs.items():
        c_m = pack["C"].detach().float()
        gm = pack["gamma"].detach().float()
        p_m = pack["prox"].detach().float()
        P_m = pack["P_raw"].detach().float()
        E_m = pack["E_raw"].detach().float()

        U_m = c_m + gm * P_m
        V_m = c_m + alpha_e * E_m
        S_m = (1.0 - p_m) * U_m + p_m * V_m
        B_m = c_m if base_mode == "C" else (c_m + gm * (1.0 - p_m) * P_m)

        # Mask reference cleanly for competitor selection
        if mask_ref:
            for mat in (U_m, V_m, S_m, B_m):
                mat[pack["row_ar"], pack["src_pos"]] = -1e10

        y_pos = pack["tgt_pos"].cpu().numpy()
        s_pos = pack["src_pos"].cpu().numpy()
        B_np, U_np, V_np, S_np = B_m.cpu().numpy(), U_m.cpu().numpy(), V_m.cpu().numpy(), S_m.cpu().numpy()
        C_np, p_np, P_np, E_np = c_m.cpu().numpy(), p_m.cpu().numpy(), P_m.cpu().numpy(), E_m.cpu().numpy()
        gm_np = gm.squeeze(-1).cpu().numpy()
        g_names = pack["names"]

        def make_entry(qi, ti, fi):
            pt, pf = float(p_np[qi, ti]), float(p_np[qi, fi])
            ut, uf = float(U_np[qi, ti]), float(U_np[qi, fi])
            vt, vf = float(V_np[qi, ti]), float(V_np[qi, fi])
            st, sf = float(S_np[qi, ti]), float(S_np[qi, fi])
            et, ef = float(E_np[qi, ti]), float(E_np[qi, fi])
            pbar = 0.5 * (pt + pf)
            du, dv = ut - uf, vt - vf
            shared = (1.0 - pbar) * du + pbar * dv
            wdiff = (pt - pf) * (0.5 * (vt + vf) - 0.5 * (ut + uf))
            return {
                "dU": du, "dV": dv, "shared_at_pbar": shared, "weight_diff": wdiff, "dS": st - sf,
                "dir_term": alpha_e * pbar * (et - ef),
                "prox_term": alpha_e * 0.5 * (et + ef) * (pt - pf),
                "pt": pt, "pf": pf,
            }

        for i, q_obj in enumerate(pack["queries"]):
            ti = int(y_pos[i])
            si = int(s_pos[i])
            if mask_ref and si == ti:
                continue

            b_row, u_row, v_row, s_row = B_np[i], U_np[i], V_np[i], S_np[i]
            b_gt = b_row > b_row[ti]
            s_gt = s_row > s_row[ti]
            u_gt = u_row > u_row[ti]
            v_gt = v_row > v_row[ti]
            b_gt[ti] = s_gt[ti] = u_gt[ti] = v_gt[ti] = False
            if mask_ref:
                b_gt[si] = s_gt[si] = u_gt[si] = v_gt[si] = False

            b_rank = 1 + int(b_gt.sum())
            s_rank = 1 + int(s_gt.sum())
            u_rank = 1 + int(u_gt.sum())
            v_rank = 1 + int(v_gt.sum())

            # Actual boundary-crossing competitors for each cutoff K
            overtaken = np.where((b_row >= b_row[ti]) & (s_row < s_row[ti]))[0]
            overtaken = [int(x) for x in overtaken if x != ti and (not mask_ref or x != si)]
            overtakers = np.where((b_row <= b_row[ti]) & (s_row > s_row[ti]))[0]
            overtakers = [int(x) for x in overtakers if x != ti and (not mask_ref or x != si)]

            for cname, k_cut in cutoffs:
                if b_rank > k_cut and s_rank <= k_cut and overtaken:
                    # Highest-base-scoring competitor that target actually overtook to enter Top-K
                    decisive_f = max(overtaken, key=lambda x: float(b_row[x]))
                    flips_by_cut[cname]["fixed"].append(make_entry(i, ti, decisive_f))
                elif b_rank <= k_cut and s_rank > k_cut and overtakers:
                    # Highest-full-scoring overtaker that pushed target out of Top-K
                    decisive_f = max(overtakers, key=lambda x: float(s_row[x]))
                    flips_by_cut[cname]["broken"].append(make_entry(i, ti, decisive_f))

            if dataset == "cirr":
                grp = [int(x) for x in pack["grp_pos"][i].cpu().tolist() if int(x) != ti and (not mask_ref or int(x) != si)]
                b_sr = 1 + sum(1 for m in grp if b_row[m] > b_row[ti])
                s_sr = 1 + sum(1 for m in grp if s_row[m] > s_row[ti])
                if b_sr > 1 and s_sr == 1:
                    ot_s = [m for m in grp if b_row[m] >= b_row[ti] and s_row[m] < s_row[ti]]
                    if ot_s:
                        flips_by_cut["Rs@1"]["fixed"].append(make_entry(i, ti, max(ot_s, key=lambda x: float(b_row[x]))))
                elif b_sr == 1 and s_sr > 1:
                    ok_s = [m for m in grp if b_row[m] <= b_row[ti] and s_row[m] > s_row[ti]]
                    if ok_s:
                        flips_by_cut["Rs@1"]["broken"].append(make_entry(i, ti, max(ok_s, key=lambda x: float(s_row[x]))))

            # Symmetric endpoint-infeasible R@1 positive & negative mining (only once under base_mode=="C")
            if base_mode == "C":
                if s_rank == 1:
                    sym_counts["n_full_r1"] += 1
                    both_beat = np.where(u_gt & v_gt)[0]
                    if len(both_beat) > 0:
                        sym_counts["n_both_endpoints_lose_full_wins_r1"] += 1
                        if export_top_cases:
                            # Pick the competitor with worst combined endpoint loss against target
                            f_star = int(both_beat[np.argmax((u_row[both_beat] - u_row[ti]) + (v_row[both_beat] - v_row[ti]))])
                            ent = make_entry(i, ti, f_star)
                            # Score visual clarity: large negative max(dU, dV), clear positive dS, clean caption
                            clarity = min(-ent["dU"], -ent["dV"]) + 0.5 * ent["dS"]
                            sym_pos_cases.append({
                                "clarity": round(float(clarity), 5),
                                "dataset": dataset, "category": cat, "query_key": q_obj.key,
                                "caption": q_obj.caption, "ref_name": q_obj.reference,
                                "comp_name": g_names[f_star], "tgt_name": g_names[ti],
                                "ref_path": str(image_paths[q_obj.reference]) if image_paths else "",
                                "comp_path": str(image_paths[g_names[f_star]]) if image_paths else "",
                                "tgt_path": str(image_paths[g_names[ti]]) if image_paths else "",
                                "base_C_rank": b_rank, "U_rank": u_rank, "V_rank": v_rank, "Full_rank": s_rank,
                                "gamma": round(float(gm_np[i]), 4), "alpha_e": alpha_e,
                                "comp": {"C": round(float(C_np[i, f_star]), 4), "p": round(float(p_np[i, f_star]), 4),
                                         "P": round(float(P_np[i, f_star]), 4), "E": round(float(E_np[i, f_star]), 4),
                                         "U": round(float(U_np[i, f_star]), 4), "V": round(float(V_np[i, f_star]), 4),
                                         "S": round(float(S_np[i, f_star]), 4)},
                                "tgt": {"C": round(float(C_np[i, ti]), 4), "p": round(float(p_np[i, ti]), 4),
                                        "P": round(float(P_np[i, ti]), 4), "E": round(float(E_np[i, ti]), 4),
                                        "U": round(float(U_np[i, ti]), 4), "V": round(float(V_np[i, ti]), 4),
                                        "S": round(float(S_np[i, ti]), 4)},
                                "decomp": {k: round(float(v), 5) for k, v in ent.items()},
                            })

                if u_rank == 1 and v_rank == 1:
                    sym_counts["n_both_endpoints_win_r1"] += 1
                    if s_rank > 1:
                        sym_counts["n_both_endpoints_win_full_loses_r1"] += 1
                        if export_top_cases:
                            s_no_t = s_row.copy()
                            s_no_t[ti] = -1e10
                            if mask_ref:
                                s_no_t[si] = -1e10
                            f_star = int(np.argmax(s_no_t))
                            ent = make_entry(i, ti, f_star)
                            clarity = min(ent["dU"], ent["dV"]) + 0.5 * (-ent["dS"])
                            sym_neg_cases.append({
                                "clarity": round(float(clarity), 5),
                                "dataset": dataset, "category": cat, "query_key": q_obj.key,
                                "caption": q_obj.caption, "ref_name": q_obj.reference,
                                "comp_name": g_names[f_star], "tgt_name": g_names[ti],
                                "ref_path": str(image_paths[q_obj.reference]) if image_paths else "",
                                "comp_path": str(image_paths[g_names[f_star]]) if image_paths else "",
                                "tgt_path": str(image_paths[g_names[ti]]) if image_paths else "",
                                "base_C_rank": b_rank, "U_rank": u_rank, "V_rank": v_rank, "Full_rank": s_rank,
                                "gamma": round(float(gm_np[i]), 4), "alpha_e": alpha_e,
                                "comp": {"C": round(float(C_np[i, f_star]), 4), "p": round(float(p_np[i, f_star]), 4),
                                         "P": round(float(P_np[i, f_star]), 4), "E": round(float(E_np[i, f_star]), 4),
                                         "U": round(float(U_np[i, f_star]), 4), "V": round(float(V_np[i, f_star]), 4),
                                         "S": round(float(S_np[i, f_star]), 4)},
                                "tgt": {"C": round(float(C_np[i, ti]), 4), "p": round(float(p_np[i, ti]), 4),
                                        "P": round(float(P_np[i, ti]), 4), "E": round(float(E_np[i, ti]), 4),
                                        "U": round(float(U_np[i, ti]), 4), "V": round(float(V_np[i, ti]), 4),
                                        "S": round(float(S_np[i, ti]), 4)},
                                "decomp": {k: round(float(v), 5) for k, v in ent.items()},
                            })

    out = {
        "boundary_flips": {
            cname: {"fixed": summarize_entries(d["fixed"]), "broken": summarize_entries(d["broken"])}
            for cname, d in flips_by_cut.items()
        }
    }
    if base_mode == "C":
        out["symmetric_endpoint_r1_counts"] = sym_counts
        if export_top_cases:
            sym_pos_cases.sort(key=lambda x: x["clarity"], reverse=True)
            sym_neg_cases.sort(key=lambda x: x["clarity"], reverse=True)
            out["top_symmetric_pos_cases"] = sym_pos_cases[:10]
            out["top_symmetric_neg_cases"] = sym_neg_cases[:10]
    return out


def audit_single_run_addon(args, run_name, is_first_seed=False):
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = args.runs_root / args.dataset / run_name / "train" / "best.pt"
    out_dir = args.output_root / args.dataset / run_name
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "round2_addon.json"
    if out_json.is_file() and not args.clean:
        print(f"[RESUME] Loading {out_json}", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    print(f"\n========== ROUND-2 ADDON | {args.dataset} / {run_name} ==========", flush=True)
    model, meta = load_v2_checkpoint(ckpt, args.clip_path, device)
    use_dict = bool(meta.get("use_dict", True))
    zca_eps = float(meta.get("zca_eps", 0.05))
    ssl_field = str(meta.get("ssl_field", "cls"))
    alpha_e = float(meta.get("edit_alpha", 0.25))
    max_rank = int(meta.get("edit_rank", 8))

    bench = load_split(args.data_root, args.dataset, "val", 0, show_progress=False, combiner_text=use_dict)
    store = V2SplitStore(
        args.assets_root, args.dataset, "val",
        need_clip_cache=False, need_dino_cls=True,
        need_zca=True, zca_dataset=args.dataset, zca_eps=zca_eps, ssl_field=ssl_field,
    )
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
        bench.image_paths, max_rank, include_empty_q0=False,
    )

    # Strict Same-Reference Different-Caption Different-Target peer map (zero fallback!)
    rng = np.random.default_rng(args.seed)
    ref_to_qidx = defaultdict(list)
    for qi, q in enumerate(bench.queries):
        ref_to_qidx[(q.category, q.reference)].append(qi)
    strict_sref_keys = set()
    strict_perm = np.arange(len(bench.queries))
    for qi, q in enumerate(bench.queries):
        peers = [j for j in ref_to_qidx[(q.category, q.reference)]
                 if j != qi and bench.queries[j].target != q.target
                 and bench.queries[j].caption.strip().lower() != q.caption.strip().lower()]
        if peers:
            strict_perm[qi] = peers[int(rng.integers(0, len(peers)))]
            strict_sref_keys.add(q.key)
    b_strict_sref_all = q_pack["b_ft"][torch.tensor(strict_perm, dtype=torch.long)]

    # Strict FIQ full-train-gallery ASIN disjoint set (includes ZCA train fit images!)
    fiq_strict_gal_disjoint_keys = None
    if args.dataset == "fashioniq":
        tr_gal_asins = set()
        for g_list in tr_bench.galleries.values():
            tr_gal_asins.update(g_list)
        if tr_bench.index_galleries:
            for g_list in tr_bench.index_galleries.values():
                tr_gal_asins.update(g_list)
        for q in tr_bench.queries:
            tr_gal_asins.add(q.reference)
            if q.target is not None:
                tr_gal_asins.add(q.target)
        # Also include exact train ZCA index image IDs
        tr_zca_ids = set(assets.read_index(assets.split_dir(args.assets_root, args.dataset, "global", "train")))
        tr_all_seen = tr_gal_asins | tr_zca_ids
        fiq_strict_gal_disjoint_keys = {
            q.key for q in bench.queries if (q.reference not in tr_all_seen and q.target not in tr_all_seen)
        }

    fold_of_key = assign_grouped_folds(args.dataset, bench.queries, n_folds=args.n_folds, seed=args.seed)
    grid_a_gam = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    grid_a_glob = [0.0, 0.02, 0.04, 0.06, 0.09, 0.12, 0.16]
    grid_b = [0.0, 0.03, 0.06, 0.10, 0.15, 0.20, 0.25, 0.30]
    grid_c = [-0.15, -0.10, -0.06, -0.03, 0.0, 0.03, 0.06, 0.10, 0.15, 0.20, 0.25]

    proto_list = active_protocols(bench.dataset, "both")
    protocol_results = {}

    for pname, mask_ref in proto_list:
        print(f"  [Protocol: {pname} | mask_ref={mask_ref}]", flush=True)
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
            gm = q_pack["gamma"][q_idx].to(device).float()
            self_m = (torch.as_tensor(r_rows, device=device).unsqueeze(1)
                      == torch.as_tensor(g_rows, device=device).unsqueeze(0))

            c_mat = qv @ gv.t()
            if qb is not None and args.qb_beta > 0.0:
                c_mat = c_mat - float(args.qb_beta) * qb.unsqueeze(0)
            prox = (vr @ gv.t()).clamp(0.0, 1.0)
            p_raw = (rz @ gz.t()).masked_fill(self_m, 0.0)

            d_real = project_edit_dir(qv, vr, q_pack["b_ft"][q_idx].to(device))
            d_sref = project_edit_dir(qv, vr, b_strict_sref_all[q_idx].to(device))
            e_raw, _, _ = compute_edit_matrix(d_real, vr, gv, self_m)
            e_sref, _, _ = compute_edit_matrix(d_sref, vr, gv, self_m)

            queries_cat = [bench.queries[i] for i in q_idx]
            src_pos = torch.tensor([g_pos.get(q.reference, -1) for q in queries_cat], dtype=torch.long, device=device)
            if mask_ref and (src_pos < 0).any():
                raise RuntimeError(f"Missing reference in gallery for {args.dataset}/{pname}/{cat}")
            tgt_pos = torch.tensor([g_pos[q.target] for q in queries_cat], dtype=torch.long, device=device)
            grp_pos = (torch.tensor([[g_pos[m] for m in q.group] for q in queries_cat], dtype=torch.long, device=device)
                       if args.dataset == "cirr" else None)

            cat_packs[cat] = {
                "queries": queries_cat, "names": names, "pos": g_pos,
                "row_ar": torch.arange(len(queries_cat), device=device),
                "src_pos": src_pos, "tgt_pos": tgt_pos, "grp_pos": grp_pos,
                "C": c_mat, "prox": prox, "P_raw": p_raw, "E_raw": e_raw, "E_sref": e_sref, "gamma": gm,
            }

        # Exact Full, C, and Strict Same-Ref swapped B(T')
        m_C, ex_C = rank_pack_exact(args.dataset, cat_packs, {c: p["C"] for c, p in cat_packs.items()}, mask_ref)
        m_Full, ex_Full = rank_pack_exact(
            args.dataset, cat_packs,
            {c: p["C"] + p["gamma"] * (1.0 - p["prox"]) * p["P_raw"] + alpha_e * p["prox"] * p["E_raw"]
             for c, p in cat_packs.items()},
            mask_ref,
        )
        m_Sref, ex_Sref = rank_pack_exact(
            args.dataset, cat_packs,
            {c: p["C"] + p["gamma"] * (1.0 - p["prox"]) * p["P_raw"] + alpha_e * p["prox"] * p["E_sref"]
             for c, p in cat_packs.items()},
            mask_ref,
        )

        # 1) Grouped 5-fold CV for query-shared baselines (2-param and +c*p)
        cv_qgate_2p, cv_qgate_3p, grid_qgate = run_grouped_cv_family(
            args.dataset, bench, cat_packs, fold_of_key, args.n_folds, mask_ref,
            True, grid_a_gam, grid_b, grid_c, ex_Full, args.bootstrap_n, args.seed,
        )
        cv_glob_2p, cv_glob_3p, grid_glob = run_grouped_cv_family(
            args.dataset, bench, cat_packs, fold_of_key, args.n_folds, mask_ref,
            False, grid_a_glob, grid_b, grid_c, ex_Full, args.bootstrap_n, args.seed,
        )

        # 2) Exact boundary-crossing candidate flips & U/V/S decomposition + symmetric case mining
        uvs_vs_C = analyze_boundary_flips_and_uvs(
            args.dataset, cat_packs, alpha_e, mask_ref, base_mode="C",
            export_top_cases=is_first_seed, image_paths=bench.image_paths,
        )
        uvs_vs_CP = analyze_boundary_flips_and_uvs(
            args.dataset, cat_packs, alpha_e, mask_ref, base_mode="CP", export_top_cases=False,
        )

        # 3) Strict SameRef DiffCap DiffTgt subset evaluation (zero fallback)
        strict_sref_eval = {
            "n_eligible_queries": len(strict_sref_keys),
            "coverage_pct": round(100.0 * len(strict_sref_keys) / len(bench.queries), 2),
            "C": eval_subset_from_records(args.dataset, ex_C["records"], strict_sref_keys),
            "True_B_T": eval_subset_from_records(args.dataset, ex_Full["records"], strict_sref_keys),
            "SameRef_DiffCap_DiffTgt_B": eval_subset_from_records(args.dataset, ex_Sref["records"], strict_sref_keys),
        }

        # 4) FIQ strict full-train-gallery + ZCA-index ASIN disjoint subset
        fiq_strict_disjoint = None
        if fiq_strict_gal_disjoint_keys is not None:
            fiq_strict_disjoint = {
                "n_disjoint_queries": len(fiq_strict_gal_disjoint_keys),
                "n_removed_queries": len(bench.queries) - len(fiq_strict_gal_disjoint_keys),
                "C": eval_subset_from_records(args.dataset, ex_C["records"], fiq_strict_gal_disjoint_keys),
                "Full": eval_subset_from_records(args.dataset, ex_Full["records"], fiq_strict_gal_disjoint_keys),
            }

        protocol_results[pname] = {
            "C_exact": metrics_compact(m_C, ex_C),
            "Full_exact": metrics_compact(m_Full, ex_Full),
            "grouped_5fold_cv": {
                "qgate_a_gP_bE": cv_qgate_2p,
                "qgate_a_gP_bE_cp": cv_qgate_3p,
                "global_a_P_bE": cv_glob_2p,
                "global_a_P_bE_cp": cv_glob_3p,
            },
            "grid_full_avg_qgate": grid_qgate,
            "uvs_boundary_vs_C": uvs_vs_C,
            "uvs_boundary_vs_CP": uvs_vs_CP,
            "strict_same_ref_diff_cap_tgt": strict_sref_eval,
            "fiq_strict_full_train_disjoint": fiq_strict_disjoint,
        }

    report = {
        "dataset": args.dataset, "run": run_name, "seed": int(meta.get("seed", 42)),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "results": protocol_results,
    }
    write_json(out_json, report)
    print(f"Saved {out_json} ({report['elapsed_sec']}s)", flush=True)
    return report


def aggregate_3seed_addon(dataset, run_names, reports):
    out = {"dataset": dataset, "runs": run_names, "protocols": {}}
    for pname in reports[0]["results"]:
        p0 = reports[0]["results"][pname]
        def agg(vals):
            arr = np.array(vals, dtype=np.float64)
            return {"mean": round(float(arr.mean()), 4),
                    "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
                    "values": [round(float(x), 4) for x in arr]}

        full_v = [r["results"][pname]["Full_exact"]["Avg"] for r in reports]
        c_v = [r["results"][pname]["C_exact"]["Avg"] for r in reports]
        cv_summary = {}
        for k in ("qgate_a_gP_bE", "qgate_a_gP_bE_cp", "global_a_P_bE", "global_a_P_bE_cp"):
            vals = [r["results"][pname]["grouped_5fold_cv"][k]["metrics"]["Avg"] for r in reports]
            diffs = [f - v for f, v in zip(full_v, vals)]
            cis = [r["results"][pname]["grouped_5fold_cv"][k]["Full_minus_oof_ci95"]["clustered_bootstrap_ci95"]["Avg"]
                   for r in reports]
            n_excl0 = sum(1 for c in cis if (c["ci95_lo"] > 0 or c["ci95_hi"] < 0))
            cv_summary[k] = {
                "Avg": agg(vals),
                "Full_minus_cv": agg(diffs),
                "n_seeds_ci95_excl_zero": n_excl0,
                "per_seed_ci95": cis,
            }

        sym_keys = list(p0["uvs_boundary_vs_C"]["symmetric_endpoint_r1_counts"].keys())
        sym_agg = {sk: agg([r["results"][pname]["uvs_boundary_vs_C"]["symmetric_endpoint_r1_counts"][sk] for r in reports])
                   for sk in sym_keys}

        sref_true = [r["results"][pname]["strict_same_ref_diff_cap_tgt"]["True_B_T"]["Avg"] for r in reports]
        sref_swap = [r["results"][pname]["strict_same_ref_diff_cap_tgt"]["SameRef_DiffCap_DiffTgt_B"]["Avg"] for r in reports]

        # Average full grid table across seeds for cross-dataset single-(a,b,c) lookup
        grid_keys = list(p0["grid_full_avg_qgate"].keys())
        grid_mean = {gk: round(float(np.mean([r["results"][pname]["grid_full_avg_qgate"][gk] for r in reports])), 4)
                     for gk in grid_keys}

        out["protocols"][pname] = {
            "C_Avg": agg(c_v),
            "Full_Avg": agg(full_v),
            "grouped_5fold_cv": cv_summary,
            "symmetric_endpoint_r1_counts": sym_agg,
            "strict_same_ref_diff_cap_tgt": {
                "n_eligible_queries": p0["strict_same_ref_diff_cap_tgt"]["n_eligible_queries"],
                "coverage_pct": p0["strict_same_ref_diff_cap_tgt"]["coverage_pct"],
                "True_B_T_Avg": agg(sref_true),
                "Swapped_B_Avg": agg(sref_swap),
                "delta": agg([t - s for t, s in zip(sref_true, sref_swap)]),
            },
            "grid_3seed_mean_qgate": grid_mean,
        }
        if p0["fiq_strict_full_train_disjoint"] is not None:
            dc = [r["results"][pname]["fiq_strict_full_train_disjoint"]["C"]["Avg"] for r in reports]
            df = [r["results"][pname]["fiq_strict_full_train_disjoint"]["Full"]["Avg"] for r in reports]
            out["protocols"][pname]["fiq_strict_full_train_disjoint"] = {
                "n_disjoint_queries": p0["fiq_strict_full_train_disjoint"]["n_disjoint_queries"],
                "C_Avg": agg(dc), "Full_Avg": agg(df), "delta": agg([f - c for f, c in zip(df, dc)]),
            }
    return out


def main():
    args = parse_args()
    reports = []
    for idx, run_name in enumerate(args.runs):
        reports.append(audit_single_run_addon(args, run_name, is_first_seed=(idx == 0)))
    summary = aggregate_3seed_addon(args.dataset, args.runs, reports)
    out_sum = args.output_root / args.dataset / "summary_3seed_addon.json"
    write_json(out_sum, summary)
    print(f"\nSaved 3-seed addon summary: {out_sum}", flush=True)


if __name__ == "__main__":
    main()
