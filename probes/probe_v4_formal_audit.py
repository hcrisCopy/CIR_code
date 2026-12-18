"""Formal V4.0 PPDS-CIR Causal Audit, Sensitivity Curve, and Proximity-Regime Telemetry.

Runs on trained V4.0 checkpoints (`cirr-v4-ours`, `fiq-v4-ours-nodict`, `shoes-v4-ours`) in ~30s
per dataset and writes complete publication-ready JSON data to:
  ../CIR_data/analysis/v4_formal_audit/<dataset>/<run>/audit.json

Covers:
  1. Component decomposition (`ab_clip`, `ab_zca`, `ab_edit`, `ppds_full`).
  2. 8-control counterfactual causal audit (Fig. 3):
       `B_SHUF`, `B_RAND`, `ONLY_ref_bias`, `CONST_prox`, `CONST_pi`,
       `INVERT_1m_pi`, `DINO_SHUF`, `DINO_CONST1`.
  3. Sensitivity flatness curve over alpha_E in [0.00 .. 0.45] (Fig. 4a).
  4. Real empirical proximity pi(r, j) distributions for true targets, top-10 hard CLIP
     false positives, and gallery / CIRR-subset negatives (Fig. 2b).

Example (run from CIR_code/):
  python probes/probe_v4_formal_audit.py --dataset cirr --run cirr-v4-ours --clean
  python probes/probe_v4_formal_audit.py --dataset fashioniq --run fiq-v4-ours-nodict --clean
  python probes/probe_v4_formal_audit.py --dataset shoes --run shoes-v4-ours --clean
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import assets
from data import load_split
from data_v2 import V2SplitStore
from eval_v2 import active_protocols, compute_train_qb_biases, encode_unique_gallery, load_v2_checkpoint
from probe_dual_regime_unified import build_random_matched_bases, encode_queries_pack, eval_score_dict
from probe_pi1_causal_audit import compute_decomposed_subspace_terms
from runtime import write_json


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=["cirr", "fashioniq", "shoes"])
    p.add_argument("--run", required=True)
    p.add_argument("--qb-beta", type=float, default=0.50)
    p.add_argument("--qb-tau", type=float, default=14.0)
    p.add_argument("--qb-size", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    p.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    p.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis/v4_formal_audit"))
    p.add_argument("--clip-path", type=Path,
                   default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    p.add_argument("--clean", action="store_true")
    return p.parse_args()


def hist_20(vals):
    """Return 20-bin normalized histogram on [0, 1] plus mean and quantiles."""
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"count": 0, "mean": 0.0, "q25": 0.0, "q50": 0.0, "q75": 0.0, "bins": [0.0] * 20}
    counts, _ = np.histogram(np.clip(arr, 0.0, 1.0), bins=20, range=(0.0, 1.0))
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 4),
        "q25": round(float(np.quantile(arr, 0.25)), 4),
        "q50": round(float(np.quantile(arr, 0.50)), 4),
        "q75": round(float(np.quantile(arr, 0.75)), 4),
        "bins": [round(float(c / arr.size), 5) for c in counts],
    }


def main():
    args = parse_args()
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = args.runs_root / args.dataset / args.run / "train" / "best.pt"
    out_dir = args.output_root / args.dataset / args.run
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, meta = load_v2_checkpoint(ckpt, args.clip_path, device)
    use_dict = bool(meta.get("use_dict", True))
    zca_eps = float(meta.get("zca_eps", 0.05))
    ssl_field = str(meta.get("ssl_field", "cls"))
    anneal_k = float(meta.get("twin_anneal_k", 4.0))
    edit_alpha_main = float(meta.get("edit_alpha", 0.35))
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
    if args.qb_beta > 0.0:
        compute_train_qb_biases(
            model, args.data_root, args.assets_root, args.dataset, gal_union, device,
            batch_size=args.batch_size, num_workers=args.num_workers,
            qb_size=args.qb_size, qb_tau=args.qb_tau, qb_mode="lse",
            basis=meta.get("basis", "static"), show_progress=False,
            qb_dataset=args.dataset, use_dict=use_dict, ssl_field=ssl_field, zca_eps=zca_eps,
        )

    q_pack = encode_queries_pack(
        model, store, bench.queries, device, args.batch_size, args.num_workers, bench.image_paths, max_rank,
    )
    q_c_all = q_pack["q_c"]
    v_ref_all = q_pack["v_ref"]
    gamma_all = q_pack["gamma"]
    b_ft_all = q_pack["b_ft"]
    ranks_all = q_pack["ranks"]
    ref_rows_all = q_pack["ref_rows"]

    gamma_np = gamma_all.squeeze(-1).numpy()
    gamma_stats = {
        "mean": round(float(gamma_np.mean()), 5),
        "std": round(float(gamma_np.std()), 5),
        "q10": round(float(np.quantile(gamma_np, 0.10)), 5),
        "q50": round(float(np.quantile(gamma_np, 0.50)), 5),
        "q90": round(float(np.quantile(gamma_np, 0.90)), 5),
    }

    rng = np.random.default_rng(args.seed)
    shuf_q = torch.tensor(rng.permutation(len(bench.queries)), dtype=torch.long)
    b_shuf_all = b_ft_all[shuf_q]
    b_rand_all = build_random_matched_bases(ranks_all, q_c_all.shape[1], max_rank, seed=args.seed)

    proto_list = active_protocols(bench.dataset, "both")
    alphas = [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]

    all_results = {}
    prox_telemetry = {}
    for pname, mask_ref in proto_list:
        g_dict = bench.index_galleries if (bench.dataset == "fashioniq" and pname == "standard") else bench.galleries
        c_by_cat, zca_by_cat, zca_shuf_by_cat, zca_c1_by_cat = {}, {}, {}, {}
        prox_by_cat, g_by_cat = {}, {}
        real_edot, shuf_edot, rand_edot, rbias_by_cat = {}, {}, {}, {}
        pos_pi, hardfp_pi, subneg_pi, randneg_pi = [], [], [], []
        g_info = {}

        for cat in dict.fromkeys(q.category for q in bench.queries):
            q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
            names = g_dict[cat]
            u_pos = gal_union[cat]["pos"]
            take = torch.tensor([u_pos[n] for n in names], dtype=torch.long, device=device)
            g_rows = [store.row_of[n] for n in names]
            g_pos = {n: i for i, n in enumerate(names)}
            g_info[cat] = {"names": names, "pos": g_pos}

            gv = gal_union[cat]["vec"][take].float()
            qb = gal_union[cat]["qb_bias"][take].float() if "qb_bias" in gal_union[cat] else None
            gz = store.zca_slice(g_rows, device).float()

            qv = q_c_all[q_idx].to(device).float()
            vr = v_ref_all[q_idx].to(device).float()
            gm = gamma_all[q_idx].to(device).float()
            r_rows = [ref_rows_all[i] for i in q_idx]
            rz = store.zca_slice(r_rows, device).float()

            self_m = (
                torch.as_tensor(r_rows, device=device).unsqueeze(1)
                == torch.as_tensor(g_rows, device=device).unsqueeze(0)
            )
            c_mat = qv @ gv.t()
            if qb is not None and args.qb_beta > 0.0:
                c_mat = c_mat - float(args.qb_beta) * qb.unsqueeze(0)
            prox = (vr @ gv.t()).clamp(0.0, 1.0)
            ann = (1.0 - prox.pow(anneal_k))

            s_zca = (ann * (rz @ gz.t())).masked_fill(self_m, 0.0)
            perm_g = torch.tensor(rng.permutation(len(names)), dtype=torch.long, device=device)
            s_zca_shuf = (ann * (rz @ gz[perm_g].t())).masked_fill(self_m, 0.0)
            s_zca_c1 = ann.masked_fill(self_m, 0.0)

            d_real = compute_decomposed_subspace_terms(qv, vr, gv, b_ft_all[q_idx], self_m)
            d_shuf = compute_decomposed_subspace_terms(qv, vr, gv, b_shuf_all[q_idx], self_m)
            d_rand = compute_decomposed_subspace_terms(qv, vr, gv, b_rand_all[q_idx], self_m)

            c_by_cat[cat] = c_mat.cpu()
            zca_by_cat[cat] = s_zca.cpu()
            zca_shuf_by_cat[cat] = s_zca_shuf.cpu()
            zca_c1_by_cat[cat] = s_zca_c1.cpu()
            prox_by_cat[cat] = prox.cpu()
            g_by_cat[cat] = gm.cpu()
            real_edot[cat] = d_real["exec_dot"].cpu()
            shuf_edot[cat] = d_shuf["exec_dot"].cpu()
            rand_edot[cat] = d_rand["exec_dot"].cpu()
            rbias_by_cat[cat] = d_real["ref_bias"].cpu()

            # Collect proximity regime telemetry (Fig. 2b) on primary protocol only.
            prox_cpu = prox.cpu().numpy()
            c_cpu = c_mat.cpu()
            if mask_ref:
                c_cpu = c_cpu.masked_fill(self_m.cpu(), -1e9)
            top12 = torch.topk(c_cpu, min(12, len(names)), dim=-1).indices.numpy()
            for loc_i, qi in enumerate(q_idx):
                q_obj = bench.queries[qi]
                ti = g_pos[q_obj.target]
                pos_pi.append(float(prox_cpu[loc_i, ti]))
                fp_taken = 0
                for cand_j in top12[loc_i]:
                    if int(cand_j) == ti:
                        continue
                    hardfp_pi.append(float(prox_cpu[loc_i, int(cand_j)]))
                    fp_taken += 1
                    if fp_taken >= 10:
                        break
                if q_obj.group:
                    for member in q_obj.group:
                        if member != q_obj.reference and member != q_obj.target and member in g_pos:
                            subneg_pi.append(float(prox_cpu[loc_i, g_pos[member]]))
                # Sample 10 random negatives per query for background distribution.
                r_samp = rng.integers(0, len(names), size=10)
                for rj in r_samp:
                    if int(rj) != ti:
                        randneg_pi.append(float(prox_cpu[loc_i, int(rj)]))

        def run_eval(fn):
            s_dict = {cat: fn(cat) for cat in g_info}
            return eval_score_dict(bench, g_info, s_dict, mask_ref)

        # 1) Component decomposition
        decomp = {
            "ab_clip": run_eval(lambda c: c_by_cat[c]),
            "ab_zca": run_eval(lambda c: c_by_cat[c] + g_by_cat[c] * zca_by_cat[c]),
            "ab_edit": run_eval(lambda c: c_by_cat[c] + edit_alpha_main * prox_by_cat[c] * real_edot[c]),
            "ppds_full": run_eval(lambda c: c_by_cat[c] + g_by_cat[c] * zca_by_cat[c] + edit_alpha_main * prox_by_cat[c] * real_edot[c]),
        }

        # 2) 8-Control Counterfactual Causal Audit (at edit_alpha_main = 0.35)
        mean_prox = {c: float(prox_by_cat[c].mean().item()) for c in g_info}
        rms_edot = {c: float(real_edot[c].pow(2).mean().sqrt().item()) for c in g_info}
        controls = {
            "REAL_ppds": decomp["ppds_full"],
            "B_SHUF": run_eval(lambda c: c_by_cat[c] + g_by_cat[c] * zca_by_cat[c] + edit_alpha_main * prox_by_cat[c] * shuf_edot[c]),
            "B_RAND": run_eval(lambda c: c_by_cat[c] + g_by_cat[c] * zca_by_cat[c] + edit_alpha_main * prox_by_cat[c] * rand_edot[c]),
            "ONLY_ref_bias": run_eval(lambda c: c_by_cat[c] + g_by_cat[c] * zca_by_cat[c] + edit_alpha_main * prox_by_cat[c] * rbias_by_cat[c]),
            "CONST_prox": run_eval(lambda c: c_by_cat[c] + g_by_cat[c] * zca_by_cat[c] + edit_alpha_main * prox_by_cat[c] * rms_edot[c]),
            "CONST_pi": run_eval(lambda c: c_by_cat[c] + g_by_cat[c] * zca_by_cat[c] + edit_alpha_main * mean_prox[c] * real_edot[c]),
            "INVERT_1m_pi": run_eval(lambda c: c_by_cat[c] + g_by_cat[c] * zca_by_cat[c] + edit_alpha_main * (1.0 - prox_by_cat[c]) * real_edot[c]),
            "DINO_SHUF": run_eval(lambda c: c_by_cat[c] + g_by_cat[c] * zca_shuf_by_cat[c] + edit_alpha_main * prox_by_cat[c] * real_edot[c]),
            "DINO_CONST1": run_eval(lambda c: c_by_cat[c] + g_by_cat[c] * zca_c1_by_cat[c] + edit_alpha_main * prox_by_cat[c] * real_edot[c]),
        }

        # 3) alpha_E Sensitivity Curve
        sweep = {}
        for a_val in alphas:
            sweep[f"{a_val:.2f}"] = run_eval(
                lambda c, a=a_val: c_by_cat[c] + g_by_cat[c] * zca_by_cat[c] + a * prox_by_cat[c] * real_edot[c]
            )

        all_results[pname] = {
            "decomp": decomp,
            "controls": controls,
            "alpha_sweep": sweep,
        }
        prox_telemetry[pname] = {
            "pos_targets": hist_20(pos_pi),
            "hard_fp_top10": hist_20(hardfp_pi),
            "subset_neg": hist_20(subneg_pi),
            "rand_neg": hist_20(randneg_pi),
        }

    elapsed = round(time.perf_counter() - t0, 1)
    payload = {
        "dataset": args.dataset,
        "run": args.run,
        "checkpoint": str(ckpt),
        "epoch": meta.get("epoch"),
        "use_dict": use_dict,
        "ssl_field": ssl_field,
        "zca_eps": zca_eps,
        "twin_anneal_k": anneal_k,
        "edit_alpha_main": edit_alpha_main,
        "edit_rank": max_rank,
        "qb_beta": args.qb_beta,
        "gamma_stats": gamma_stats,
        "elapsed_sec": elapsed,
        "results": all_results,
        "proximity_telemetry": prox_telemetry,
    }
    write_json(out_dir / "audit.json", payload)

    print(f"\n=== V4.0 FORMAL AUDIT | {args.dataset}/{args.run} (dict={int(use_dict)}, gamma={gamma_stats['mean']:.4f}, {elapsed}s) ===")
    for pname, res in all_results.items():
        print(f"\n--- Protocol: {pname} ---")
        print("  [Controls @ alpha=0.35]")
        for k, v in res["controls"].items():
            print(f"    {k:15s}: {json.dumps(v)}")
        print("  [Alpha Sweep]")
        for a_str, v in res["alpha_sweep"].items():
            key_main = "mean(R@5,Rs@1)" if "mean(R@5,Rs@1)" in v else ("mean(R@10,R@50)" if "mean(R@10,R@50)" in v else "mean(R@1,R@10,R@50)")
            print(f"    alpha={a_str} -> {key_main}={v[key_main]:.2f} | {json.dumps(v)}")
    print(f"\nSaved -> {out_dir / 'audit.json'}", flush=True)


if __name__ == "__main__":
    main()
