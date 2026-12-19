"""Fast GPU-vectorized verification of Complementary Proximity-Partition Envelopes f_P(pi) vs f_E(pi).

Tests whether replacing the asymmetric `1 - pi^4` envelope (which still leaves 94% ZCA at pi=0.50
on CIRR 6-image subset twins!) with true complementary far/near envelopes:
  - `pow4`:   f_P(pi) = 1 - pi^4,       f_E(pi) = pi
  - `lin1`:   f_P(pi) = 1 - pi,         f_E(pi) = pi      (exact partition of unity: f_P + f_E == 1)
  - `sq2`:    f_P(pi) = (1 - pi)^2,     f_E(pi) = pi
  - `cub3`:   f_P(pi) = (1 - pi)^3,     f_E(pi) = pi
  - `sq2_p2`: f_P(pi) = (1 - pi)^2,     f_E(pi) = pi^2
enables ONE SINGLE dataset-agnostic, ZERO-LEARNABLE-GATE formula on pure CLIP `v4_base` to beat
`v4_base` simultaneously across CIRR, FashionIQ (15.4k & 8.6k, --no-dict), and Shoes!
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import assets
from data import load_split
from data_v2 import V2SplitStore
from eval_v2 import active_protocols, compute_train_qb_biases, encode_unique_gallery, load_v2_checkpoint
from metrics import rank_query, summarize
from probe_dual_regime_unified import eval_score_dict
from probe_pi1_causal_audit import compute_decomposed_subspace_terms
from probe_v4_gate_calib import encode_queries_v4base
from runtime import write_json


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=["cirr", "shoes", "fashioniq"])
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    p.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    p.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis/probe_v4_partition_law"))
    p.add_argument("--clip-path", type=Path,
                   default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    return p.parse_args()


def eval_official_fast(bench, cat_packs, score_fn, mask_ref):
    recs = []
    for cat, pack in cat_packs.items():
        sc = score_fn(pack).detach().float().cpu()
        for loc_i, qi in enumerate(pack["q_idx"]):
            recs.append(rank_query(bench.queries[qi], pack["names"], sc[loc_i], pack["pos"], mask_reference=mask_ref))
    m = summarize(bench.dataset, recs)["metrics"]
    if bench.dataset == "cirr":
        return {"R@1": round(m["R@1"], 2), "R@5": round(m["R@5"], 2), "Rs@1": round(m["Rs@1"], 2), "Avg": round(m["mean(R@5,Rs@1)"], 2)}
    if bench.dataset == "shoes":
        return {"R@1": round(m["R@1"], 2), "R@10": round(m["R@10"], 2), "R@50": round(m["R@50"], 2), "Avg": round(m["mean(R@1,R@10,R@50)"], 2)}
    return {"R@10": round(m["R@10"], 2), "R@50": round(m["R@50"], 2), "Avg": round(m["mean(R@10,R@50)"], 2)}


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_root.mkdir(parents=True, exist_ok=True)
    run_map = {"cirr": "cirr-v4-base", "fashioniq": "fiq-v4-base-nodict", "shoes": "shoes-v4-base"}

    envelopes = {
        "pow4":   (lambda pi: 1.0 - pi.pow(4.0), lambda pi: pi),
        "lin1":   (lambda pi: 1.0 - pi,          lambda pi: pi),
        "sq2":    (lambda pi: (1.0 - pi).pow(2), lambda pi: pi),
        "cub3":   (lambda pi: (1.0 - pi).pow(3), lambda pi: pi),
        "sq2_p2": (lambda pi: (1.0 - pi).pow(2), lambda pi: pi.pow(2)),
    }
    grid = [
        (0.00, 0.00),
        (0.00, 0.25),
        (0.00, 0.35),
        (0.06, 0.25),
        (0.08, 0.25),
        (0.10, 0.25),
        (0.12, 0.25),
        (0.15, 0.25),
        (0.10, 0.35),
        (0.15, 0.35),
        (0.20, 0.35),
    ]

    all_out = {}
    for ds_name in args.datasets:
        t0 = time.perf_counter()
        run_name = run_map[ds_name]
        ckpt = args.runs_root / ds_name / run_name / "train" / "best.pt"
        model, meta = load_v2_checkpoint(ckpt, args.clip_path, device)
        use_dict = bool(meta.get("use_dict", True))
        bench = load_split(args.data_root, ds_name, "val", 0, show_progress=False, combiner_text=use_dict)
        store = V2SplitStore(
            args.assets_root, ds_name, "val",
            need_clip_cache=False, need_dino_cls=True, need_zca=True, zca_dataset=ds_name,
        )
        union_gal = bench.index_galleries if (ds_name == "fashioniq" and bench.index_galleries) else bench.galleries
        gal = encode_unique_gallery(
            model, store, union_gal, device, args.batch_size, args.num_workers,
            show_progress=False, image_paths=bench.image_paths,
        )
        compute_train_qb_biases(
            model, args.data_root, args.assets_root, ds_name, gal, device,
            batch_size=args.batch_size, num_workers=args.num_workers,
            qb_size=4096, qb_tau=14.0, qb_mode="lse",
            show_progress=False, use_dict=use_dict,
        )
        q_val = encode_queries_v4base(
            model, store, bench.queries, bench.image_paths, device, args.batch_size, args.num_workers,
        )

        ds_out = {}
        for pname, mask_ref in active_protocols(ds_name, "both"):
            g_dict = bench.index_galleries if (ds_name == "fashioniq" and pname == "standard") else bench.galleries
            cat_packs = {}
            for cat in dict.fromkeys(q.category for q in bench.queries):
                q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
                names = g_dict[cat]
                u_pos = gal[cat]["pos"]
                take = torch.tensor([u_pos[n] for n in names], dtype=torch.long, device=device)
                g_rows = [store.row_of[n] for n in names]
                g_pos = {n: i for i, n in enumerate(names)}
                gv = gal[cat]["vec"][take].float()
                qb = gal[cat]["qb_bias"][take].float()
                gz = store.zca_slice(g_rows, device).float()
                qv = q_val["q_c"][q_idx].to(device).float()
                vr = q_val["v_ref"][q_idx].to(device).float()
                r_rows = [q_val["ref_rows"][i] for i in q_idx]
                rz = store.zca_slice(r_rows, device).float()
                self_m = torch.as_tensor(r_rows, device=device).unsqueeze(1) == torch.as_tensor(g_rows, device=device).unsqueeze(0)
                c_mat = qv @ gv.t() - 0.50 * qb.unsqueeze(0)
                prox = (vr @ gv.t()).clamp(0.0, 1.0)
                raw_zca = (rz @ gz.t()).masked_fill(self_m, 0.0)
                edot = compute_decomposed_subspace_terms(qv, vr, gv, q_val["b_ft"][q_idx], self_m)["exec_dot"]
                grp_pos = None
                if ds_name == "cirr":
                    grp_pos = torch.tensor([[g_pos[m] for m in bench.queries[i].group] for i in q_idx], dtype=torch.long, device=device)
                cat_packs[cat] = {
                    "names": names, "pos": g_pos, "q_idx": q_idx,
                    "row_ar": torch.arange(len(q_idx), device=device),
                    "col_ar": torch.arange(len(names), device=device).unsqueeze(0),
                    "src_pos": torch.tensor([g_pos[bench.queries[i].reference] for i in q_idx], dtype=torch.long, device=device),
                    "tgt_pos": torch.tensor([g_pos[bench.queries[i].target] for i in q_idx], dtype=torch.long, device=device),
                    "grp_pos": grp_pos,
                    "C": c_mat, "prox": prox, "raw_zca": raw_zca, "edot": edot,
                }

            p_out = {}
            base_m, _ = eval_score_dict(bench, cat_packs, lambda p: p["C"], mask_ref)
            base_off = eval_official_fast(bench, cat_packs, lambda p: p["C"], mask_ref)
            p_out["base_gpu"] = base_m
            p_out["base_official"] = base_off
            print(f"\n=== {ds_name}/{pname} ({time.perf_counter()-t0:.1f}s) | base_off={base_off} ===", flush=True)

            for env_name, (fp_fn, fe_fn) in envelopes.items():
                env_res = {}
                line_parts = []
                for g_val, a_val in grid:
                    m_gpu, _ = eval_score_dict(
                        bench, cat_packs,
                        lambda p, g=g_val, a=a_val, fp=fp_fn, fe=fe_fn: p["C"] + g * fp(p["prox"]) * p["raw_zca"] + a * fe(p["prox"]) * p["edot"],
                        mask_ref,
                    )
                    key = f"g{int(g_val*100):02d}_a{int(a_val*100):02d}"
                    env_res[key] = m_gpu
                    line_parts.append(f"{key}:{m_gpu['Avg']:.2f}")
                p_out[env_name] = env_res
                print(f"  {env_name:7s} | " + " ".join(line_parts), flush=True)
            ds_out[pname] = p_out
        all_out[ds_name] = ds_out

    write_json(args.output_root / "summary.json", all_out)
    print(f"\nSaved -> {args.output_root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
