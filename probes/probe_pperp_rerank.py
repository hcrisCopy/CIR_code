"""Zero-training diagnostic: test bug-fixed Static Hub P_perp & raw DINOv3 rerank on a trained V2 ckpt.

Evaluates `S_main + gamma * s_perp(ref, cand)` (and raw DINO cosine control) across gamma values
on BOTH full gallery and Top-K semantic hard-negative candidates, WITHOUT applying P_perp to the
reference image itself (fixing the s_perp(r, r) = 1.0 suicide bug).

Example (run from CIR_code/):
  python probes/probe_pperp_rerank.py --dataset fashioniq --run fiq-v2-base-reg
"""

import argparse
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import assets
from data import load_split
from data_v2 import V2SplitStore
from eval_v2 import active_protocols, encode_all_queries, encode_unique_gallery, load_v2_checkpoint
from metrics import rank_query, summarize
from model_v2 import orthogonal_complement_cosine
from runtime import write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", type=Path, help="Defaults to ../CIR_data/runs_v2/<ds>/<run>/train/best.pt")
    parser.add_argument("--topk", type=int, default=50, help="Top-K rerank cutoff (0 = full gallery).")
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis"))
    parser.add_argument("--clip-path", type=Path,
                        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    return parser.parse_args()


@torch.inference_mode()
def main():
    t0 = time.perf_counter()
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = args.checkpoint or (args.runs_root / args.dataset / args.run / "train" / "best.pt")

    bench = load_split(args.data_root, args.dataset, "val", 0, show_progress=False, combiner_training=True)
    model, meta = load_v2_checkpoint(ckpt, args.clip_path, device)
    store = V2SplitStore(
        args.assets_root, args.dataset, "val",
        need_dino_cls=True,
        need_dino_modes=model.flags["dino_proto"],
        need_clip_modes=model.flags.get("dino_comp", False),
        need_hub=True,
        basis="static",
    )

    q_all, _, ref_rows = encode_all_queries(model, store, bench.queries, device, batch_size=256, num_workers=4)
    union_gal = bench.index_galleries if (bench.dataset == "fashioniq" and bench.index_galleries) else bench.galleries
    gal_union = encode_unique_gallery(model, store, union_gal, device, batch_size=256, num_workers=4)

    dino_all = store.dino_cls.to(device)
    protos = active_protocols(bench.dataset, "both")
    gammas = (0.0, 0.02, 0.05, 0.08, 0.12, 0.16)
    modes = ("p_perp_full", "p_perp_topk", "raw_dino_topk")

    results = {}
    for pname, mask_ref in protos:
        g_dict = bench.index_galleries if (bench.dataset == "fashioniq" and pname == "standard") else bench.galleries
        # Precompute base scores, p_perp, and raw_dino per category once on GPU.
        cat_mats = {}
        for cat, names in g_dict.items():
            q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
            u_pos = gal_union[cat]["pos"]
            take = torch.tensor([u_pos[n] for n in names], dtype=torch.long)
            g_rows = [store.row_of[n] for n in names]
            g_vec = gal_union[cat]["vec"][take.to(device)]
            q_vec = q_all[q_idx].to(device)
            base_s = q_vec @ g_vec.t()  # [Qc, Mg]

            r_rows = [ref_rows[i] for i in q_idx]
            p_perp = orthogonal_complement_cosine(store.hub_slice(r_rows, device), store.hub_slice(g_rows, device))
            raw_d = dino_all[r_rows] @ dino_all[g_rows].t()

            # Zero out self-reference bonus on p_perp / raw_d so reference never gets boosted.
            g_pos = {n: i for i, n in enumerate(names)}
            for li, qi in enumerate(q_idx):
                r_pos = g_pos.get(bench.queries[qi].reference)
                if r_pos is not None:
                    p_perp[li, r_pos] = 0.0
                    raw_d[li, r_pos] = 0.0
            cat_mats[cat] = (q_idx, names, g_pos, base_s, p_perp, raw_d)

        results[pname] = {}
        for mode in modes:
            results[pname][mode] = {}
            for gamma in gammas:
                if gamma == 0.0 and mode != "p_perp_full":
                    continue
                records = []
                for cat, (q_idx, names, g_pos, base_s, p_perp, raw_d) in cat_mats.items():
                    if gamma == 0.0:
                        final_s = base_s
                    else:
                        bonus = p_perp if "p_perp" in mode else raw_d
                        if "topk" in mode and args.topk > 0:
                            k = min(args.topk, base_s.shape[1])
                            top_idx = torch.topk(base_s, k, dim=-1).indices
                            mask = torch.zeros_like(base_s, dtype=torch.bool)
                            mask.scatter_(1, top_idx, True)
                            final_s = base_s + gamma * bonus * mask.float()
                        else:
                            final_s = base_s + gamma * bonus
                    final_cpu = final_s.cpu()
                    for li, qi in enumerate(q_idx):
                        records.append(rank_query(bench.queries[qi], names, final_cpu[li],
                                                  g_pos, mask_reference=mask_ref))
                m = summarize(bench.dataset, records)["metrics"]
                results[pname][mode][f"{gamma:.2f}"] = {k: round(v, 2) for k, v in m.items()}

    out_dir = args.output_root / "probe_pperp_rerank" / args.dataset / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "summary.json", {"elapsed_sec": round(time.perf_counter() - t0, 1), "results": results})

    print(f"\n=== P_perp Rerank Probe | {args.dataset}/{args.run} ({time.perf_counter()-t0:.1f}s) ===")
    for pname, mdict in results.items():
        print(f"\nProtocol: {pname}")
        for mode, gdict in mdict.items():
            for gam, met in gdict.items():
                print(f"  {mode:15s} gamma={gam} | {json.dumps(met)}")


if __name__ == "__main__":
    main()
