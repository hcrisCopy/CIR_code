"""40-second forensic autopsy of any trained CIR V2.1 checkpoint (offline or online).

Decomposes retrieval performance on the full validation set into:
  1. clip_only          Space 1 (q_c @ v_c) alone
  2. clip+dino          Space 1 + learned beta(q) * (q_d @ v_d)
  3. clip+pperp         Space 1 + learned gamma(q) * P_perp(r, j)
  4. full               Space 1 + beta(q) * Space 2 + gamma(q) * P_perp
  5. Per-category breakdown (dress / shirt / toptee on FashionIQ)

Instantly reveals which space improved vs overfit between best.pt and last.pt.

Example (run from CIR_code/):
  python probes/probe_autopsy_v21.py --dataset fashioniq --run fiq-v21-top8-ours --ckpt best.pt
"""

import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import assets
from data import load_split
from data_v2 import V2SplitStore
from eval_v2 import (
    active_protocols,
    encode_all_queries,
    encode_unique_gallery,
    load_v2_checkpoint,
)
from metrics import rank_query, summarize
from model_v2 import orthogonal_complement_cosine
from runtime import write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--ckpt", default="best.pt", help="Checkpoint filename under train/ (e.g. best.pt, last.pt).")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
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
    ckpt_path = args.runs_root / args.dataset / args.run / "train" / args.ckpt

    bench = load_split(args.data_root, args.dataset, "val", 0, show_progress=False, combiner_training=True)
    model, meta = load_v2_checkpoint(ckpt_path, args.clip_path, device)
    flags = model.flags
    online = bool(getattr(model, "online_vision", False))

    store = V2SplitStore(
        args.assets_root, args.dataset, "val",
        need_clip_cache=not online,
        need_dino_cls=(flags["dual_kl"] or flags["dino_proto"] or flags["hub_phi"]),
        need_dino_modes=flags["dino_proto"],
        need_clip_modes=flags.get("dino_comp", False),
        need_hub=flags["hub_phi"],
        basis=meta.get("basis", "static"),
    )

    q_all, aux_all, ref_rows = encode_all_queries(
        model, store, bench.queries, device, args.batch_size, args.num_workers,
        show_progress=False, image_paths=bench.image_paths,
    )
    union_gal = bench.index_galleries if (bench.dataset == "fashioniq" and bench.index_galleries) else bench.galleries
    gal_union = encode_unique_gallery(
        model, store, union_gal, device, args.batch_size, args.num_workers,
        show_progress=False, image_paths=bench.image_paths,
    )

    has_dino = isinstance(aux_all, dict) and ("q_d" in aux_all)
    has_pperp = isinstance(aux_all, dict) and ("gamma" in aux_all)
    if has_dino:
        print(f"Learned beta(q):  mean={aux_all['beta'].mean():.4f} std={aux_all['beta'].std():.4f} "
              f"min={aux_all['beta'].min():.4f} max={aux_all['beta'].max():.4f}", flush=True)
    if has_pperp:
        print(f"Learned gamma(q): mean={aux_all['gamma'].mean():.4f} std={aux_all['gamma'].std():.4f} "
              f"min={aux_all['gamma'].min():.4f} max={aux_all['gamma'].max():.4f}", flush=True)

    modes = ["clip_only"]
    if has_dino:
        modes.append("clip+dino")
    if has_pperp:
        modes.append("clip+pperp")
    if has_dino and has_pperp:
        modes.append("full")

    results = {}
    for pname, mask_ref in active_protocols(bench.dataset, "both"):
        g_dict = bench.index_galleries if (bench.dataset == "fashioniq" and pname == "standard") else bench.galleries
        results[pname] = {}
        for mode in modes:
            recs = []
            for cat, names in g_dict.items():
                q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
                u_pos = gal_union[cat]["pos"]
                take = torch.tensor([u_pos[n] for n in names], dtype=torch.long)
                g_rows = [store.row_of[n] for n in names]
                r_rows = [ref_rows[i] for i in q_idx]
                g_pos = {n: i for i, n in enumerate(names)}

                s = q_all[q_idx].to(device) @ gal_union[cat]["vec"][take.to(device)].t()
                r_t = torch.as_tensor(r_rows, device=device).unsqueeze(1)
                g_t = torch.as_tensor(g_rows, device=device).unsqueeze(0)
                self_mask = (r_t == g_t)

                if mode in ("clip+dino", "full"):
                    qd = aux_all["q_d"][q_idx].to(device)
                    beta = aux_all["beta"][q_idx].to(device)
                    vd = gal_union[cat]["dino"][take.to(device)]
                    sd = (qd @ vd.t()).masked_fill(self_mask, 0.0)
                    s = s + beta * sd

                if mode in ("clip+pperp", "full"):
                    gam = aux_all["gamma"][q_idx].to(device)
                    pp = orthogonal_complement_cosine(
                        store.hub_slice(r_rows, device), store.hub_slice(g_rows, device)
                    ).masked_fill(self_mask, 0.0)
                    s = s + gam * pp

                s_cpu = s.cpu()
                for li, qi in enumerate(q_idx):
                    recs.append(rank_query(bench.queries[qi], names, s_cpu[li], g_pos, mask_reference=mask_ref))

            rep = summarize(bench.dataset, recs)
            results[pname][mode] = {
                "metrics": {k: round(v, 2) for k, v in rep["metrics"].items()},
                "categories": {
                    c: {k: round(v, 2) for k, v in m.items() if k != "queries"}
                    for c, m in rep.get("categories", {}).items()
                },
            }

    out_dir = args.output_root / "probe_autopsy_v21" / args.dataset / f"{args.run}_{args.ckpt.replace('.pt', '')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "summary.json", {
        "epoch": meta.get("epoch"),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "results": results,
    })

    print(f"\n=== Autopsy | {args.dataset}/{args.run}/{args.ckpt} (ep={meta.get('epoch')}, {time.perf_counter()-t0:.1f}s) ===")
    for pname, mdict in results.items():
        print(f"\nProtocol: {pname}")
        for mode, rep in mdict.items():
            print(f"  {mode:12s} | {json.dumps(rep['metrics'])}")
            if mode in ("clip_only", "full") and rep["categories"]:
                print(f"               | cats={json.dumps(rep['categories'])}")


if __name__ == "__main__":
    main()
