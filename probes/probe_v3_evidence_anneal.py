"""Evidence Pack 1: Robustness plateau, threshold-free power annealing, and case-level autopsy.

Collects rigorous, zero-training evidence on `cirr-v22-final` and `fiq-v22-final` to verify
whether Twin-Aware Annealing on the DINOv3 preservation axis is a broad, dataset-agnostic
geometric law (safe against overfitting) rather than a fragile single-point threshold.

Tests two annealing families with IDENTICAL hyperparameters across both datasets:
  1. Threshold-free power annealing:  (1 - clamp(v_r^T v_j, 0, 1)^k) * s_perp^soft
     (strictly 0 at v_r^T v_j = 1, ~1 for distant diverse candidates; ZERO threshold hyperparam!)
  2. Smooth sigmoid annealing:        (1 - sigmoid(10 * (v_r^T v_j - mu))) * s_perp^soft
     swept across mu in [0.45, 0.50, ..., 0.85] to inspect plateau width.
  3. Micro-level net-win audit (helped vs hurt counts) + real rescued twin failure cases.

Outputs strictly to `../CIR_data/analysis/probe_v3_evidence_anneal/<dataset>/<run>_<ckpt>/`.

Examples (run from CIR_code/):
  python probes/probe_v3_evidence_anneal.py --dataset cirr --run cirr-v22-final --clean
  python probes/probe_v3_evidence_anneal.py --dataset fashioniq --run fiq-v22-final --clean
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
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import assets
from data import load_split
from data_v2 import ImageRowDataset, OnlineImageRowDataset, V2SplitStore
from eval_v2 import active_protocols, encode_unique_gallery, load_v2_checkpoint
from metrics import rank_query, summarize
from model_v2 import orthogonal_complement_cosine
from runtime import write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--ckpt", default="best.pt")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis/probe_v3_evidence_anneal"))
    parser.add_argument("--clip-path", type=Path, default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


@torch.inference_mode()
def extract_queries_fast(model, store, queries, device, batch_size=256, num_workers=4, image_paths=None):
    ref_rows = [store.row_of[q.reference] for q in queries]
    online = bool(getattr(model, "online_vision", False))
    ds = OnlineImageRowDataset(store, image_paths, ref_rows) if online else ImageRowDataset(store, ref_rows)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    q_list, vr_list, gam_list = [], [], []
    offset = 0
    for batch in tqdm(loader, desc="Encoding queries", leave=False):
        bs = batch["pixel"].shape[0] if online else batch["global"].shape[0]
        caps = [queries[offset + i].caption for i in range(bs)]
        offset += bs
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if online:
                px = batch["pixel"].to(device, dtype=torch.bfloat16, non_blocking=True)
                rg, rp, rv = model.clip.encode_images_online(px)
            else:
                rg = batch["global"].to(device, dtype=torch.bfloat16, non_blocking=True)
                rp = batch["patch"].to(device, dtype=torch.bfloat16, non_blocking=True)
                rv = batch["value"].to(device, dtype=torch.bfloat16, non_blocking=True)
            tw, tm, teos = model.clip.encode_text(caps, device)
            f_ref, g, sp256, pmask = model.visual(rg, rp, rv, return_spatial=True)
            v_ref, _ = model.composer.encode_gallery(f_ref, g)
            f_mod = model.text_enc(teos, tw, tm)
            q_c, _, _ = model.composer.compose_query(f_ref, g, sp256, pmask, f_mod, tw, tm, teos)
            gam = model.hub_scorer.gamma(teos) if model.hub_scorer is not None else torch.zeros((bs, 1), device=device)
        q_list.append(F.normalize(q_c.float(), dim=-1).cpu())
        vr_list.append(F.normalize(v_ref.float(), dim=-1).cpu())
        gam_list.append(gam.float().cpu())
    return {
        "q_c": torch.cat(q_list, dim=0),
        "v_ref": torch.cat(vr_list, dim=0),
        "gamma": torch.cat(gam_list, dim=0),
        "ref_rows": ref_rows,
    }


def eval_with_records(bench, cat_data, score_fn, mask_ref):
    records = []
    for cat, d in cat_data.items():
        scores = score_fn(cat, d).cpu()
        for li, qi in enumerate(d["q_idx"]):
            records.append(rank_query(bench.queries[qi], d["names"], scores[li], d["g_pos"], mask_reference=mask_ref))
    rep = summarize(bench.dataset, records)
    return {k: round(float(v), 2) for k, v in rep["metrics"].items()}, records


def audit_net_wins(bench, cat_data, recs_base, recs_new, max_examples=6):
    """Count exact rescued vs broken queries and print concrete rescued examples."""
    helped, hurt = 0, 0
    examples = []
    flat_idx = 0
    for cat, d in cat_data.items():
        s_clip = d["s_clip"].cpu()
        s_pperp = d["s_pperp"].cpu()
        prox = d["clip_prox"].cpu()
        for li, qi in enumerate(d["q_idx"]):
            rb = recs_base[flat_idx]
            rn = recs_new[flat_idx]
            flat_idx += 1
            q = bench.queries[qi]
            if bench.dataset == "cirr":
                ok_b = rb["subset_rank"] == 1
                ok_n = rn["subset_rank"] == 1
            else:
                ok_b = rb["global_rank"] <= 10
                ok_n = rn["global_rank"] <= 10
            if ok_n and not ok_b:
                helped += 1
                if len(examples) < max_examples and q.target in d["g_pos"]:
                    t_pos = d["g_pos"][q.target]
                    # On CIRR, find the distracting twin in group that beat target under base.
                    if bench.dataset == "cirr":
                        grp = [d["g_pos"][m] for m in q.group if m != q.reference and m != q.target and m in d["g_pos"]]
                        if grp:
                            base_s = s_clip[li] + d["gamma"][li].cpu() * s_pperp[li]
                            best_neg = max(grp, key=lambda p: float(base_s[p]))
                            examples.append({
                                "caption": q.caption,
                                "target_clip": round(float(s_clip[li, t_pos]), 4),
                                "target_prox": round(float(prox[li, t_pos]), 4),
                                "target_pperp": round(float(s_pperp[li, t_pos]), 4),
                                "twin_neg_clip": round(float(s_clip[li, best_neg]), 4),
                                "twin_neg_prox": round(float(prox[li, best_neg]), 4),
                                "twin_neg_pperp": round(float(s_pperp[li, best_neg]), 4),
                            })
                    else:
                        examples.append({
                            "category": q.category,
                            "caption": q.caption,
                            "base_rank": int(rb["global_rank"]),
                            "new_rank": int(rn["global_rank"]),
                            "target_prox": round(float(prox[li, t_pos]), 4),
                            "target_pperp": round(float(s_pperp[li, t_pos]), 4),
                        })
            elif ok_b and not ok_n:
                hurt += 1
    return {"helped": helped, "hurt": hurt, "net": helped - hurt, "examples": examples}


def main():
    t0 = time.perf_counter()
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = args.output_root / args.dataset / f"{args.run}_{args.ckpt.replace('.pt', '')}"
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = args.runs_root / args.dataset / args.run / "train" / args.ckpt
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"=== Evidence Pack 1 (Annealing Plateau & Cases) | {args.dataset} | {args.run} ===", flush=True)
    bench = load_split(args.data_root, args.dataset, "val", 0, show_progress=False, combiner_training=True)
    model, meta = load_v2_checkpoint(ckpt_path, args.clip_path, device)
    model.eval()
    online = bool(getattr(model, "online_vision", False))

    store = V2SplitStore(
        args.assets_root, args.dataset, "val",
        need_clip_cache=not online, need_dino_cls=True, need_hub=True, basis="static",
    )
    q_diag = extract_queries_fast(
        model, store, bench.queries, device, args.batch_size, args.num_workers, bench.image_paths,
    )
    union_gal = bench.index_galleries if (bench.dataset == "fashioniq" and bench.index_galleries) else bench.galleries
    gal_union = encode_unique_gallery(
        model, store, union_gal, device, args.batch_size, args.num_workers, show_progress=True, image_paths=bench.image_paths,
    )

    results = {"dataset": args.dataset, "run": args.run, "protocols": {}}
    for pname, mask_ref in active_protocols(bench.dataset, "both"):
        g_dict = bench.index_galleries if (bench.dataset == "fashioniq" and pname == "standard") else bench.galleries
        cat_data = {}
        for cat, names in g_dict.items():
            q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
            u_pos = gal_union[cat]["pos"]
            take = torch.tensor([u_pos[n] for n in names], dtype=torch.long)
            g_rows = [store.row_of[n] for n in names]
            r_rows = [q_diag["ref_rows"][i] for i in q_idx]
            q_vec = q_diag["q_c"][q_idx].to(device)
            v_ref = q_diag["v_ref"][q_idx].to(device)
            g_vec = gal_union[cat]["vec"][take.to(device)]
            gam = q_diag["gamma"][q_idx].to(device)
            s_clip = q_vec @ g_vec.t()
            clip_prox = (v_ref @ g_vec.t()).clamp(-1.0, 1.0)
            self_mask = torch.as_tensor(r_rows, device=device).unsqueeze(1) == torch.as_tensor(g_rows, device=device).unsqueeze(0)
            s_pperp = orthogonal_complement_cosine(
                store.hub_slice(r_rows, device), store.hub_slice(g_rows, device)
            ).masked_fill(self_mask, 0.0)
            cat_data[cat] = {
                "q_idx": q_idx, "names": names, "g_pos": {n: i for i, n in enumerate(names)},
                "gamma": gam, "s_clip": s_clip, "clip_prox": clip_prox, "s_pperp": s_pperp,
            }

        m_clip, _ = eval_with_records(bench, cat_data, lambda c, d: d["s_clip"], mask_ref)
        m_base, recs_base = eval_with_records(bench, cat_data, lambda c, d: d["s_clip"] + d["gamma"] * d["s_pperp"], mask_ref)
        proto = {"00_clip_only": m_clip, "01_v22_base": m_base, "power_sweep": {}, "sigmoid_sweep": {}, "audits": {}}

        # 1. Threshold-free power annealing: (1 - clamp(prox, 0, 1)^k) * s_pperp
        for k in (2, 3, 4, 6, 8, 12):
            m_k, recs_k = eval_with_records(
                bench, cat_data,
                lambda c, d, k=k: d["s_clip"] + d["gamma"] * (1.0 - d["clip_prox"].clamp_min(0.0).pow(k)) * d["s_pperp"],
                mask_ref,
            )
            proto["power_sweep"][f"pow_k{k}"] = m_k
            if k in (3, 4, 6):
                proto["audits"][f"pow_k{k}"] = audit_net_wins(bench, cat_data, recs_base, recs_k)

        # 2. Smooth sigmoid annealing plateau sweep: mu in 0.45..0.85
        for mu in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
            m_s, recs_s = eval_with_records(
                bench, cat_data,
                lambda c, d, mu=mu: d["s_clip"] + d["gamma"] * (1.0 - torch.sigmoid(10.0 * (d["clip_prox"] - mu))) * d["s_pperp"],
                mask_ref,
            )
            proto["sigmoid_sweep"][f"sig_mu{mu:.2f}"] = m_s
            if mu in (0.60, 0.65, 0.70):
                proto["audits"][f"sig_mu{mu:.2f}"] = audit_net_wins(bench, cat_data, recs_base, recs_s)

        results["protocols"][pname] = proto
        print(f"\n=== Plateau Report [{args.dataset} / {pname}] ===", flush=True)
        print(f"  00_clip_only | {json.dumps(m_clip)}", flush=True)
        print(f"  01_v22_base  | {json.dumps(m_base)}", flush=True)
        print("  -- Threshold-Free Power Annealing: 1 - max(0, v_r^T v_j)^k --", flush=True)
        for tag, val in proto["power_sweep"].items():
            aud = proto["audits"].get(tag)
            aud_s = f" | net={aud['net']:+d} (+{aud['helped']}/-{aud['hurt']})" if aud else ""
            print(f"    {tag:10s} | {json.dumps(val)}{aud_s}", flush=True)
        print("  -- Sigmoid Annealing Plateau: 1 - sigmoid(10*(v_r^T v_j - mu)) --", flush=True)
        for tag, val in proto["sigmoid_sweep"].items():
            aud = proto["audits"].get(tag)
            aud_s = f" | net={aud['net']:+d} (+{aud['helped']}/-{aud['hurt']})" if aud else ""
            print(f"    {tag:10s} | {json.dumps(val)}{aud_s}", flush=True)
        if "pow_k4" in proto["audits"] and proto["audits"]["pow_k4"]["examples"]:
            print("  -- Sample Rescued Cases (pow_k4) --", flush=True)
            for ex in proto["audits"]["pow_k4"]["examples"][:4]:
                print(f"    {json.dumps(ex, ensure_ascii=False)}", flush=True)

    results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    write_json(out_dir / "summary.json", results)
    print(f"\nDone in {results['elapsed_sec']}s. Saved: {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
