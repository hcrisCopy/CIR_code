"""Zero-Training Rs@1 & Fine-Grained Discrimination Probe on V3.1 (CIRR + FashionIQ).

Tests three 100% dataset-agnostic, strictly single-query independent mechanisms on the
newly trained V3.1 checkpoints (`cirr-v31-final` & `fiq-v31-final`, where 12-slot
effective rank jumped 2.7x from 1.70 -> 4.57):

  H-A. Decorrelated 12-Slot ColBERT MaxSim (Top-100):
       Uses the unlocked 12-slot `fused_proto` and `tgt_proto` directly before mean pooling.
  H-B. Symmetric Non-Monotonic Near-Clone Suppression in CLIP Space:
       s_new = s_v31 - eta * clamp(v_ref^T v_j, 0, 1)^p  (suppresses unedited near-duplicates
       that CLIP itself ranks above the edited target inside 5-twin subsets!).
  H-C. Directional Edit Consistency (Chord):
       + lam * cos(q_c - v_ref, v_j - v_ref) on V3.1's decorrelated edit space.
  H-D. QB-Norm beta sensitivity (0.35 vs 0.45 vs 0.50) + synergy with H-A/B/C.

Outputs strictly to `../CIR_data/analysis/probe_v31_rs1_boost/<dataset>/<run>/`.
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
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import assets
from data import load_split
from data_v2 import OnlineImageRowDataset, V2SplitStore
from eval_v2 import active_protocols, compute_train_qb_biases, load_v2_checkpoint
from metrics import rank_query, summarize
from model_v2 import orthogonal_complement_cosine
from runtime import write_json


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=["cirr", "fashioniq"])
    p.add_argument("--run", required=True)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    p.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    p.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis/probe_v31_rs1_boost"))
    p.add_argument("--clip-path", type=Path, default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    p.add_argument("--clean", action="store_true")
    return p.parse_args()


@torch.inference_mode()
def encode_queries_protos(model, store, queries, device, batch_size, num_workers, image_paths):
    ref_rows = [store.row_of[q.reference] for q in queries]
    ds = OnlineImageRowDataset(store, image_paths, ref_rows)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    q_list, vr_list, pr_list, gm_list = [], [], [], []
    offset = 0
    for batch in tqdm(loader, desc="Encoding queries+protos", leave=False):
        px = batch["pixel"].to(device, dtype=torch.bfloat16, non_blocking=True)
        bs = px.shape[0]
        caps = [queries[offset + i].caption for i in range(bs)]
        offset += bs
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rg, rp, rv = model.clip.encode_images_online(px)
            tw, tm, teos = model.clip.encode_text(caps, device)
            f_ref, g, sp256, pmask = model.visual(rg, rp, rv, return_spatial=True)
            v_ref, _ = model.composer.encode_gallery(f_ref, g)
            f_mod = model.text_enc(teos, tw, tm)
            q_c, fused_proto, _ = model.composer.compose_query(f_ref, g, sp256, pmask, f_mod, tw, tm, teos)
            gam = model.hub_scorer.gamma(teos)
        q_list.append(F.normalize(q_c.float(), dim=-1).cpu())
        vr_list.append(F.normalize(v_ref.float(), dim=-1).cpu())
        pr_list.append(F.normalize(fused_proto.float(), dim=-1).half().cpu())
        gm_list.append(gam.float().cpu())
    return {
        "q_c": torch.cat(q_list, dim=0),
        "v_ref": torch.cat(vr_list, dim=0),
        "proto": torch.cat(pr_list, dim=0),
        "gamma": torch.cat(gm_list, dim=0),
        "ref_rows": ref_rows,
    }


@torch.inference_mode()
def encode_gallery_protos(model, store, gallery_dict, device, batch_size, num_workers, image_paths):
    unique_rows = sorted({store.row_of[n] for names in gallery_dict.values() for n in names})
    row_to_pos = {r: i for i, r in enumerate(unique_rows)}
    ds = OnlineImageRowDataset(store, image_paths, unique_rows)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    vecs, protos = [], []
    for batch in tqdm(loader, desc="Encoding gallery+protos", leave=False):
        px = batch["pixel"].to(device, dtype=torch.bfloat16, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb, slot = model.encode_gallery_batch(pixel_values=px)
        vecs.append(F.normalize(emb.float(), dim=-1).cpu())
        protos.append(F.normalize(slot.float(), dim=-1).half().cpu())
    all_v = torch.cat(vecs, dim=0)
    all_p = torch.cat(protos, dim=0)
    cache = {}
    for cat, names in gallery_dict.items():
        cat_rows = [store.row_of[n] for n in names]
        take = torch.tensor([row_to_pos[r] for r in cat_rows], dtype=torch.long)
        cache[cat] = {
            "names": names,
            "pos": {n: i for i, n in enumerate(names)},
            "rows": cat_rows,
            "vec": all_v[take].to(device),
            "proto": all_p[take],
            "hub": store.hub_slice(cat_rows, device),
        }
    return cache


@torch.inference_mode()
def compute_maxsim_topm(q_proto_cpu, g_proto_cpu, s_base, self_mask, mask_ref, device, topm=100):
    s_m = s_base.masked_fill(self_mask, float("-inf")) if mask_ref else s_base
    m_eff = min(topm, s_m.shape[1])
    topi = torch.topk(s_m, m_eff, dim=-1).indices.cpu()
    bq = q_proto_cpu.shape[0]
    delta = torch.zeros_like(s_base)
    for s in range(0, bq, 64):
        e = min(s + 64, bq)
        qp = q_proto_cpu[s:e].to(device=device, dtype=torch.float16)
        ci = topi[s:e]
        gp = g_proto_cpu[ci].to(device=device, dtype=torch.float16)
        sim_u = torch.einsum("cqd,cmgd->cmqg", qp, gp)
        maxsim = sim_u.max(dim=-1).values.mean(dim=-1).float()
        centered = maxsim - maxsim.mean(dim=-1, keepdim=True)
        row_ids = torch.arange(s, e, device=device).unsqueeze(1).expand(-1, m_eff)
        delta[row_ids, ci.to(device)] = centered
    return delta.masked_fill(self_mask, 0.0)


@torch.inference_mode()
def compute_chord_matrix(q_vec, v_ref, g_vec):
    """Exact cos(q_c - v_ref, v_j - v_ref) computed memory-efficiently via dot products."""
    # ||q - r||^2 = 2 - 2 q^T r; ||g - r||^2 = 2 - 2 g^T r
    # (q - r)^T (g - r) = q^T g - q^T r - r^T g + 1
    qg = q_vec @ g_vec.t()
    rg = v_ref @ g_vec.t()
    qr = (q_vec * v_ref).sum(dim=-1, keepdim=True)
    num = qg - qr - rg + 1.0
    den_q = (2.0 - 2.0 * qr).clamp_min(1e-6).sqrt()
    den_g = (2.0 - 2.0 * rg).clamp_min(1e-6).sqrt()
    return (num / (den_q * den_g)).clamp(-1.0, 1.0)


def eval_fn(bench, cat_data, fn, mask_ref):
    recs = []
    for cat, d in cat_data.items():
        sc = fn(d).cpu()
        for li, qi in enumerate(d["q_idx"]):
            recs.append(rank_query(bench.queries[qi], d["names"], sc[li], d["g_pos"], mask_reference=mask_ref))
    return {k: round(float(v), 2) for k, v in summarize(bench.dataset, recs)["metrics"].items()}


def main():
    t0 = time.perf_counter()
    args = parse_args()
    device = torch.device("cuda")
    out_dir = args.output_root / args.dataset / args.run
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bench = load_split(args.data_root, args.dataset, "val", 0, show_progress=False, combiner_training=True)
    ckpt = args.runs_root / args.dataset / args.run / "train" / "best.pt"
    model, _ = load_v2_checkpoint(ckpt, args.clip_path, device)
    store = V2SplitStore(args.assets_root, args.dataset, "val", need_clip_cache=False, need_dino_cls=True, need_hub=True, basis="static")

    q_pack = encode_queries_protos(model, store, bench.queries, device, args.batch_size, args.num_workers, bench.image_paths)
    union_gal = bench.index_galleries if (bench.dataset == "fashioniq" and bench.index_galleries) else bench.galleries
    gal_u = encode_gallery_protos(model, store, union_gal, device, args.batch_size, args.num_workers, bench.image_paths)
    compute_train_qb_biases(model, args.data_root, args.assets_root, args.dataset, gal_u, device,
                            args.batch_size, args.num_workers, 4096, 14.0, "lse", "static", False)

    out = {"dataset": args.dataset, "run": args.run, "protocols": {}}
    for pname, mask_ref in active_protocols(bench.dataset, "both"):
        g_dict = bench.index_galleries if (bench.dataset == "fashioniq" and pname == "standard") else bench.galleries
        cat_data = {}
        for cat, names in g_dict.items():
            q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
            u_pos = gal_u[cat]["pos"]
            take = torch.tensor([u_pos[n] for n in names], dtype=torch.long)
            g_rows = [store.row_of[n] for n in names]
            r_rows = [q_pack["ref_rows"][i] for i in q_idx]

            qv = q_pack["q_c"][q_idx].to(device)
            vr = q_pack["v_ref"][q_idx].to(device)
            gv = gal_u[cat]["vec"][take.to(device)]
            gp = gal_u[cat]["proto"][take]
            gam = q_pack["gamma"][q_idx].to(device)
            qb = gal_u[cat]["qb_bias"][take.to(device)].unsqueeze(0)

            s_clip = qv @ gv.t()
            prox = (vr @ gv.t()).clamp(0.0, 1.0)
            self_m = torch.as_tensor(r_rows, device=device).unsqueeze(1) == torch.as_tensor(g_rows, device=device).unsqueeze(0)
            p_raw = orthogonal_complement_cosine(store.hub_slice(r_rows, device), store.hub_slice(g_rows, device)).masked_fill(self_m, 0.0)
            s_v31_noqb = s_clip + gam * (1.0 - prox.pow(4)) * p_raw
            s_v31_qb50 = s_v31_noqb - 0.50 * qb
            maxsim = compute_maxsim_topm(q_pack["proto"][q_idx], gp, s_v31_qb50, self_m, mask_ref, device, topm=100)
            chord = compute_chord_matrix(qv, vr, gv).masked_fill(self_m, 0.0)

            cat_data[cat] = {
                "q_idx": q_idx, "names": names, "g_pos": {n: i for i, n in enumerate(names)},
                "s_noqb": s_v31_noqb, "s_qb50": s_v31_qb50, "qb": qb,
                "prox": prox, "maxsim": maxsim, "chord": chord,
            }

        res = {}
        res["00_v31_no_qb"] = eval_fn(bench, cat_data, lambda d: d["s_noqb"], mask_ref)
        res["01_v31_qb0.35"] = eval_fn(bench, cat_data, lambda d: d["s_noqb"] - 0.35 * d["qb"], mask_ref)
        res["02_v31_qb0.50"] = eval_fn(bench, cat_data, lambda d: d["s_qb50"], mask_ref)

        # H-A: Decorrelated 12-Slot ColBERT MaxSim on Top-100
        for lam in (0.05, 0.10, 0.20, 0.35):
            res[f"HA_maxsim_l{lam:.2f}"] = eval_fn(bench, cat_data, lambda d, lv=lam: d["s_qb50"] + lv * d["maxsim"], mask_ref)

        # H-B: Symmetric Near-Clone Repulsion in CLIP space: - eta * prox^p
        for p_pow in (4, 6, 8, 12):
            for eta in (0.04, 0.08, 0.12, 0.18):
                res[f"HB_clone_p{p_pow}_e{eta:.2f}"] = eval_fn(
                    bench, cat_data, lambda d, pp=p_pow, ev=eta: d["s_qb50"] - ev * d["prox"].pow(pp), mask_ref
                )

        # H-C: Directional Edit Consistency (Chord)
        for lam in (0.05, 0.10, 0.15, 0.25):
            res[f"HC_chord_l{lam:.2f}"] = eval_fn(bench, cat_data, lambda d, lv=lam: d["s_qb50"] + lv * d["chord"], mask_ref)

        # H-BC: Chord + Near-Clone Repulsion synergy
        for lam, eta in [(0.10, 0.08), (0.15, 0.08), (0.10, 0.12)]:
            res[f"HBC_chord{lam:.2f}_clone8_{eta:.2f}"] = eval_fn(
                bench, cat_data, lambda d, lv=lam, ev=eta: d["s_qb50"] + lv * d["chord"] - ev * d["prox"].pow(8), mask_ref
            )

        out["protocols"][pname] = res
        print(f"\n=== V3.1 Rs@1 Boost Probe [{args.dataset} / {pname}] ===", flush=True)
        for k, v in res.items():
            print(f"  {k:32s} | {json.dumps(v)}", flush=True)

    out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    write_json(out_dir / "summary.json", out)
    print(f"\nDone in {out['elapsed_sec']}s -> {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
