"""Fast (< 90s total) dataset-agnostic probe for V3 Dual-Geometry Calibration.

Uses IDENTICAL formulas and hyperparameters on both CIRR and FashionIQ (zero dataset-specific
branches or tricks, zero dpatch_last loading, 100% static single-vector gallery):

  S(q, j) = q_c^T v_j
          + gamma_eff(q, r, j) * s_perp^soft(r, j)          [Preservation Axis]
          + lambda_eff(q, r, j) * s_delta^mag(q, r, j)      [Tangent-Edit Axis]
          + mu_dir * s_dino_dir(q, r, j)                    [Optional Cross-Space DINO Edit Dir]

Key unified geometric insight tested here:
  * Pairwise Reference-Candidate Visual Proximity tau_{r,j} (computed via CLIP v_r^T v_j or
    frozen DINOv3 d_r^T d_j) naturally separates:
      - Visual-Twin Neighborhood (high tau_{r,j}, e.g., CIRR 5-twin subsets & near-duplicate FIQ
        hard negatives): tangent displacement s_delta^mag is geometrically exact, while static
        preservation s_perp over-rewards unedited clones -> anneal s_perp, activate s_delta^mag.
      - Visual-Diverse Regime (low/mid tau_{r,j}, e.g., FIQ global gallery & CIRR global scenes):
        chord difference v_j - v_r becomes noisy (-v_r + noise), while frozen DINOv3 s_perp breaks
        semantic ties -> gate down s_delta^mag, keep/boost s_perp via absolute entropy H(p_clip)^p.

Outputs cleanly to `../CIR_data/analysis/probe_v3_dual_geom/<dataset>/<run>_<ckpt>/summary.json`.

Examples (run from CIR_code/):
  python probes/probe_v3_dual_geom.py --dataset cirr --run cirr-v22-final --clean
  python probes/probe_v3_dual_geom.py --dataset fashioniq --run fiq-v22-final --clean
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
from data_v2 import ImageRowDataset, OnlineImageRowDataset, V2SplitStore, load_hub
from eval_v2 import active_protocols, encode_unique_gallery, load_v2_checkpoint
from metrics import rank_query, summarize
from model_v2 import orthogonal_complement_cosine
from runtime import write_json


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--ckpt", default="best.pt")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis/probe_v3_dual_geom"))
    parser.add_argument(
        "--clip-path",
        type=Path,
        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"),
    )
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def extract_queries_fast(model, store, queries, device, batch_size=256, num_workers=4, image_paths=None):
    """Exact V2.2 query encoding returning q_c, v_ref, gamma, and ref_rows (zero dpatch I/O)."""
    ref_rows = [store.row_of[q.reference] for q in queries]
    online = bool(getattr(model, "online_vision", False))
    if online:
        if image_paths is None:
            raise ValueError("online_vision checkpoint requires image_paths.")
        ds = OnlineImageRowDataset(store, image_paths, ref_rows)
    else:
        ds = ImageRowDataset(store, ref_rows)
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
                ref_global, ref_patch, ref_value = model.clip.encode_images_online(px)
            else:
                ref_global = batch["global"].to(device, dtype=torch.bfloat16, non_blocking=True)
                ref_patch = batch["patch"].to(device, dtype=torch.bfloat16, non_blocking=True)
                ref_value = batch["value"].to(device, dtype=torch.bfloat16, non_blocking=True)
            text_words, text_mask, text_eos = model.clip.encode_text(caps, device)
            f_ref, g, spatial_256, patch_mask = model.visual(ref_global, ref_patch, ref_value, return_spatial=True)
            v_ref, _ = model.composer.encode_gallery(f_ref, g)
            f_mod = model.text_enc(text_eos, text_words, text_mask)
            q_c, _, _ = model.composer.compose_query(
                f_ref, g, spatial_256, patch_mask, f_mod, text_words, text_mask, text_eos,
            )
            gamma = (
                model.hub_scorer.gamma(text_eos)
                if model.hub_scorer is not None else torch.zeros((bs, 1), device=device)
            )
        q_list.append(F.normalize(q_c.float(), dim=-1).cpu())
        vr_list.append(F.normalize(v_ref.float(), dim=-1).cpu())
        gam_list.append(gamma.float().cpu())

    return {
        "q_c": torch.cat(q_list, dim=0),
        "v_ref": torch.cat(vr_list, dim=0),
        "gamma": torch.cat(gam_list, dim=0),
        "ref_rows": ref_rows,
    }


def eval_scores(bench, cat_data, score_fn, mask_ref):
    records = []
    for cat, item in cat_data.items():
        scores = score_fn(cat, item).cpu()
        for li, qi in enumerate(item["q_idx"]):
            records.append(rank_query(bench.queries[qi], item["names"], scores[li], item["g_pos"], mask_reference=mask_ref))
    rep = summarize(bench.dataset, records)
    return {k: round(float(v), 2) for k, v in rep["metrics"].items()}


def quantiles_summary(t):
    arr = t.detach().float().cpu().numpy()
    if arr.size == 0:
        return {}
    return {
        "mean": round(float(arr.mean()), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
    }


def main():
    t0 = time.perf_counter()
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = args.output_root / args.dataset / f"{args.run}_{args.ckpt.replace('.pt', '')}"
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = args.runs_root / args.dataset / args.run / "train" / args.ckpt
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"=== V3 Dual-Geometry Probe | {args.dataset} | {args.run}/{args.ckpt} ===", flush=True)
    bench = load_split(args.data_root, args.dataset, "val", args.limit, show_progress=False, combiner_training=True)
    model, meta = load_v2_checkpoint(ckpt_path, args.clip_path, device)
    model.eval()

    online = bool(getattr(model, "online_vision", False))
    store = V2SplitStore(
        args.assets_root, args.dataset, "val",
        need_clip_cache=not online,
        need_dino_cls=True,
        need_dino_modes=False,
        need_clip_modes=False,
        need_hub=True,
        basis="static",
    )
    hub_stat = load_hub(args.assets_root, args.dataset, basis="static")
    hub_disp = load_hub(args.assets_root, args.dataset, basis="displacement")
    W_H = hub_stat["W_H"].to(device)
    U_H_disp = hub_disp["U_H"].to(device)
    U_D_disp = hub_disp["U_D"].to(device)
    sigma_disp = hub_disp["sigma"].to(device).clamp(0.0, 1.0)
    dino_cls_all = store.dino_cls.to(device)

    q_diag = extract_queries_fast(
        model, store, bench.queries, device,
        batch_size=args.batch_size, num_workers=args.num_workers, image_paths=bench.image_paths,
    )
    union_gal = bench.index_galleries if (bench.dataset == "fashioniq" and bench.index_galleries) else bench.galleries
    gal_union = encode_unique_gallery(
        model, store, union_gal, device,
        batch_size=args.batch_size, num_workers=args.num_workers,
        show_progress=True, image_paths=bench.image_paths,
    )

    # Precompute cross-space DINOv3 predicted edit direction for optional H1c synergy check.
    dh_edit_all = F.normalize((q_diag["q_c"].to(device) - q_diag["v_ref"].to(device)) @ W_H, dim=-1)
    pred_dd_all = F.normalize(((dh_edit_all @ U_H_disp) * sigma_disp.unsqueeze(0)) @ U_D_disp.t(), dim=-1)

    results = {
        "dataset": args.dataset,
        "run": args.run,
        "ckpt": args.ckpt,
        "epoch": meta.get("epoch"),
        "protocols": {},
    }

    for pname, mask_ref in active_protocols(bench.dataset, "both"):
        print(f"\n--- Protocol: {pname} (mask_ref={mask_ref}) ---", flush=True)
        g_dict = bench.index_galleries if (bench.dataset == "fashioniq" and pname == "standard") else bench.galleries

        cat_data = {}
        top10_clip_prox, top10_dino_prox, subset_clip_prox, subset_dino_prox, top10_ent_all = [], [], [], [], []
        for cat, names in g_dict.items():
            q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
            u_pos = gal_union[cat]["pos"]
            take = torch.tensor([u_pos[n] for n in names], dtype=torch.long)
            g_rows = [store.row_of[n] for n in names]
            r_rows = [q_diag["ref_rows"][i] for i in q_idx]
            g_pos = {n: i for i, n in enumerate(names)}

            q_vec = q_diag["q_c"][q_idx].to(device)
            v_ref = q_diag["v_ref"][q_idx].to(device)
            g_vec = gal_union[cat]["vec"][take.to(device)]
            gam = q_diag["gamma"][q_idx].to(device)

            s_clip = q_vec @ g_vec.t()
            r_t = torch.as_tensor(r_rows, device=device).unsqueeze(1)
            g_t = torch.as_tensor(g_rows, device=device).unsqueeze(0)
            self_mask = (r_t == g_t)

            # Pairwise visual proximity matrices: CLIP gallery space & frozen DINOv3 space.
            clip_prox = (v_ref @ g_vec.t()).clamp(-1.0, 1.0)               # [Bq, M]
            dino_prox = (dino_cls_all[r_rows] @ dino_cls_all[g_rows].t()).clamp(-1.0, 1.0)

            # Static soft P_perp (V2.2 preservation axis).
            r_hub = store.hub_slice(r_rows, device)
            g_hub = store.hub_slice(g_rows, device)
            s_pperp = orthogonal_complement_cosine(r_hub, g_hub).masked_fill(self_mask, 0.0)

            # Magnitude-aware tangent/chord edit displacement (zero-param closed form).
            dq = q_vec - v_ref
            dq_u = F.normalize(dq, dim=-1, eps=1e-6)
            num = (dq_u @ g_vec.t()) - (dq_u * v_ref).sum(dim=-1, keepdim=True)
            dist_sq = (2.0 - 2.0 * clip_prox).clamp_min(1e-4)
            chord_dir = (num / dist_sq.sqrt()).clamp(-1.0, 1.0)
            q_mag = dq.norm(dim=-1, keepdim=True)
            g_mag = dist_sq.sqrt()
            mag_match = torch.exp(-((g_mag - q_mag) ** 2) / 0.25)
            s_delta_mag = (chord_dir * mag_match).masked_fill(self_mask, 0.0)

            # Cross-space DINOv3 directional displacement (H1c).
            q_t_idx = torch.as_tensor(q_idx, device=device)
            u_dd = pred_dd_all[q_t_idx]
            rw = r_hub["white"].float()
            gw = g_hub["white"].float()
            diff_dot_u = (u_dd @ gw.t()) - (rw * u_dd).sum(dim=-1, keepdim=True)
            diff_sq = (g_hub["norm_sq"].float().unsqueeze(0) + r_hub["norm_sq"].float().unsqueeze(1) - 2.0 * (rw @ gw.t())).clamp_min(1e-4)
            s_dino_dir = (diff_dot_u / diff_sq.sqrt()).clamp(-1.0, 1.0).masked_fill(self_mask, 0.0)

            # Absolute Top-10 CLIP entropy H(p_clip) in [0, 1] (fully per-query, zero dataset mean!).
            s_m = s_clip.masked_fill(self_mask, float("-inf")) if mask_ref else s_clip
            top10 = torch.topk(s_m, min(10, s_m.shape[1]), dim=-1)
            probs10 = torch.softmax(top10.values * 14.0, dim=-1)
            ent_abs = -(probs10 * probs10.clamp_min(1e-12).log()).sum(dim=-1, keepdim=True) / math.log(top10.values.shape[1])

            # Record diagnostic distributions of proximity & entropy.
            top10_clip_prox.append(clip_prox.gather(1, top10.indices).reshape(-1))
            top10_dino_prox.append(dino_prox.gather(1, top10.indices).reshape(-1))
            top10_ent_all.append(ent_abs.reshape(-1))
            if bench.dataset == "cirr":
                for li, qi in enumerate(q_idx):
                    grp_pos = [g_pos[m] for m in bench.queries[qi].group if m != bench.queries[qi].reference and m in g_pos]
                    if grp_pos:
                        gp_t = torch.tensor(grp_pos, device=device)
                        subset_clip_prox.append(clip_prox[li, gp_t])
                        subset_dino_prox.append(dino_prox[li, gp_t])

            cat_data[cat] = {
                "q_idx": q_idx,
                "names": names,
                "g_pos": g_pos,
                "gamma": gam,
                "s_clip": s_clip,
                "s_pperp": s_pperp,
                "s_delta_mag": s_delta_mag,
                "s_dino_dir": s_dino_dir,
                "clip_prox": clip_prox,
                "dino_prox": dino_prox,
                "ent_abs": ent_abs,
                "self_mask": self_mask,
            }

        diag_stats = {
            "top10_clip_prox": quantiles_summary(torch.cat(top10_clip_prox)),
            "top10_dino_prox": quantiles_summary(torch.cat(top10_dino_prox)),
            "top10_ent_abs": quantiles_summary(torch.cat(top10_ent_all)),
        }
        if subset_clip_prox:
            diag_stats["cirr_subset_clip_prox"] = quantiles_summary(torch.cat(subset_clip_prox))
            diag_stats["cirr_subset_dino_prox"] = quantiles_summary(torch.cat(subset_dino_prox))
        print(f"  Geometry diagnostics: {json.dumps(diag_stats)}", flush=True)

        proto_res = {"_geometry_diagnostics": diag_stats}
        proto_res["00_clip_only"] = eval_scores(bench, cat_data, lambda c, d: d["s_clip"], mask_ref)
        proto_res["01_v22_base"] = eval_scores(bench, cat_data, lambda c, d: d["s_clip"] + d["gamma"] * d["s_pperp"], mask_ref)

        # ---- Group A: Localized Tangent-Edit Displacement (tau_{r,j} * s_delta_mag) ----
        # Test Gaussian locality kernel exp(-(1 - prox) / sigma_loc^2) & sigmoid locality kernel
        # using IDENTICAL parameters across both datasets!
        for prox_key in ("clip_prox", "dino_prox"):
            for thr, slope in [(0.45, 10.0), (0.55, 10.0), (0.65, 10.0), (0.55, 15.0)]:
                for lam in (0.08, 0.14):
                    def _make_loc_delta(pk, th, sl, lv):
                        def _fn(c, d):
                            tau = torch.sigmoid(sl * (d[pk] - th))
                            return d["s_clip"] + d["gamma"] * d["s_pperp"] + lv * tau * d["s_delta_mag"]
                        return _fn
                    tag = f"A_loc_{prox_key[:4]}_t{thr:.2f}_s{int(slope)}_l{lam:.2f}"
                    proto_res[tag] = eval_scores(bench, cat_data, _make_loc_delta(prox_key, thr, slope, lam), mask_ref)

        # ---- Group B: Twin-Annealed Preservation Axis ((1 - alpha * tau_{r,j}) * s_pperp) ----
        for prox_key in ("clip_prox", "dino_prox"):
            for thr, alpha in [(0.55, 0.5), (0.55, 1.0), (0.65, 1.0)]:
                def _make_anneal(pk, th, al):
                    def _fn(c, d):
                        tau = torch.sigmoid(10.0 * (d[pk] - th))
                        return d["s_clip"] + d["gamma"] * (1.0 - al * tau) * d["s_pperp"]
                    return _fn
                tag = f"B_ann_{prox_key[:4]}_t{thr:.2f}_a{alpha:.1f}"
                proto_res[tag] = eval_scores(bench, cat_data, _make_anneal(prox_key, thr, alpha), mask_ref)

        # ---- Group C: Unified Dual-Geometry Partition of Unity (Twin-Annealed P_perp + Local Tangent Delta) ----
        # Completely dataset-agnostic formula:
        #   tau = sigmoid(slope * (prox - thr))
        #   S = s_clip + gamma * H_abs^p * (1 - alpha * tau) * s_pperp + lam * tau * s_delta_mag (+ mu_dir * tau * s_dino_dir)
        unified_configs = [
            # (tag, prox_key, thr, slope, alpha_ann, ent_p, lam_delta, mu_dir)
            ("C1_clip_t0.55_a1.0_p0_l0.10", "clip_prox", 0.55, 10.0, 1.0, 0.0, 0.10, 0.00),
            ("C2_clip_t0.55_a1.0_p0_l0.14", "clip_prox", 0.55, 10.0, 1.0, 0.0, 0.14, 0.00),
            ("C3_clip_t0.60_a1.0_p0_l0.14", "clip_prox", 0.60, 12.0, 1.0, 0.0, 0.14, 0.00),
            ("C4_clip_t0.65_a1.0_p0_l0.14", "clip_prox", 0.65, 12.0, 1.0, 0.0, 0.14, 0.00),
            ("C5_dino_t0.50_a1.0_p0_l0.10", "dino_prox", 0.50, 10.0, 1.0, 0.0, 0.10, 0.00),
            ("C6_dino_t0.55_a1.0_p0_l0.14", "dino_prox", 0.55, 10.0, 1.0, 0.0, 0.14, 0.00),
            ("C7_dino_t0.60_a1.0_p0_l0.14", "dino_prox", 0.60, 12.0, 1.0, 0.0, 0.14, 0.00),
            ("C8_clip_t0.60_a1.0_p2_l0.14", "clip_prox", 0.60, 12.0, 1.0, 2.0, 0.14, 0.00),
            ("C9_dino_t0.55_a1.0_p2_l0.14", "dino_prox", 0.55, 10.0, 1.0, 2.0, 0.14, 0.00),
            ("C10_clip_t0.60_a1.0_p2_l0.14_d0.04", "clip_prox", 0.60, 12.0, 1.0, 2.0, 0.14, 0.04),
            ("C11_dino_t0.55_a1.0_p2_l0.14_d0.04", "dino_prox", 0.55, 10.0, 1.0, 2.0, 0.14, 0.04),
            # Bonus: Query-adaptive local twinness (how twin-crowded is the query's Top-10 neighborhood?)
            ("C12_both_t0.60_a1.0_p2_l0.14", "both", 0.60, 12.0, 1.0, 2.0, 0.14, 0.00),
        ]
        for tag, pk, th, sl, al, ep, lv, mv in unified_configs:
            def _make_unified(pk=pk, th=th, sl=sl, al=al, ep=ep, lv=lv, mv=mv):
                def _fn(c, d):
                    if pk == "both":
                        prox = 0.5 * (d["clip_prox"] + d["dino_prox"])
                    else:
                        prox = d[pk]
                    tau = torch.sigmoid(sl * (prox - th))
                    ent_mult = d["ent_abs"].pow(ep) if ep > 0.0 else 1.0
                    s = d["s_clip"] + d["gamma"] * ent_mult * (1.0 - al * tau) * d["s_pperp"]
                    s = s + lv * tau * d["s_delta_mag"]
                    if mv > 0.0:
                        s = s + mv * tau * d["s_dino_dir"]
                    return s
                return _fn
            proto_res[tag] = eval_scores(bench, cat_data, _make_unified(), mask_ref)

        results["protocols"][pname] = proto_res
        print(f"\n=== Summary [{args.dataset} / {pname}] ===", flush=True)
        for k, v in proto_res.items():
            if k.startswith("_"):
                continue
            print(f"  {k:36s} | {json.dumps(v)}", flush=True)

    results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    write_json(out_dir / "summary.json", results)
    print(f"\nDone in {results['elapsed_sec']}s. Saved: {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
