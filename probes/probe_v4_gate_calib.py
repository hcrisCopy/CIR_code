"""Verify self-calibrating detached ZCA-SSL gate on pure CLIP `v4_base` across CIRR, FIQ, and Shoes.

Tests 3 dataset-agnostic, train-only gate calibration objectives (100% identical hyperparameters
across all 3 datasets, zero val/test leakage):
  - Calib-A (`top8_qt`):        top-8 hard CLIP targets only (unmasked off-diag ZCA), bias=-3.5, lr=1e-3.
  - Calib-B (`top8_qt_ownref`): top-8 hard CLIP targets + explicit own-reference twin column (s_zca=1.0).
  - Calib-C (`top8_qt_qr`):     top-8 hardest CLIP confusers from unified `[targets | refs]` pool
                                (matching bidirectional `loss_nce`'s exact negative pool!).

Evaluates each calibrated gate with official `rank_query` at unified alpha_E in {0.0, 0.20, 0.25, 0.35}
and writes JSON to `../CIR_data/analysis/probe_v4_gate_calib/`.
"""

import argparse
import json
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import assets
from data import load_split
from data_v2 import OnlineImageRowDataset, V2SplitStore, VisualNeighborhoodBatchSampler
from eval_v2 import active_protocols, compute_train_qb_biases, encode_unique_gallery, load_v2_checkpoint
from metrics import rank_query, summarize
from model_v2 import StaticHubScorer
from model_v21 import masked_smooth_ce
from probe_dual_regime_unified import build_token_subspace_batch
from probe_pi1_causal_audit import compute_decomposed_subspace_terms
from runtime import write_json


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=["cirr", "fashioniq", "shoes"])
    p.add_argument("--train-n", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--gamma-max", type=float, default=0.18)
    p.add_argument("--gate-lr", type=float, default=1e-3)
    p.add_argument("--gate-epochs", type=int, default=12)
    p.add_argument("--bias-init", type=float, default=-3.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    p.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    p.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis/probe_v4_gate_calib"))
    p.add_argument("--clip-path", type=Path,
                   default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    return p.parse_args()


@torch.inference_mode()
def encode_queries_v4base(model, store, queries, image_paths, device, batch_size=256, num_workers=8, max_rank=8):
    ref_rows = [store.row_of[q.reference] for q in queries]
    ds = OnlineImageRowDataset(store, image_paths, ref_rows)
    ld = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    q_l, vr_l, eos_l, b_l = [], [], [], []
    off = 0
    for batch in ld:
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
        b_ft, _ = build_token_subspace_batch(tw, tm, teos, max_rank=max_rank)
        q_l.append(F.normalize(q_c.float(), dim=-1).cpu())
        vr_l.append(F.normalize(v_ref.float(), dim=-1).cpu())
        eos_l.append(F.normalize(teos.float(), dim=-1).cpu())
        b_l.append(b_ft)
    return {
        "q_c": torch.cat(q_l),
        "v_ref": torch.cat(vr_l),
        "text_eos": torch.cat(eos_l),
        "b_ft": torch.cat(b_l),
        "ref_rows": ref_rows,
    }


@torch.inference_mode()
def encode_train_subset(model, data_root, assets_root, ds_name, use_dict, train_n, device, batch_size, num_workers, seed):
    tr_bench = load_split(data_root, ds_name, "train", 0, show_progress=False, combiner_text=use_dict)
    tr_store = V2SplitStore(
        assets_root, ds_name, "train",
        need_clip_cache=False, need_dino_cls=True, need_zca=True, zca_dataset=ds_name,
    )
    rng = np.random.default_rng(seed)
    n_tot = len(tr_bench.queries)
    take = rng.choice(n_tot, size=min(train_n, n_tot), replace=False)
    sub_q = [tr_bench.queries[int(i)] for i in take]

    # Encode unique train images (refs U tgts) ONCE for speed.
    ref_rows = [tr_store.row_of[q.reference] for q in sub_q]
    tgt_rows = [tr_store.row_of[q.target] for q in sub_q]
    uniq_rows = sorted(set(ref_rows) | set(tgt_rows))
    r2p = {r: i for i, r in enumerate(uniq_rows)}
    ds_img = OnlineImageRowDataset(tr_store, tr_bench.image_paths, uniq_rows)
    ld_img = DataLoader(ds_img, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    v_list = []
    for batch in ld_img:
        px = batch["pixel"].to(device, dtype=torch.bfloat16, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v, _ = model.encode_gallery_batch(pixel_values=px)
        v_list.append(F.normalize(v.float(), dim=-1).cpu())
    v_uniq = torch.cat(v_list, dim=0)
    v_ref = v_uniq[torch.tensor([r2p[r] for r in ref_rows], dtype=torch.long)]
    v_tgt = v_uniq[torch.tensor([r2p[r] for r in tgt_rows], dtype=torch.long)]

    # Encode query embeddings + text_eos (reuse pre-encoded pixels via fast batch pass).
    ds_q = OnlineImageRowDataset(tr_store, tr_bench.image_paths, ref_rows)
    ld_q = DataLoader(ds_q, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    q_list, eos_list = [], []
    off = 0
    for batch in ld_q:
        px = batch["pixel"].to(device, dtype=torch.bfloat16, non_blocking=True)
        bs = px.shape[0]
        caps = [sub_q[off + i].caption for i in range(bs)]
        off += bs
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rg, rp, rv = model.clip.encode_images_online(px)
            tw, tm, teos = model.clip.encode_text(caps, device)
            f_ref, g, sp256, pmask = model.visual(rg, rp, rv, return_spatial=True)
            f_mod = model.text_enc(teos, tw, tm)
            q_c, _, _ = model.composer.compose_query(f_ref, g, sp256, pmask, f_mod, tw, tm, teos)
        q_list.append(F.normalize(q_c.float(), dim=-1).cpu())
        eos_list.append(F.normalize(teos.float(), dim=-1).cpu())

    return {
        "q_c": torch.cat(q_list, dim=0),
        "v_ref": v_ref,
        "v_tgt": v_tgt,
        "text_eos": torch.cat(eos_list, dim=0),
        "z_ref": tr_store.dino_zca[torch.tensor(ref_rows, dtype=torch.long)],
        "z_tgt": tr_store.dino_zca[torch.tensor(tgt_rows, dtype=torch.long)],
        "clip_tgt": tr_store.clip_global[torch.tensor(tgt_rows, dtype=torch.long)],
        "ref_rows": torch.tensor(ref_rows, dtype=torch.long),
        "tgt_rows": torch.tensor(tgt_rows, dtype=torch.long),
    }


def fit_detached_gate(tr, mode, scale_val, gamma_max, bias_init, lr, epochs, device, seed=42):
    """Fit ONLY StaticHubScorer (263K params) on hard-neighborhood batches of train split."""
    torch.manual_seed(seed)
    scorer = StaticHubScorer(dim=tr["text_eos"].shape[1], gamma_max=gamma_max, dropout=0.45).to(device)
    nn.init.constant_(scorer.gate[-1].bias, float(bias_init))
    opt = torch.optim.AdamW(scorer.parameters(), lr=lr, weight_decay=0.05)

    samp = VisualNeighborhoodBatchSampler(tr["clip_tgt"], batch_size=64, cluster_size=8, seed=seed)
    q_all = tr["q_c"].clone().to(device)
    vr_all = tr["v_ref"].clone().to(device)
    vt_all = tr["v_tgt"].clone().to(device)
    te_all = tr["text_eos"].clone().to(device)
    zr_all = tr["z_ref"].clone().to(device)
    zt_all = tr["z_tgt"].clone().to(device)
    rr_all = tr["ref_rows"].to(device)
    tr_all = tr["tgt_rows"].to(device)

    scorer.train()
    for ep in range(1, epochs + 1):
        samp.set_epoch(ep)
        for idxs in samp:
            idx = torch.tensor(idxs, dtype=torch.long, device=device)
            b = idx.shape[0]
            qv, vr, vt = q_all[idx], vr_all[idx], vt_all[idx]
            te, zr, zt = te_all[idx], zr_all[idx], zt_all[idx]
            rr, tt = rr_all[idx], tr_all[idx]

            eye = torch.eye(b, dtype=torch.bool, device=device)
            dup_t = (tt.unsqueeze(1) == tt.unsqueeze(0)) & (~eye)
            dup_r = (tt.unsqueeze(1) == rr.unsqueeze(0))
            labels = torch.arange(b, device=device)

            sim_qt = qv @ vt.t()
            sim_qr = qv @ vr.t()
            sp_qt = zr @ zt.t()
            diag_same = (rr == tt)
            if diag_same.any():
                sp_qt = sp_qt.masked_fill(torch.diag(diag_same), 0.0)
            sp_qr = zr @ zr.t()  # own ref has diag == 1.0!

            opt.zero_grad()
            gam = scorer.gamma(te).float()  # [B, 1]

            if mode == "top8_qt":
                fused_qt = sim_qt + gam * sp_qt
                neg = sim_qt.masked_fill(eye | dup_t, float("-inf"))
                top = torch.topk(neg, 8, dim=-1).indices
                sel = torch.cat([labels.unsqueeze(1), top], dim=1)
                valid = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=device),
                                   torch.isfinite(neg.gather(1, top))], dim=1)
                logits = fused_qt.gather(1, sel) * scale_val
            elif mode == "top8_qt_ownref":
                fused_qt = sim_qt + gam * sp_qt
                neg = sim_qt.masked_fill(eye | dup_t, float("-inf"))
                top = torch.topk(neg, 8, dim=-1).indices
                sel = torch.cat([labels.unsqueeze(1), top], dim=1)
                # Explicit unedited-twin reference column with S_P(r_i, r_i) = 1.0 (un-annealed brake!)
                own_ref_logit = (sim_qr[labels, labels].unsqueeze(1) + gam * 1.0)
                own_ref_valid = (tt != rr).unsqueeze(1)
                valid = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=device),
                                   torch.isfinite(neg.gather(1, top)), own_ref_valid], dim=1)
                logits = torch.cat([fused_qt.gather(1, sel), own_ref_logit], dim=1) * scale_val
            elif mode == "top8_qt_qr":
                # Unified [targets | refs] negative pool matching bidirectional loss_nce!
                sim_all = torch.cat([sim_qt, sim_qr], dim=1)
                sp_all = torch.cat([sp_qt, sp_qr], dim=1)
                fused_all = sim_all + gam * sp_all
                invalid_neg = torch.cat([eye | dup_t, dup_r], dim=1)
                neg = sim_all.masked_fill(invalid_neg, float("-inf"))
                top = torch.topk(neg, 8, dim=-1).indices
                sel = torch.cat([labels.unsqueeze(1), top], dim=1)
                valid = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=device),
                                   torch.isfinite(neg.gather(1, top))], dim=1)
                logits = fused_all.gather(1, sel) * scale_val
            elif mode == "top8_qt_qr_ann":
                # Same unified [targets | refs] pool, but WITH actual inference annealing (1 - pi^4)!
                # Wait: on own_ref pi=1 so (1-pi^4)=0; near-twins have pi~0.5..0.8 so (1-pi^4)>0.
                sim_all = torch.cat([sim_qt, sim_qr], dim=1)
                prox_all = torch.cat([(vr @ vt.t()).clamp(0, 1), (vr @ vr.t()).clamp(0, 1)], dim=1)
                sp_all = (1.0 - prox_all.pow(4.0)) * torch.cat([sp_qt, sp_qr], dim=1)
                fused_all = sim_all + gam * sp_all
                invalid_neg = torch.cat([eye | dup_t, dup_r], dim=1)
                neg = sim_all.masked_fill(invalid_neg, float("-inf"))
                top = torch.topk(neg, 8, dim=-1).indices
                sel = torch.cat([labels.unsqueeze(1), top], dim=1)
                valid = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=device),
                                   torch.isfinite(neg.gather(1, top))], dim=1)
                logits = fused_all.gather(1, sel) * scale_val
            else:
                raise ValueError(mode)

            loss = masked_smooth_ce(logits, torch.zeros(b, dtype=torch.long, device=device), valid, 0.05)
            loss.backward()
            opt.step()

    scorer.eval()
    return scorer


def eval_official(bench, g_info, score_by_cat, mask_ref):
    recs = []
    for cat, info in g_info.items():
        sc = score_by_cat[cat].cpu()
        for loc_i, qi in enumerate(info["q_idx"]):
            recs.append(rank_query(bench.queries[qi], info["names"], sc[loc_i], info["pos"], mask_reference=mask_ref))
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
    modes = ["top8_qt", "top8_qt_ownref", "top8_qt_qr", "top8_qt_qr_ann"]
    summary = {}

    for ds_name in args.datasets:
        t0 = time.perf_counter()
        run_name = run_map[ds_name]
        ckpt = args.runs_root / ds_name / run_name / "train" / "best.pt"
        model, meta = load_v2_checkpoint(ckpt, args.clip_path, device)
        use_dict = bool(meta.get("use_dict", True))
        scale_val = float(model.scale.detach().float().item())

        tr = encode_train_subset(
            model, args.data_root, args.assets_root, ds_name, use_dict,
            args.train_n, device, args.batch_size, args.num_workers, args.seed,
        )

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

        val_eos = q_val["text_eos"].to(device)
        gammas = {}
        for mode in modes:
            sc_net = fit_detached_gate(
                tr, mode, scale_val, args.gamma_max, args.bias_init, args.gate_lr, args.gate_epochs, device, args.seed,
            )
            with torch.inference_mode():
                g_val = sc_net.gamma(val_eos).float().cpu()
            gammas[mode] = g_val

        ds_res = {"gamma_means": {m: round(float(gammas[m].mean().item()), 4) for m in modes}, "protocols": {}}
        print(f"\n=== {ds_name}/{run_name} ({time.perf_counter()-t0:.1f}s) | gamma_means={ds_res['gamma_means']} ===", flush=True)

        for pname, mask_ref in active_protocols(ds_name, "both"):
            g_dict = bench.index_galleries if (ds_name == "fashioniq" and pname == "standard") else bench.galleries
            g_info, C_d, Z_d, P_d, E_d = {}, {}, {}, {}, {}
            for cat in dict.fromkeys(q.category for q in bench.queries):
                q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
                names = g_dict[cat]
                u_pos = gal[cat]["pos"]
                take = torch.tensor([u_pos[n] for n in names], dtype=torch.long, device=device)
                g_rows = [store.row_of[n] for n in names]
                g_info[cat] = {"names": names, "pos": {n: i for i, n in enumerate(names)}, "q_idx": q_idx}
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
                s_zca = ((1.0 - prox.pow(4.0)) * (rz @ gz.t())).masked_fill(self_m, 0.0)
                edot = compute_decomposed_subspace_terms(qv, vr, gv, q_val["b_ft"][q_idx], self_m)["exec_dot"]
                C_d[cat], Z_d[cat], P_d[cat], E_d[cat] = c_mat, s_zca, prox, edot

            p_res = {}
            p_res["base_C"] = eval_official(bench, g_info, C_d, mask_ref)
            for mode in modes:
                g_all = gammas[mode]
                for a_val in (0.0, 0.20, 0.25):
                    sc = {c: C_d[c] + g_all[g_info[c]["q_idx"]].to(device) * Z_d[c] + a_val * P_d[c] * E_d[c] for c in g_info}
                    p_res[f"{mode}_a{int(a_val*100):02d}"] = eval_official(bench, g_info, sc, mask_ref)
            ds_res["protocols"][pname] = p_res
            print(f"  [{pname}] base_C={p_res['base_C']}", flush=True)
            for mode in modes:
                print(
                    f"    {mode:15s} (g={ds_res['gamma_means'][mode]:.4f}) | "
                    f"a=0.00:{p_res[f'{mode}_a00']['Avg']:.2f} | "
                    f"a=0.20:{p_res[f'{mode}_a20']['Avg']:.2f} ({p_res[f'{mode}_a20']}) | "
                    f"a=0.25:{p_res[f'{mode}_a25']['Avg']:.2f}",
                    flush=True,
                )
        summary[ds_name] = ds_res

    write_json(args.output_root / "summary.json", summary)
    print(f"\nSaved -> {args.output_root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
