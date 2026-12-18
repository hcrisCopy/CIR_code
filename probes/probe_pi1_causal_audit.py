"""Strict Causal Audit of Proximity-Anchored Instruction-Subspace Verification (pi^1) & Dual loss_gate.

Decomposes `prox(r, j) * exec_dot(q, r, j)` algebraically into:
    prox(r, j) * (<d_T, g_j> - <d_T, r>)
    = prox(r, j) * <d_T, g_j>  +  prox(r, j) * (-<d_T, r>)
                                  ^^^^^^^^^^^^^^^^^^^^^^^^^
                                  pure reference-proximity bias term!

Audits REAL `pi^1 * S_E` on CIRR, FashionIQ (15.4k & 8.6k), and Shoes against:
  1. `B_SHUF`         : Shuffled instruction subspace B(T)
  2. `B_RAND`         : Random orthonormal basis of matched rank
  3. `ONLY_ref_bias`  : Pure `prox(r, j) * (-<d_T, r>)` without candidate edit term!
  4. `CONST_prox`     : Pure `prox(r, j) * c_rms` (constant scalar replacing S_E)
  5. `CONST_pi`       : Unanchored `mean(prox) * S_E` (removes proximity gating)
  6. `INVERT_1m_pi`   : `(1 - prox) * S_E` (inverted proximity gating)
  7. `DINO_SHUF`      : Shuffled gallery ZCA-DINO
  8. `DINO_CONST1`    : Constant 1 replacing ZCA-DINO
  9. Pure candidate-only / mean-centered variants:
       - `pi1 * (exec_dot - mean_j(exec_dot))` (zero-mean centered per query)
       - `pi1 * <d_T, g>` (no `-<d_T, r>` bias term!)
       - `pi1 * ReLU(exec_dot)` and `pi1 * exec_sm25` (zero-mean & raw)
 10. Exact V3.1-style un-annealed `S_P^ZCA` + `pi^1 * S_E` stop-gradient `loss_gate`
     trained strictly on train split with `text_eos.detach()`.

Outputs strictly to `../CIR_data/analysis/probe_pi1_causal_audit/<dataset>/`.
"""

import argparse
import json
import shutil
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
from data_v2 import OnlineImageRowDataset, V2SplitStore
from eval_v2 import active_protocols, compute_train_qb_biases, encode_unique_gallery, load_v2_checkpoint
from model_v2 import orthogonal_complement_cosine
from probe_dual_regime_unified import (
    apply_zca,
    build_random_matched_bases,
    encode_queries_pack,
    eval_score_dict,
    fit_train_cls_zca,
)
from runtime import write_json


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=["cirr", "fashioniq", "shoes"])
    p.add_argument("--run", required=True)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-rank", type=int, default=8)
    p.add_argument("--zca-eps", type=float, default=0.05)
    p.add_argument("--train-gate-n", type=int, default=4096)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    p.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    p.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis/probe_pi1_causal_audit"))
    p.add_argument("--clip-path", type=Path, default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    p.add_argument("--clean", action="store_true")
    return p.parse_args()


@torch.inference_mode()
def compute_decomposed_subspace_terms(qv, vr, gv, b_basis, self_mask, chunk=256):
    """Return exec_dot, cand_dot (<d_T, g>), ref_bias (-<d_T, r>), and exec_sm25."""
    n_q, n_g = qv.shape[0], gv.shape[0]
    device = qv.device
    exec_dot = torch.empty((n_q, n_g), device=device, dtype=torch.float32)
    cand_dot = torch.empty((n_q, n_g), device=device, dtype=torch.float32)
    ref_bias = torch.empty((n_q, 1), device=device, dtype=torch.float32)
    exec_sm25 = torch.empty((n_q, n_g), device=device, dtype=torch.float32)
    eps = 1e-6
    for s in range(0, n_q, chunk):
        e = min(s + chunk, n_q)
        b = b_basis[s:e].to(device)
        q_p = torch.einsum("cd,cdr->cr", qv[s:e], b)
        r_p = torch.einsum("cd,cdr->cr", vr[s:e], b)
        g_p = torch.einsum("gd,cdr->cgr", gv, b)
        dq = q_p - r_p
        dg = g_p - r_p.unsqueeze(1)
        dq_n = F.normalize(dq, dim=-1, eps=eps)
        cdot = torch.einsum("cr,cgr->cg", dq_n, g_p)
        rbias = -torch.einsum("cr,cr->c", dq_n, r_p).unsqueeze(1)
        dot = cdot + rbias
        dg_sq = dg.square().sum(dim=-1)
        cand_dot[s:e] = cdot
        ref_bias[s:e] = rbias
        exec_dot[s:e] = dot
        exec_sm25[s:e] = dot / (dg_sq + 0.25 * 0.25).sqrt()
    return {
        "exec_dot": exec_dot.masked_fill(self_mask, 0.0),
        "cand_dot": cand_dot.masked_fill(self_mask, 0.0),
        "ref_bias": ref_bias,
        "exec_sm25": exec_sm25.masked_fill(self_mask, 0.0),
    }


def fit_unannealed_dual_loss_gate(model, args, zca_mu, zca_w, device):
    """Exact V3.1-style stop-gradient `loss_gate` with UN-ANNEALED S_P^ZCA + pi^1 * S_E."""
    tr_bench = load_split(args.data_root, args.dataset, "train", 0, show_progress=False, combiner_training=True)
    tr_store = V2SplitStore(
        args.assets_root, args.dataset, "train",
        need_clip_cache=False, need_dino_cls=True, need_hub=False, basis="static",
    )
    rng = np.random.default_rng(args.seed)
    n_tot = len(tr_bench.queries)
    take = rng.choice(n_tot, size=min(args.train_gate_n, n_tot), replace=False)
    sub_q = [tr_bench.queries[int(i)] for i in take]

    q_tr = encode_queries_pack(
        model, tr_store, sub_q, device, args.batch_size, args.num_workers, tr_bench.image_paths, args.max_rank,
    )
    tgt_rows = [tr_store.row_of[q.target] for q in sub_q]
    uniq_tgt = sorted(set(tgt_rows))
    t_pos = {r: i for i, r in enumerate(uniq_tgt)}
    ds_t = OnlineImageRowDataset(tr_store, tr_bench.image_paths, uniq_tgt)
    ld_t = DataLoader(ds_t, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    vt_l = []
    with torch.inference_mode():
        for batch in tqdm(ld_t, desc="Encoding train targets (dual loss_gate)", leave=False):
            px = batch["pixel"].to(device, dtype=torch.bfloat16, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                vt, _ = model.encode_gallery_batch(pixel_values=px)
            vt_l.append(F.normalize(vt.float(), dim=-1).cpu())
    vt_all = torch.cat(vt_l, dim=0)[torch.tensor([t_pos[r] for r in tgt_rows], dtype=torch.long)].clone()

    dino_all = apply_zca(tr_store.dino_cls, zca_mu, zca_w).cpu()
    dr_all = dino_all[torch.tensor(q_tr["ref_rows"], dtype=torch.long)].clone()
    dt_all = dino_all[torch.tensor(tgt_rows, dtype=torch.long)].clone()

    qv_all = q_tr["q_c"].clone()
    vr_all = q_tr["v_ref"].clone()
    teos_all = q_tr["text_eos"].clone()
    b_all = q_tr["b_ft"].clone()
    r_row_t = torch.tensor(q_tr["ref_rows"], dtype=torch.long)
    t_row_t = torch.tensor(tgt_rows, dtype=torch.long)
    scale_val = float(model.scale.detach().float().item())
    n = len(sub_q)

    fitted = {}
    for mode_name, edit_kind, topk_gate in [
        ("v31style_fullB_pi1_edot", "edot", 0),
        ("v31style_fullB_pi1_sm25", "sm25", 0),
        ("v31style_fullB_pi1_cdot", "cdot", 0),
        ("v31style_top16_pi1_edot", "edot", 16),
        ("v31style_top16_pi1_sm25", "sm25", 16),
    ]:
        torch.manual_seed(args.seed)
        # Match V3.1 StaticHubScorer MLP architecture: LayerNorm -> Linear(1024, 256) -> GELU -> Linear(256, 2)
        gate_net = nn.Sequential(
            nn.LayerNorm(teos_all.shape[1]),
            nn.Linear(teos_all.shape[1], 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2),
        ).to(device)
        nn.init.zeros_(gate_net[-1].weight)
        nn.init.constant_(gate_net[-1].bias, -1.5)
        opt = torch.optim.AdamW(gate_net.parameters(), lr=1e-3, weight_decay=5e-2)

        bs = 128
        for ep in range(8):
            perm = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed + ep))
            for s in range(0, n - bs + 1, bs):
                idx = perm[s:s + bs]
                qv = qv_all[idx].to(device)
                vr = vr_all[idx].to(device)
                vt = vt_all[idx].to(device)
                dr = dr_all[idx].to(device)
                dt = dt_all[idx].to(device)
                te = teos_all[idx].to(device)
                bb = b_all[idx].to(device)
                rr = r_row_t[idx].to(device)
                tr = t_row_t[idx].to(device)

                eye = torch.eye(bs, dtype=torch.bool, device=device)
                dup_t = (tr.unsqueeze(1) == tr.unsqueeze(0)) & (~eye)
                dup_r = (tr.unsqueeze(1) == rr.unsqueeze(0))
                self_m = (rr.unsqueeze(1) == tr.unsqueeze(0))

                sim_qt = qv @ vt.t()
                sim_qr = qv @ vr.t()
                prox = (vr @ vt.t()).clamp(0.0, 1.0)
                # Key V3.1 lesson: keep UN-ANNEALED S_P inside training loss_gate!
                s_p = (dr @ dt.t()).masked_fill(self_m, 0.0)

                q_p = torch.einsum("bd,bdr->br", qv, bb)
                r_p = torch.einsum("bd,bdr->br", vr, bb)
                g_p = torch.einsum("gd,bdr->bgr", vt, bb)
                dq_n = F.normalize(q_p - r_p, dim=-1, eps=1e-6)
                dg = g_p - r_p.unsqueeze(1)
                cdot = torch.einsum("br,bgr->bg", dq_n, g_p)
                dot = cdot - torch.einsum("br,br->b", dq_n, r_p).unsqueeze(1)
                if edit_kind == "edot":
                    s_e = (prox * dot).masked_fill(self_m, 0.0)
                elif edit_kind == "cdot":
                    s_e = (prox * cdot).masked_fill(self_m, 0.0)
                else:
                    s_e = (prox * dot / (dg.square().sum(dim=-1) + 0.25 * 0.25).sqrt()).masked_fill(self_m, 0.0)

                opt.zero_grad()
                out = gate_net(te)
                ap = 0.20 * torch.sigmoid(out[:, 0:1])
                ae = 0.40 * torch.sigmoid(out[:, 1:2])
                fused_qt = sim_qt + ap * s_p + ae * s_e
                labels = torch.arange(bs, device=device)
                if topk_gate > 0:
                    neg_clip = sim_qt.masked_fill(eye | dup_t, float("-inf"))
                    top_idx = torch.topk(neg_clip, min(topk_gate, bs - 1), dim=-1).indices
                    sel = torch.cat([labels.unsqueeze(1), top_idx], dim=1)
                    valid_sel = torch.cat([
                        torch.ones((bs, 1), dtype=torch.bool, device=device),
                        torch.isfinite(neg_clip.gather(1, top_idx)),
                    ], dim=1)
                    # Include reference hard-negative column too so self-twins calibrate ap down & ae up!
                    ref_col = sim_qr[labels, labels].unsqueeze(1)
                    ref_valid = (tr != rr).unsqueeze(1)
                    logits = torch.cat([fused_qt.gather(1, sel), ref_col], dim=1) * scale_val
                    v_all = torch.cat([valid_sel, ref_valid], dim=1)
                    loss = F.cross_entropy(logits.masked_fill(~v_all, float("-inf")), torch.zeros(bs, dtype=torch.long, device=device), label_smoothing=0.05)
                else:
                    valid_q2t = torch.cat([~dup_t, ~dup_r], dim=1)
                    logits = torch.cat([fused_qt, sim_qr], dim=1) * scale_val
                    loss = F.cross_entropy(logits.masked_fill(~valid_q2t, float("-inf")), labels, label_smoothing=0.05)
                loss.backward()
                opt.step()

        gate_net.eval()
        with torch.inference_mode():
            g_tr = gate_net(teos_all[:512].to(device))
            mean_ap = round(float((0.20 * torch.sigmoid(g_tr[:, 0])).mean().item()), 4)
            mean_ae = round(float((0.40 * torch.sigmoid(g_tr[:, 1])).mean().item()), 4)
        fitted[mode_name] = {
            "net": gate_net,
            "edit_kind": edit_kind,
            "mean_ap": mean_ap,
            "mean_ae": mean_ae,
        }
    return fitted


def main():
    t0 = time.perf_counter()
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")

    out_dir = args.output_root / args.dataset
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bench = load_split(args.data_root, args.dataset, "val", 0, show_progress=False, combiner_training=True)
    ckpt = args.runs_root / args.dataset / args.run / "train" / "best.pt"
    model, _ = load_v2_checkpoint(ckpt, args.clip_path, device)
    store = V2SplitStore(
        args.assets_root, args.dataset, "val",
        need_clip_cache=False, need_dino_cls=True, need_hub=True, basis="static",
    )

    print(f"\n[1/3] Encoding {args.dataset}/{args.run} + train-only ZCA...", flush=True)
    zca_mu, zca_w = fit_train_cls_zca(args.assets_root, args.dataset, eps=args.zca_eps)
    val_dino_zca = apply_zca(store.dino_cls, zca_mu, zca_w).to(device)
    q_pack = encode_queries_pack(
        model, store, bench.queries, device, args.batch_size, args.num_workers, bench.image_paths, args.max_rank,
    )
    union_gal = bench.index_galleries if (bench.dataset == "fashioniq" and bench.index_galleries) else bench.galleries
    gal_u = encode_unique_gallery(
        model, store, union_gal, device, args.batch_size, args.num_workers, show_progress=True, image_paths=bench.image_paths,
    )
    compute_train_qb_biases(
        model, args.data_root, args.assets_root, args.dataset, gal_u, device,
        args.batch_size, args.num_workers, 4096, 14.0, "lse", "static", False,
    )

    rng = np.random.default_rng(args.seed)
    shuf_perm = torch.from_numpy(rng.permutation(len(bench.queries))).long()
    b_shuf_all = q_pack["b_ft"][shuf_perm]
    b_rand_all = build_random_matched_bases(q_pack["r_ft"], q_pack["q_c"].shape[1], args.max_rank, seed=args.seed + 7)

    print(f"[2/3] Fitting un-annealed dual stop-gradient `loss_gate` (N={args.train_gate_n})...", flush=True)
    dual_gates = fit_unannealed_dual_loss_gate(model, args, zca_mu, zca_w, device)
    print("  Learned mean gates (aP, aE):", {k: (v["mean_ap"], v["mean_ae"]) for k, v in dual_gates.items()}, flush=True)

    summary = {
        "dataset": args.dataset,
        "run": args.run,
        "learned_mean_gates": {k: {"aP": v["mean_ap"], "aE": v["mean_ae"]} for k, v in dual_gates.items()},
        "protocols": {},
    }

    for pname, mask_ref in active_protocols(bench.dataset, "both"):
        g_dict = bench.index_galleries if (bench.dataset == "fashioniq" and pname == "standard") else bench.galleries
        cat_packs = {}
        for cat, names in g_dict.items():
            q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
            u_pos = gal_u[cat]["pos"]
            take = torch.tensor([u_pos[n] for n in names], dtype=torch.long)
            g_rows = [store.row_of[n] for n in names]
            r_rows = [q_pack["ref_rows"][i] for i in q_idx]

            qv = q_pack["q_c"][q_idx].to(device)
            vr = q_pack["v_ref"][q_idx].to(device)
            gv = gal_u[cat]["vec"][take.to(device)]
            gam = q_pack["gamma"][q_idx].to(device)
            teos = q_pack["text_eos"][q_idx].to(device)
            qb = gal_u[cat]["qb_bias"][take.to(device)].unsqueeze(0)

            s_c = (qv @ gv.t()) - 0.50 * qb
            prox = (vr @ gv.t()).clamp(0.0, 1.0)
            ann4 = 1.0 - prox.pow(4)
            self_m = torch.as_tensor(r_rows, device=device).unsqueeze(1) == torch.as_tensor(g_rows, device=device).unsqueeze(0)
            rhub = store.hub_slice(r_rows, device)
            ghub = store.hub_slice(g_rows, device)
            p_wperp = orthogonal_complement_cosine(rhub, ghub).masked_fill(self_m, 0.0)

            r_t = torch.tensor(r_rows, dtype=torch.long, device=device)
            g_t = torch.tensor(g_rows, dtype=torch.long, device=device)
            dino_zca = (val_dino_zca[r_t] @ val_dino_zca[g_t].t()).masked_fill(self_m, 0.0)
            g_shuf = g_t[torch.from_numpy(rng.permutation(len(g_rows))).to(device)]
            dino_shuf = (val_dino_zca[r_t] @ val_dino_zca[g_shuf].t()).masked_fill(self_m, 0.0)

            t_real = compute_decomposed_subspace_terms(qv, vr, gv, q_pack["b_ft"][q_idx], self_m)
            t_shuf = compute_decomposed_subspace_terms(qv, vr, gv, b_shuf_all[q_idx], self_m)
            t_rand = compute_decomposed_subspace_terms(qv, vr, gv, b_rand_all[q_idx], self_m)

            g_pos_map = {n: i for i, n in enumerate(names)}
            src_pos = torch.tensor([g_pos_map[bench.queries[i].reference] for i in q_idx], dtype=torch.long, device=device)
            tgt_pos = torch.tensor([g_pos_map[bench.queries[i].target] for i in q_idx], dtype=torch.long, device=device)
            grp_pos = None
            if bench.dataset == "cirr":
                grp_pos = torch.tensor(
                    [[g_pos_map[m] for m in bench.queries[i].group if m != bench.queries[i].reference] for i in q_idx],
                    dtype=torch.long, device=device,
                )
            cat_packs[cat] = {
                "names": names, "src_pos": src_pos, "tgt_pos": tgt_pos, "grp_pos": grp_pos,
                "row_ar": torch.arange(len(q_idx), dtype=torch.long, device=device),
                "col_ar": torch.arange(len(names), dtype=torch.long, device=device).unsqueeze(0),
                "C": s_c, "gam": gam, "teos": teos, "prox": prox, "ann4": ann4, "self_m": self_m,
                "p_wperp": p_wperp, "dino_zca": dino_zca, "dino_shuf": dino_shuf,
                "real": t_real, "shuf": t_shuf, "rand": t_rand,
            }

        print(f"\n[3/3] === Protocol [{args.dataset}/{pname}] Strict pi^1 Causal Audit ===", flush=True)
        res = {}

        def _reg(name, fn):
            m, _ = eval_score_dict(bench, cat_packs, fn, mask_ref)
            res[name] = m
            print(f"  {name:52s} | {m}", flush=True)

        base_sp = lambda p: p["C"] + p["gam"] * p["ann4"] * p["dino_zca"]
        _reg("00_pure_clip_C", lambda p: p["C"])
        _reg("01_v31_official_wperp", lambda p: p["C"] + p["gam"] * p["ann4"] * p["p_wperp"])
        _reg("02_cls_zca_only", base_sp)

        # ---- Audit 1: pi^1 * exec_dot (a=0.25, 0.35) vs ALL 8 counterfactuals + algebraic decomposition ----
        print("\n--- Audit 1: pi^1 * exec_dot (Algebraic Decomposition & 8 Controls) ---", flush=True)
        for ae in (0.25, 0.35):
            _reg(f"A1_pi1_exec_dot_REAL_a{ae:.2f}", lambda p, a=ae: base_sp(p) + a * p["prox"] * p["real"]["exec_dot"])
            _reg(f"A1_pi1_exec_dot_SHUF_a{ae:.2f}", lambda p, a=ae: base_sp(p) + a * p["prox"] * p["shuf"]["exec_dot"])
            _reg(f"A1_pi1_exec_dot_RAND_a{ae:.2f}", lambda p, a=ae: base_sp(p) + a * p["prox"] * p["rand"]["exec_dot"])
            # Algebraic split of exec_dot = cand_dot (<d_T, g>) + ref_bias (-<d_T, r>):
            _reg(f"A1_SPLIT_ONLY_cand_dot_REAL_a{ae:.2f}", lambda p, a=ae: base_sp(p) + a * p["prox"] * p["real"]["cand_dot"])
            _reg(f"A1_SPLIT_ONLY_cand_dot_SHUF_a{ae:.2f}", lambda p, a=ae: base_sp(p) + a * p["prox"] * p["shuf"]["cand_dot"])
            _reg(f"A1_SPLIT_ONLY_cand_dot_RAND_a{ae:.2f}", lambda p, a=ae: base_sp(p) + a * p["prox"] * p["rand"]["cand_dot"])
            _reg(f"A1_SPLIT_ONLY_ref_bias_a{ae:.2f}", lambda p, a=ae: base_sp(p) + a * p["prox"] * p["real"]["ref_bias"].masked_fill(p["self_m"], 0.0))
            _reg(f"A1_CTRL_CONST_prox_meanDot_a{ae:.2f}", lambda p, a=ae: base_sp(p) + a * p["prox"] * p["real"]["exec_dot"].mean(dim=1, keepdim=True))
            _reg(f"A1_CTRL_CONST_pi_unanchored_a{ae:.2f}", lambda p, a=ae: base_sp(p) + a * p["prox"].mean(dim=1, keepdim=True) * p["real"]["exec_dot"])
            _reg(f"A1_CTRL_INVERT_1m_pi_a{ae:.2f}", lambda p, a=ae: base_sp(p) + a * (1.0 - p["prox"]) * p["real"]["exec_dot"])
            # Row-centered exec_dot (zero query-mean -> ZERO pure prox bias!)
            _reg(
                f"A1_CENTERED_pi1_exec_dot_REAL_a{ae:.2f}",
                lambda p, a=ae: base_sp(p) + a * p["prox"] * (p["real"]["exec_dot"] - p["real"]["exec_dot"].mean(dim=1, keepdim=True)),
            )
            _reg(
                f"A1_CENTERED_pi1_exec_dot_SHUF_a{ae:.2f}",
                lambda p, a=ae: base_sp(p) + a * p["prox"] * (p["shuf"]["exec_dot"] - p["shuf"]["exec_dot"].mean(dim=1, keepdim=True)),
            )

        # ---- Audit 2: pi^1 * exec_sm25 (a=0.10, 0.14) vs ALL controls + zero-mean centered ----
        print("\n--- Audit 2: pi^1 * exec_sm25 (Controls & Zero-Mean Centered) ---", flush=True)
        for ae in (0.10, 0.14):
            _reg(f"A2_pi1_sm25_REAL_a{ae:.2f}", lambda p, a=ae: base_sp(p) + a * p["prox"] * p["real"]["exec_sm25"])
            _reg(f"A2_pi1_sm25_SHUF_a{ae:.2f}", lambda p, a=ae: base_sp(p) + a * p["prox"] * p["shuf"]["exec_sm25"])
            _reg(f"A2_pi1_sm25_RAND_a{ae:.2f}", lambda p, a=ae: base_sp(p) + a * p["prox"] * p["rand"]["exec_sm25"])
            _reg(f"A2_CTRL_CONST_prox_meanSm25_a{ae:.2f}", lambda p, a=ae: base_sp(p) + a * p["prox"] * p["real"]["exec_sm25"].mean(dim=1, keepdim=True))
            _reg(
                f"A2_CENTERED_pi1_sm25_REAL_a{ae:.2f}",
                lambda p, a=ae: base_sp(p) + a * p["prox"] * (p["real"]["exec_sm25"] - p["real"]["exec_sm25"].mean(dim=1, keepdim=True)),
            )
            _reg(
                f"A2_CENTERED_pi1_sm25_SHUF_a{ae:.2f}",
                lambda p, a=ae: base_sp(p) + a * p["prox"] * (p["shuf"]["exec_sm25"] - p["shuf"]["exec_sm25"].mean(dim=1, keepdim=True)),
            )

        # ---- Audit 3: Un-annealed V3.1-style Dual Stop-Gradient `loss_gate` (Train -> Val!) ----
        print("\n--- Audit 3: Train-Only Un-Annealed Dual `loss_gate` (Out-of-Sample Val) ---", flush=True)
        ek_map = {"edot": "exec_dot", "cdot": "cand_dot", "sm25": "exec_sm25"}
        for mname, gd in dual_gates.items():
            net = gd["net"]
            ek = ek_map[gd["edit_kind"]]

            def _make_dual(gn=net, e_key=ek, src_key="real", dino_mode="real"):
                def _fn(p):
                    with torch.inference_mode():
                        out = gn(p["teos"])
                        ap = 0.20 * torch.sigmoid(out[:, 0:1])
                        ae = 0.40 * torch.sigmoid(out[:, 1:2])
                    d_mat = p["dino_zca"] if dino_mode == "real" else p["dino_shuf"]
                    return p["C"] + ap * p["ann4"] * d_mat + ae * p["prox"] * p[src_key][e_key]
                return _fn

            _reg(f"A3_dualGate_{mname}_REAL", _make_dual(src_key="real"))
            _reg(f"A3_dualGate_{mname}_B_SHUF", _make_dual(src_key="shuf"))
            _reg(f"A3_dualGate_{mname}_B_RAND", _make_dual(src_key="rand"))
            _reg(f"A3_dualGate_{mname}_DINO_SHUF", _make_dual(src_key="real", dino_mode="shuf"))

        summary["protocols"][pname] = res

    summary["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    write_json(out_dir / "summary.json", summary)
    print(f"\nAll done in {summary['elapsed_sec']}s -> {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
