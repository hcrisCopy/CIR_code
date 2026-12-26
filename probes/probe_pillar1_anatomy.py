"""Pillar 1 (v4_base) Zero-Training Causal Anatomy, Off-Plane Spectral Shrinkage, and Dual-Partition Law Probe.

Runs strictly on already-trained pure Pillar 1 checkpoints (`cirr-v4-base`, `fiq-v4-base-nodict`,
`shoes-v4-base`) with zero Pillar 2 (no DINOv3, no ZCA, no seesaw) and evaluates under exact
official `metrics.py` protocols.

Covers:
  1. Single-pass internal module knockouts on trained Pillar 1:
       full, no_cvalue, no_cpatch, no_patch_reader, no_xattn, no_add_erase,
       no_gal_saa (raw tgt_global), only_pooled (no q_skip), only_ref_global.
  2. Bidirectional Gibbs / Iterative Sinkhorn Dual-Partition Law:
       1-step Gibbs dual (LSE) at tau=14.0 and tau=model.scale across beta in {0..1},
       plus static offline Entropic OT Sinkhorn dual potentials (T in {1, 2, 5, 20})
       strictly fitted on train query bank (zero val/test leakage).
  3. In-plane vs off-plane spectral shrinkage relative to span(v_ref, text_eos):
       q(lam_perp) = normalize(q_par + lam_perp * q_perp) with and without dual-partition bias.

Example (run from CIR_code/):
  python probes/probe_pillar1_anatomy.py --datasets cirr,fashioniq,shoes --clean
"""

import argparse
import math
import random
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
from eval_v2 import active_protocols, load_v2_checkpoint
from metrics import rank_query, summarize
from runtime import write_json


DEFAULT_RUNS = {
    "cirr": "cirr-v4-base",
    "fashioniq": "fiq-v4-base-nodict",
    "shoes": "shoes-v4-base",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", default="cirr,fashioniq,shoes",
                   help="Comma-separated list from {cirr,fashioniq,shoes}.")
    p.add_argument("--qb-size", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="Limit val queries for quick debug (0 = all).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    p.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    p.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis/pillar1_anatomy"))
    p.add_argument("--clip-path", type=Path,
                   default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    p.add_argument("--clean", action="store_true")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _visual_parts(model, g, p, v):
    """Run DualGrainVisualEncoder components separately for exact single-pass knockouts."""
    vis = model.visual
    b = g.shape[0]
    g_delta = vis.glob_views(vis.glob_norm(g)).view(b, vis.p_glob, vis.dim)
    f_glob = F.normalize(g.unsqueeze(1) + 0.25 * torch.tanh(g_delta), dim=-1)

    p_in = F.normalize(p + 0.25 * torch.tanh(vis.patch_proj(vis.patch_norm(p))), dim=-1)
    f_patch = F.normalize(vis.patch_saa(p_in, valid_mask=None), dim=-1)

    v_in = F.normalize(v + 0.25 * torch.tanh(vis.val_proj(vis.val_norm(v))), dim=-1)
    f_val = F.normalize(vis.val_saa(v_in, valid_mask=None), dim=-1)

    mix = torch.sigmoid(vis.val_mix_logit).to(p.dtype)
    sp_full = F.normalize((1.0 - mix) * p_in + mix * v_in, dim=-1)
    f_full = torch.cat([f_glob, f_patch, f_val], dim=1)
    f_no_val = torch.cat([f_glob, f_patch, torch.zeros_like(f_val)], dim=1)
    f_no_patch = torch.cat([f_glob, torch.zeros_like(f_patch), f_val], dim=1)
    return {
        "f_full": f_full,
        "f_no_val": f_no_val,
        "f_no_patch": f_no_patch,
        "sp_full": sp_full,
        "sp_p_only": p_in,
        "sp_v_only": v_in,
    }


def _compose_query_variant(comp, f_ref, ref_global, spatial_256, patch_mask,
                           f_mod, text_words, text_mask, text_eos,
                           use_xattn=True, use_patch_reader=True, use_add_erase=True,
                           use_q_skip=True):
    """Exact replica of SymmetricComposerV21.compose_query with isolated causal switches."""
    if use_xattn:
        q_in = comp.xattn_q_norm(f_ref)
        kv_in = comp.xattn_kv_norm(text_words)
        ctx, _ = comp.xattn(q_in, kv_in, kv_in, key_padding_mask=~text_mask, need_weights=False)
        f_ref_ctx = F.normalize(f_ref + comp.xattn_drop(ctx), dim=-1)
    else:
        f_ref_ctx = f_ref

    if use_patch_reader:
        f_ref_ctx = comp.patch_reader(f_ref_ctx, f_mod, spatial_256, patch_mask)

    cup = comp._compose_saa(torch.cat([f_ref_ctx, f_mod], dim=1))
    w_r = comp.remain_gate(torch.cat([cup, f_ref_ctx], dim=-1))
    w_m = comp.remain_gate(torch.cat([cup, f_mod], dim=-1))
    if use_add_erase and comp.add_erase:
        teos_exp = text_eos.unsqueeze(1).expand_as(f_mod)
        delta_m = torch.tanh(comp.sign_mod_gate(torch.cat([cup, f_mod, teos_exp], dim=-1)))
        e_r = torch.tanh(comp.erase_ref_gate(torch.cat([cup, f_ref_ctx, teos_exp], dim=-1)))
        f_mod_u = F.normalize(f_mod.float(), dim=-1, eps=1e-6).to(f_ref_ctx.dtype)
        proj = (f_ref_ctx * f_mod_u).sum(dim=-1, keepdim=True) * f_mod_u
        fused_proto = w_r * f_ref_ctx - e_r * proj + (w_m + delta_m) * f_mod
    else:
        fused_proto = w_r * f_ref_ctx + w_m * f_mod

    if comp.free_skips:
        q_skip = 0.80 * torch.sigmoid(comp.q_skip_gate(torch.cat([ref_global, text_eos], dim=-1)))
    else:
        q_skip = 0.15 + 0.70 * torch.sigmoid(comp.q_skip_gate(torch.cat([ref_global, text_eos], dim=-1)))
    pooled = fused_proto.mean(dim=1)
    if comp.norm_proto_pool:
        pooled = F.normalize(pooled.float(), dim=-1, eps=1e-6).to(ref_global.dtype)
    if use_q_skip:
        vec = F.normalize(pooled + q_skip * ref_global, dim=-1)
    else:
        vec = F.normalize(pooled, dim=-1)
    return F.normalize(vec.float(), dim=-1)


@torch.inference_mode()
def encode_gallery_variants(model, store, gallery_dict, image_paths, device, batch_size, num_workers):
    """Single ViT-H pass over unique gallery images yielding full + knockout gallery banks."""
    unique_rows = sorted({store.row_of[n] for names in gallery_dict.values() for n in names})
    row_to_pos = {r: i for i, r in enumerate(unique_rows)}
    ds = OnlineImageRowDataset(store, image_paths, unique_rows)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    buckets = {"full": [], "no_val": [], "no_patch": [], "raw_cls": []}
    for batch in tqdm(loader, desc="Gallery variants", leave=False):
        px = batch["pixel"].to(device, dtype=torch.bfloat16, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            g, p, v = model.clip.encode_images_online(px)
            parts = _visual_parts(model, g, p, v)
            v_full, _ = model.composer.encode_gallery(parts["f_full"], g)
            v_nv, _ = model.composer.encode_gallery(parts["f_no_val"], g)
            v_np, _ = model.composer.encode_gallery(parts["f_no_patch"], g)
        buckets["full"].append(F.normalize(v_full.float(), dim=-1).cpu())
        buckets["no_val"].append(F.normalize(v_nv.float(), dim=-1).cpu())
        buckets["no_patch"].append(F.normalize(v_np.float(), dim=-1).cpu())
        buckets["raw_cls"].append(F.normalize(g.float(), dim=-1).cpu())

    stacked = {k: torch.cat(vs, dim=0) for k, vs in buckets.items()}
    out = {}
    for cat, names in gallery_dict.items():
        cat_rows = [store.row_of[n] for n in names]
        take = torch.tensor([row_to_pos[r] for r in cat_rows], dtype=torch.long)
        out[cat] = {
            "names": names,
            "pos": {n: i for i, n in enumerate(names)},
            "rows": cat_rows,
            "vecs": {k: stacked[k][take] for k in stacked},
        }
    return out


@torch.inference_mode()
def encode_query_variants(model, store, queries, image_paths, device, batch_size, num_workers):
    """Single ViT-H + text pass over queries yielding intact query + all module knockouts."""
    ref_rows = [store.row_of[q.reference] for q in queries]
    ds = OnlineImageRowDataset(store, image_paths, ref_rows)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    keys = [
        "full", "no_val", "no_patch", "no_patch_reader", "no_xattn",
        "no_add_erase", "only_pooled", "ref_global", "v_ref", "text_eos",
    ]
    buckets = {k: [] for k in keys}
    offset = 0
    for batch in tqdm(loader, desc="Query variants", leave=False):
        px = batch["pixel"].to(device, dtype=torch.bfloat16, non_blocking=True)
        bs = px.shape[0]
        caps = [queries[offset + i].caption for i in range(bs)]
        offset += bs
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            g, p, v = model.clip.encode_images_online(px)
            text_words, text_mask, text_eos = model.clip.encode_text(caps, device)
            parts = _visual_parts(model, g, p, v)
            f_mod = model.text_enc(text_eos, text_words, text_mask)
            pmask = torch.ones((bs, p.shape[1]), dtype=torch.bool, device=device)
            comp = model.composer

            q_full = _compose_query_variant(comp, parts["f_full"], g, parts["sp_full"], pmask,
                                            f_mod, text_words, text_mask, text_eos)
            q_nv = _compose_query_variant(comp, parts["f_no_val"], g, parts["sp_p_only"], pmask,
                                          f_mod, text_words, text_mask, text_eos)
            q_np = _compose_query_variant(comp, parts["f_no_patch"], g, parts["sp_v_only"], pmask,
                                          f_mod, text_words, text_mask, text_eos)
            q_npr = _compose_query_variant(comp, parts["f_full"], g, parts["sp_full"], pmask,
                                           f_mod, text_words, text_mask, text_eos, use_patch_reader=False)
            q_nx = _compose_query_variant(comp, parts["f_full"], g, parts["sp_full"], pmask,
                                          f_mod, text_words, text_mask, text_eos, use_xattn=False)
            q_nae = _compose_query_variant(comp, parts["f_full"], g, parts["sp_full"], pmask,
                                           f_mod, text_words, text_mask, text_eos, use_add_erase=False)
            q_op = _compose_query_variant(comp, parts["f_full"], g, parts["sp_full"], pmask,
                                          f_mod, text_words, text_mask, text_eos, use_q_skip=False)
            v_ref, _ = comp.encode_gallery(parts["f_full"], g)

        buckets["full"].append(q_full.cpu())
        buckets["no_val"].append(q_nv.cpu())
        buckets["no_patch"].append(q_np.cpu())
        buckets["no_patch_reader"].append(q_npr.cpu())
        buckets["no_xattn"].append(q_nx.cpu())
        buckets["no_add_erase"].append(q_nae.cpu())
        buckets["only_pooled"].append(q_op.cpu())
        buckets["ref_global"].append(F.normalize(g.float(), dim=-1).cpu())
        buckets["v_ref"].append(F.normalize(v_ref.float(), dim=-1).cpu())
        buckets["text_eos"].append(F.normalize(text_eos.float(), dim=-1).cpu())

    return {k: torch.cat(vs, dim=0) for k, vs in buckets.items()}, ref_rows


def project_in_out_plane(q_vec, v_anchor, text_eos):
    """Decompose q_vec into q_par in span(v_anchor, text_eos) and orthogonal residual q_perp."""
    q = F.normalize(q_vec.float(), dim=-1)
    u1 = F.normalize(v_anchor.float(), dim=-1)
    t_perp = text_eos.float() - (text_eos.float() * u1).sum(dim=-1, keepdim=True) * u1
    u2 = F.normalize(t_perp, dim=-1, eps=1e-6)
    c1 = (q * u1).sum(dim=-1, keepdim=True)
    c2 = (q * u2).sum(dim=-1, keepdim=True)
    q_par = c1 * u1 + c2 * u2
    q_perp = q - q_par
    return q_par, q_perp


def compute_sinkhorn_potentials(bank_q, gal_vec, tau, iters_list=(1, 2, 5, 20), device="cuda"):
    """Compute exact log-domain Entropic OT / Sinkhorn column dual potentials b_j^{(T)} on static bank.

    For T=1 (starting from a^{(0)}=0), b_j^{(1)} = (1/tau) * (logsumexp_i(tau * S_ij) - log N_b),
    which is IDENTICAL to the 1-step bidirectional Gibbs dual potential (static QB-Norm LSE).
    """
    b_q = bank_q.float().to(device)
    g_v = gal_vec.float().to(device)
    n_b, m_g = b_q.shape[0], g_v.shape[0]
    sim = b_q @ g_v.t()  # [N_b, M_g]
    tau_f = float(tau)
    log_n = math.log(n_b)
    log_m = math.log(m_g)

    max_t = max(iters_list)
    want = set(iters_list)
    out = {}

    a = torch.zeros(n_b, dtype=torch.float32, device=device)
    b = torch.zeros(m_g, dtype=torch.float32, device=device)
    for t in range(1, max_t + 1):
        # Column update: b_j = (1/tau) * log( (1/N) sum_i exp(tau * (S_ij - a_i)) )
        b = (torch.logsumexp(tau_f * (sim - a.unsqueeze(1)), dim=0) - log_n) / tau_f
        if t in want:
            out[t] = b.detach().cpu()
        if t < max_t:
            # Row update: a_i = (1/tau) * log( (1/M) sum_j exp(tau * (S_ij - b_j)) )
            a = (torch.logsumexp(tau_f * (sim - b.unsqueeze(0)), dim=1) - log_m) / tau_f
    return out


def eval_embeddings(bench, q_vecs, gal_union, gal_key, proto_list, bias_by_cat=None, beta=0.0, device="cuda"):
    """Evaluate query/gallery embedding matrices under exact official metrics.py protocols."""
    results = {}
    for pname, mask_ref in proto_list:
        g_dict = (
            bench.index_galleries
            if (bench.dataset == "fashioniq" and pname == "standard")
            else bench.galleries
        )
        records = []
        for cat in dict.fromkeys(q.category for q in bench.queries):
            q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
            u_entry = gal_union[cat]
            names = g_dict[cat]
            if names is u_entry["names"] or len(names) == len(u_entry["names"]):
                g_mat = u_entry["vecs"][gal_key].to(device)
                g_pos = u_entry["pos"]
                b_vec = bias_by_cat[cat].to(device) if (bias_by_cat is not None and beta != 0.0) else None
            else:
                take = torch.tensor([u_entry["pos"][n] for n in names], dtype=torch.long)
                g_mat = u_entry["vecs"][gal_key][take].to(device)
                g_pos = {n: i for i, n in enumerate(names)}
                b_vec = bias_by_cat[cat][take].to(device) if (bias_by_cat is not None and beta != 0.0) else None

            qv = q_vecs[q_idx].to(device)
            scores = qv.float() @ g_mat.float().t()
            if b_vec is not None:
                scores = scores - float(beta) * b_vec.float().unsqueeze(0)
            scores_cpu = scores.cpu()
            for local_i, qi in enumerate(q_idx):
                records.append(rank_query(bench.queries[qi], names, scores_cpu[local_i],
                                          g_pos, mask_reference=mask_ref))
        report = summarize(bench.dataset, records)
        results[pname] = {k: round(float(v), 4) for k, v in report["metrics"].items()}
    return results


def primary_metric(dataset, res):
    if dataset == "cirr":
        return res["cirr"]["mean(R@5,Rs@1)"]
    if dataset == "shoes":
        return res["shoes"]["mean(R@1,R@10,R@50)"]
    return res["standard"]["mean(R@10,R@50)"]


def unmasked_self_stats(bench, q_vecs, gal_union, gal_key, bias_by_cat=None, beta=0.0, device="cuda"):
    """Compute unmasked reference rank-1 and ref-beats-target rate."""
    ref_top1 = 0
    ref_gt_tgt = 0
    valid = 0
    for cat in dict.fromkeys(q.category for q in bench.queries):
        q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
        u_entry = gal_union[cat]
        g_mat = u_entry["vecs"][gal_key].to(device)
        b_vec = bias_by_cat[cat].to(device) if (bias_by_cat is not None and beta != 0.0) else None
        scores = q_vecs[q_idx].to(device).float() @ g_mat.float().t()
        if b_vec is not None:
            scores = scores - float(beta) * b_vec.float().unsqueeze(0)
        top1_idx = scores.argmax(dim=-1).cpu().tolist()
        scores_cpu = scores.cpu()
        pos = u_entry["pos"]
        for local_i, qi in enumerate(q_idx):
            q = bench.queries[qi]
            if q.reference not in pos or q.target not in pos or q.reference == q.target:
                continue
            r_i = pos[q.reference]
            t_i = pos[q.target]
            valid += 1
            if top1_idx[local_i] == r_i:
                ref_top1 += 1
            if float(scores_cpu[local_i, r_i]) > float(scores_cpu[local_i, t_i]):
                ref_gt_tgt += 1
    return {
        "valid": valid,
        "ref_rank1_pct": round(100.0 * ref_top1 / max(1, valid), 2),
        "ref_beats_tgt_pct": round(100.0 * ref_gt_tgt / max(1, valid), 2),
    }


@torch.inference_mode()
def encode_train_query_bank(model, data_root, assets_root, dataset, gal_union,
                            qb_size, batch_size, num_workers, use_dict, device):
    """Sample <= qb_size train queries per gallery category (seed=42) and encode full + plane projections."""
    tr_bench = load_split(data_root, dataset, "train", 0, show_progress=False, combiner_text=use_dict)
    tr_store = V2SplitStore(assets_root, dataset, "train", need_clip_cache=False)
    rng = np.random.default_rng(42)
    pool_idx_by_cat = {}
    chosen_set = set()
    for cat in sorted(gal_union.keys()):
        c_all = [i for i, q in enumerate(tr_bench.queries) if q.category == cat]
        n_c = min(int(qb_size), len(c_all))
        picked = rng.choice(c_all, size=n_c, replace=False).tolist()
        pool_idx_by_cat[cat] = picked
        chosen_set.update(picked)

    unique_idx = sorted(chosen_set)
    pos_map = {orig_i: pos for pos, orig_i in enumerate(unique_idx)}
    sub_queries = [tr_bench.queries[i] for i in unique_idx]
    ref_rows = [tr_store.row_of[q.reference] for q in sub_queries]
    ds = OnlineImageRowDataset(tr_store, tr_bench.image_paths, ref_rows)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    q_list, vr_list, eos_list = [], [], []
    offset = 0
    for batch in tqdm(loader, desc=f"Train bank ({dataset})", leave=False):
        px = batch["pixel"].to(device, dtype=torch.bfloat16, non_blocking=True)
        bs = px.shape[0]
        caps = [sub_queries[offset + i].caption for i in range(bs)]
        offset += bs
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            g, p, v = model.clip.encode_images_online(px)
            text_words, text_mask, text_eos = model.clip.encode_text(caps, device)
            f_ref, _, sp256, pmask = model.visual(g, p, v, return_spatial=True)
            f_mod = model.text_enc(text_eos, text_words, text_mask)
            q_c, _, _ = model.composer.compose_query(f_ref, g, sp256, pmask, f_mod, text_words, text_mask, text_eos)
            v_r, _ = model.composer.encode_gallery(f_ref, g)
        q_list.append(F.normalize(q_c.float(), dim=-1).cpu())
        vr_list.append(F.normalize(v_r.float(), dim=-1).cpu())
        eos_list.append(F.normalize(text_eos.float(), dim=-1).cpu())

    bank_all = {
        "q": torch.cat(q_list, dim=0),
        "v_ref": torch.cat(vr_list, dim=0),
        "text_eos": torch.cat(eos_list, dim=0),
    }
    by_cat = {}
    for cat, orig_list in pool_idx_by_cat.items():
        take = torch.tensor([pos_map[i] for i in orig_list], dtype=torch.long)
        by_cat[cat] = {k: v[take] for k, v in bank_all.items()}
    return by_cat


def run_dataset(dataset, args, device):
    t0 = time.perf_counter()
    run_name = DEFAULT_RUNS[dataset]
    ckpt = args.runs_root / dataset / run_name / "train" / "best.pt"
    model, meta = load_v2_checkpoint(ckpt, args.clip_path, device)
    tau_model = float(model.scale.detach().item())
    use_dict = bool(meta.get("use_dict", True))

    bench = load_split(args.data_root, dataset, "val", args.limit, show_progress=False, combiner_text=use_dict)
    store = V2SplitStore(args.assets_root, dataset, "val", need_clip_cache=False)
    proto_list = active_protocols(dataset, "both")
    union_gal = bench.index_galleries if (dataset == "fashioniq" and bench.index_galleries) else bench.galleries

    gal_union = encode_gallery_variants(
        model, store, union_gal, bench.image_paths, device, args.batch_size, args.num_workers,
    )
    q_vars, _ = encode_query_variants(
        model, store, bench.queries, bench.image_paths, device, args.batch_size, args.num_workers,
    )
    bank_by_cat = encode_train_query_bank(
        model, args.data_root, args.assets_root, dataset, gal_union,
        args.qb_size, args.batch_size, args.num_workers, use_dict, device,
    )

    # 1. Dual-partition potentials on intact full gallery & query bank.
    pot_tau14 = {
        cat: compute_sinkhorn_potentials(bank_by_cat[cat]["q"], gal_union[cat]["vecs"]["full"],
                                         tau=14.0, iters_list=(1, 2, 5, 20), device=device)
        for cat in gal_union
    }
    pot_taumodel = {
        cat: compute_sinkhorn_potentials(bank_by_cat[cat]["q"], gal_union[cat]["vecs"]["full"],
                                         tau=tau_model, iters_list=(1, 2, 5, 20), device=device)
        for cat in gal_union
    }
    lse14 = {cat: pot_tau14[cat][1] for cat in gal_union}

    # 2. Internal causal module knockouts (no QB and with QB beta=0.50).
    ko_specs = [
        ("full", "full", "full"),
        ("ko_cvalue_both", "no_val", "no_val"),
        ("ko_cvalue_q_only", "no_val", "full"),
        ("ko_cpatch_both", "no_patch", "no_patch"),
        ("ko_cpatch_q_only", "no_patch", "full"),
        ("ko_patch_reader", "no_patch_reader", "full"),
        ("ko_xattn", "no_xattn", "full"),
        ("ko_add_erase", "no_add_erase", "full"),
        ("ko_gal_saa_raw_cls", "full", "raw_cls"),
        ("ko_q_skip_only_pooled", "only_pooled", "full"),
        ("text_eos_only", "text_eos", "full"),
        ("ref_global_only", "ref_global", "full"),
    ]
    knockouts = {}
    for name, qk, gk in ko_specs:
        r0 = eval_embeddings(bench, q_vars[qk], gal_union, gk, proto_list, device=device)
        b_map = lse14 if gk == "full" else None
        r50 = (
            eval_embeddings(bench, q_vars[qk], gal_union, gk, proto_list,
                            bias_by_cat=b_map, beta=0.50, device=device)
            if b_map is not None else None
        )
        self0 = unmasked_self_stats(bench, q_vars[qk], gal_union, gk, device=device)
        knockouts[name] = {
            "no_qb": r0,
            "qb_0p50": r50,
            "primary_no_qb": primary_metric(dataset, r0),
            "primary_qb_0p50": primary_metric(dataset, r50) if r50 else None,
            "self_trap_no_qb": self0,
        }

    # 3. Dual-Partition Law sweep: Gibbs 1-step (T=1) & Sinkhorn (T=2,5,20) across beta & tau.
    dual_law = {"tau_14": {}, "tau_model": {}}
    for tag, pots in [("tau_14", pot_tau14), ("tau_model", pot_taumodel)]:
        for t_iter in (1, 2, 5, 20):
            b_cat = {cat: pots[cat][t_iter] for cat in gal_union}
            dual_law[tag][f"sinkhorn_T{t_iter}"] = {}
            for beta in (0.0, 0.25, 0.40, 0.50, 0.60, 0.75, 1.0):
                res = eval_embeddings(bench, q_vars["full"], gal_union, "full", proto_list,
                                      bias_by_cat=b_cat, beta=beta, device=device)
                dual_law[tag][f"sinkhorn_T{t_iter}"][f"beta_{beta:.2f}"] = {
                    "primary": primary_metric(dataset, res),
                    "metrics": res,
                }

    # 4. In-plane vs off-plane spectral shrinkage on span(v_ref, text_eos) & span(ref_global, text_eos).
    plane_sweep = {}
    for anchor_name in ("v_ref", "ref_global"):
        q_par, q_perp = project_in_out_plane(q_vars["full"], q_vars[anchor_name], q_vars["text_eos"])
        plane_sweep[anchor_name] = {
            "mean_norm_q_par": round(float(q_par.norm(dim=-1).mean().item()), 4),
            "mean_norm_q_perp": round(float(q_perp.norm(dim=-1).mean().item()), 4),
            "sweep": {},
        }
        # Precompute matched train-bank projections when anchor == v_ref for consistent dual potential.
        for lam in (0.0, 0.25, 0.50, 0.75, 1.0, 1.25):
            q_shrunk = F.normalize(q_par + float(lam) * q_perp, dim=-1)
            r0 = eval_embeddings(bench, q_shrunk, gal_union, "full", proto_list, device=device)
            r50_orig = eval_embeddings(bench, q_shrunk, gal_union, "full", proto_list,
                                       bias_by_cat=lse14, beta=0.50, device=device)
            r50_matched = None
            if anchor_name == "v_ref":
                matched_lse = {}
                for cat in gal_union:
                    bp, bo = project_in_out_plane(bank_by_cat[cat]["q"],
                                                  bank_by_cat[cat]["v_ref"],
                                                  bank_by_cat[cat]["text_eos"])
                    b_shrunk = F.normalize(bp + float(lam) * bo, dim=-1)
                    matched_lse[cat] = compute_sinkhorn_potentials(
                        b_shrunk, gal_union[cat]["vecs"]["full"], tau=14.0, iters_list=(1,), device=device
                    )[1]
                r50_matched = eval_embeddings(bench, q_shrunk, gal_union, "full", proto_list,
                                              bias_by_cat=matched_lse, beta=0.50, device=device)
            plane_sweep[anchor_name]["sweep"][f"lam_{lam:.2f}"] = {
                "no_qb": r0,
                "qb_orig_0p50": r50_orig,
                "qb_matched_0p50": r50_matched,
                "primary_no_qb": primary_metric(dataset, r0),
                "primary_qb_orig": primary_metric(dataset, r50_orig),
                "primary_qb_matched": primary_metric(dataset, r50_matched) if r50_matched else None,
            }

    return {
        "dataset": dataset,
        "run": run_name,
        "epoch": meta.get("epoch"),
        "tau_model": round(tau_model, 4),
        "use_dict": use_dict,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "knockouts": knockouts,
        "dual_law": dual_law,
        "plane_sweep": plane_sweep,
    }


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.clean and args.output_root.exists():
        shutil.rmtree(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    summary = {}
    for ds in datasets:
        print(f"\n================ {ds.upper()} ({DEFAULT_RUNS[ds]}) ================", flush=True)
        res = run_dataset(ds, args, device)
        summary[ds] = res
        write_json(args.output_root / f"{ds}.json", res)

        print(f"tau_model={res['tau_model']} | elapsed={res['elapsed_sec']}s", flush=True)
        print("  [Knockouts (no_qb / qb=0.50 / self_top1%)]:", flush=True)
        base0 = res["knockouts"]["full"]["primary_no_qb"]
        base50 = res["knockouts"]["full"]["primary_qb_0p50"]
        for k, v in res["knockouts"].items():
            d0 = v["primary_no_qb"] - base0
            s50 = f"{v['primary_qb_0p50']:.2f} ({v['primary_qb_0p50'] - base50:+.2f})" if v["primary_qb_0p50"] is not None else "   —"
            print(f"    {k:24s}: {v['primary_no_qb']:6.2f} ({d0:+6.2f}) | QB={s50:>15s} | ref#1={v['self_trap_no_qb']['ref_rank1_pct']:5.2f}%", flush=True)

        print("  [Dual-Partition Law (tau=14.0 vs tau=model)]:", flush=True)
        for tag in ("tau_14", "tau_model"):
            for t_key in ("sinkhorn_T1", "sinkhorn_T2", "sinkhorn_T5", "sinkhorn_T20"):
                row = " ".join(
                    f"b{b}={res['dual_law'][tag][t_key][f'beta_{b:.2f}']['primary']:.2f}"
                    for b in (0.0, 0.25, 0.50, 0.75, 1.0)
                )
                print(f"    {tag:9s} {t_key:12s}: {row}", flush=True)

        print("  [Plane Shrinkage span(v_ref, eos) (no_qb / qb_matched)]:", flush=True)
        ps = res["plane_sweep"]["v_ref"]
        print(f"    ||q_par||={ps['mean_norm_q_par']:.4f}, ||q_perp||={ps['mean_norm_q_perp']:.4f}", flush=True)
        for lam in (0.0, 0.25, 0.50, 0.75, 1.0, 1.25):
            v = ps["sweep"][f"lam_{lam:.2f}"]
            print(f"    lam={lam:.2f}: no_qb={v['primary_no_qb']:.2f} | qb_orig={v['primary_qb_orig']:.2f} | qb_match={v['primary_qb_matched']:.2f}", flush=True)

    write_json(args.output_root / "summary.json", summary)
    print(f"\nSaved full Pillar 1 anatomy to {args.output_root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
