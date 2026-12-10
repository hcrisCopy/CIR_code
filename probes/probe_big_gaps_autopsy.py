"""Big-Gaps Autopsy & High-Leverage Zero-Training Retrieval Boosters (CIRR + FashionIQ).

Steps back from micro-tweaks to diagnose WHERE V2.2 is actually losing its remaining 32%/45%
errors, and simultaneously tests five classic cross-domain retrieval heavyweights (all strictly
single-query independent, zero test-batch leakage, 100% identical hyperparameters across domains):

  Part 1 — High-Leverage Zero-Training Retrieval Tests:
    * QB-Norm / CSLS (CVPR'22): Off-line Hubness background score estimated strictly from
      N_bank=2048 random `train` queries (seed=42) -> removes "universal hub" false positives.
    * Gallery-CSLS: Pure static gallery k-NN density penalty in CLIP & frozen DINOv3 spaces.
    * Gallery Manifold Diffusion: Single-query propagation over static CLIP / DINOv3 / Dual k-NN
      gallery graphs (s_diff = (1-alpha)*s_0 + alpha*(s_0 P_G^T)).
    * Single-Query Alpha-QE: Mild per-query expansion using the query's own top-k gallery hits.
    * 12-Slot Prototype Late-Interaction (ColBERT MaxSim): Evaluates existing `fused_proto` &
      `tgt_proto` [12, 1024] directly before `.mean(dim=1)` collapse!

  Part 2 — Structural Failure Autopsy (to guide major architectural upgrades):
    * Prototype Collapse Audit: Mean off-diagonal cosine & effective rank of the 12 slots.
    * Hubness Pollution Audit: Mean train-QB hubness of top-ranked false positives vs true targets.
    * Semantic Slice Breakdown: Deictic reference / Spatial relation / Counting / Negation /
      Long multi-constraint / Graphic-OCR slices on CIRR & FashionIQ.

Outputs strictly to `../CIR_data/analysis/probe_big_gaps_autopsy/<dataset>/<run>_<ckpt>/`.

Examples (run from CIR_code/):
  python probes/probe_big_gaps_autopsy.py --dataset cirr --run cirr-v22-final --clean
  python probes/probe_big_gaps_autopsy.py --dataset fashioniq --run fiq-v22-final --clean
"""

import argparse
import json
import math
import re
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
from eval_v2 import active_protocols, load_v2_checkpoint
from metrics import rank_query, summarize
from model_v2 import orthogonal_complement_cosine
from runtime import write_json
from spec import CLIP_DIM


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--ckpt", default="best.pt")
    parser.add_argument("--qb-size", type=int, default=2048, help="Number of train queries for offline QB-Norm bank.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis/probe_big_gaps_autopsy"))
    parser.add_argument("--clip-path", type=Path, default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prototype_collapse_stats(protos_cpu):
    """Measure mean pairwise off-diagonal cosine and Shannon effective rank across the 12 slots."""
    # protos_cpu: [N, U, D]
    sub = protos_cpu[: min(1024, len(protos_cpu))].float()
    u = F.normalize(sub, dim=-1)  # [N, U, D]
    gram = torch.bmm(u, u.transpose(1, 2))  # [N, U, U]
    k = u.shape[1]
    eye = torch.eye(k, dtype=torch.bool).unsqueeze(0)
    off_diag = gram.masked_select(~eye).mean().item()
    # Effective rank per sample via eigenvalues of U x U Gram matrix (max = U = 12).
    evals = torch.linalg.eigvalsh(gram).clamp_min(1e-12)
    p = evals / evals.sum(dim=-1, keepdim=True)
    ent = -(p * p.log()).sum(dim=-1)
    eff_rank = ent.exp().mean().item()
    return {
        "num_slots": int(k),
        "mean_off_diag_cos": round(float(off_diag), 4),
        "effective_rank": round(float(eff_rank), 2),
    }


@torch.inference_mode()
def encode_queries_with_protos(model, store, queries, device, batch_size=256, num_workers=4, image_paths=None, desc="queries"):
    """Encode queries returning q_c, fused_proto [Nq, 12, D], gamma, and ref_rows."""
    ref_rows = [store.row_of[q.reference] for q in queries]
    online = bool(getattr(model, "online_vision", False))
    ds = OnlineImageRowDataset(store, image_paths, ref_rows) if online else ImageRowDataset(store, ref_rows)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    q_list, proto_list, gam_list = [], [], []
    offset = 0
    for batch in tqdm(loader, desc=f"Encoding {desc}", leave=False):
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
            f_mod = model.text_enc(teos, tw, tm)
            q_c, fused_proto, _ = model.composer.compose_query(f_ref, g, sp256, pmask, f_mod, tw, tm, teos)
            gam = model.hub_scorer.gamma(teos) if model.hub_scorer is not None else torch.zeros((bs, 1), device=device)
        q_list.append(F.normalize(q_c.float(), dim=-1).cpu())
        proto_list.append(F.normalize(fused_proto.float(), dim=-1).half().cpu())
        gam_list.append(gam.float().cpu())
    return {
        "q_c": torch.cat(q_list, dim=0),
        "proto": torch.cat(proto_list, dim=0),
        "gamma": torch.cat(gam_list, dim=0),
        "ref_rows": ref_rows,
    }


@torch.inference_mode()
def encode_gallery_with_protos(model, store, gallery_dict, device, batch_size=256, num_workers=4, image_paths=None):
    """Encode unique gallery images returning static single-vector v_c AND 12-slot tgt_proto."""
    unique_rows = sorted({store.row_of[name] for names in gallery_dict.values() for name in names})
    row_to_pos = {r: i for i, r in enumerate(unique_rows)}
    online = bool(getattr(model, "online_vision", False))
    ds = OnlineImageRowDataset(store, image_paths, unique_rows) if online else ImageRowDataset(store, unique_rows)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    vecs, protos = [], []
    for batch in tqdm(loader, desc="Encoding gallery+protos", leave=False):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if online:
                px = batch["pixel"].to(device, dtype=torch.bfloat16, non_blocking=True)
                emb, slot = model.encode_gallery_batch(pixel_values=px)
            else:
                g = batch["global"].to(device, dtype=torch.bfloat16, non_blocking=True)
                p = batch["patch"].to(device, dtype=torch.bfloat16, non_blocking=True)
                v = batch["value"].to(device, dtype=torch.bfloat16, non_blocking=True)
                emb, slot = model.encode_gallery_batch(g, p, v)
        vecs.append(F.normalize(emb.float(), dim=-1).cpu())
        protos.append(F.normalize(slot.float(), dim=-1).half().cpu())

    all_vecs = torch.cat(vecs, dim=0)
    all_protos = torch.cat(protos, dim=0)
    cache = {}
    for cat, names in gallery_dict.items():
        cat_rows = [store.row_of[n] for n in names]
        take = torch.tensor([row_to_pos[r] for r in cat_rows], dtype=torch.long)
        cache[cat] = {
            "names": names,
            "pos": {n: i for i, n in enumerate(names)},
            "rows": cat_rows,
            "vec": all_vecs[take].to(device),
            "proto": all_protos[take],  # keep on CPU in fp16 to save VRAM, stream in chunks
        }
    return cache, all_protos


def eval_scores(bench, cat_data, score_fn, mask_ref):
    records = []
    for cat, d in cat_data.items():
        scores = score_fn(cat, d).cpu()
        for li, qi in enumerate(d["q_idx"]):
            records.append(rank_query(bench.queries[qi], d["names"], scores[li], d["g_pos"], mask_reference=mask_ref))
    rep = summarize(bench.dataset, records)
    return {k: round(float(v), 2) for k, v in rep["metrics"].items()}, records


def build_knn_transition(feats_md, k=10, temp=0.1):
    """Build row-stochastic top-k gallery transition matrix P_G [M, M] (excluding self-loop)."""
    f = F.normalize(feats_md.float(), dim=-1)
    sim = f @ f.t()
    m = sim.shape[0]
    sim.fill_diagonal_(float("-inf"))
    k_eff = min(k, m - 1)
    vals, idx = torch.topk(sim, k_eff, dim=-1)
    weights = torch.softmax(vals / temp, dim=-1)
    # Return sparse-friendly (idx, weights) to keep memory and compute ultra-fast.
    return idx, weights


def apply_manifold_propagation(scores_bm, knn_idx, knn_w, alpha=0.15):
    """Single-query propagation: s_new[q, j] = (1-alpha)*s[q, j] + alpha * sum_{u in N(j)} w_{j,u} s[q, u]."""
    # knn_idx: [M, k], knn_w: [M, k] -> gather along candidate dim in chunks to stay VRAM-light.
    bq, m = scores_bm.shape
    neigh_s = torch.empty_like(scores_bm)
    chunk = 512
    for s in range(0, bq, chunk):
        e = min(s + chunk, bq)
        # scores_bm[s:e]: [c, M] -> [c, M, k]
        gathered = scores_bm[s:e][:, knn_idx]
        neigh_s[s:e] = (gathered * knn_w.unsqueeze(0)).sum(dim=-1)
    return (1.0 - alpha) * scores_bm + alpha * neigh_s


def apply_alpha_qe(q_vec, g_vec, s_base, self_mask, mask_ref, k=5, gamma_pow=3.0, eta=0.25):
    """Single-query Alpha Query Expansion using ONLY the query's own top-k gallery hits."""
    s_m = s_base.masked_fill(self_mask, float("-inf")) if mask_ref else s_base
    k_eff = min(k, s_m.shape[1])
    topv, topi = torch.topk(s_m, k_eff, dim=-1)  # [Bq, k]
    w = topv.clamp_min(0.0).pow(gamma_pow)
    w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    # Gather top-k gallery vectors -> [Bq, k, D]
    top_g = g_vec[topi]
    exp_v = torch.einsum("bk,bkd->bd", w, top_g)
    q_exp = F.normalize(q_vec + eta * exp_v, dim=-1)
    return q_exp @ g_vec.t()


@torch.inference_mode()
def compute_proto_maxsim_topm(q_proto_cpu, g_proto_cpu, s_base, self_mask, mask_ref, device, topm=100):
    """Compute 12-slot ColBERT MaxSim on top-M candidates: mean_u max_m <p_q^u, p_g^m>."""
    s_m = s_base.masked_fill(self_mask, float("-inf")) if mask_ref else s_base
    m_eff = min(topm, s_m.shape[1])
    topi = torch.topk(s_m, m_eff, dim=-1).indices.cpu()  # [Bq, M_eff]
    bq = q_proto_cpu.shape[0]
    delta_mat = torch.zeros_like(s_base)
    chunk = 64
    for s in range(0, bq, chunk):
        e = min(s + chunk, bq)
        qp = q_proto_cpu[s:e].to(device=device, dtype=torch.float16)  # [c, 12, D]
        ci = topi[s:e]                                                # [c, M_eff]
        gp = g_proto_cpu[ci].to(device=device, dtype=torch.float16)   # [c, M_eff, 12, D]
        # [c, M_eff, 12_q, 12_g]
        sim_u = torch.einsum("cqd,cmgd->cmqg", qp, gp)
        maxsim = sim_u.max(dim=-1).values.mean(dim=-1).float()        # [c, M_eff]
        # Center per-query across top-M so unranked tail stays neutral.
        centered = maxsim - maxsim.mean(dim=-1, keepdim=True)
        row_ids = torch.arange(s, e, device=device).unsqueeze(1).expand(-1, m_eff)
        delta_mat[row_ids, ci.to(device)] = centered
    return delta_mat.masked_fill(self_mask, 0.0)


def slice_failure_autopsy(bench, cat_data, records, qb_bias_by_cat):
    """Break down recall by semantic/structural slices and measure Hubness pollution on errors."""
    # Map query idx -> record
    rec_by_qi = {}
    flat = 0
    for cat, d in cat_data.items():
        for qi in d["q_idx"]:
            rec_by_qi[qi] = records[flat]
            flat += 1

    # 1. Semantic slice breakdown
    slices = {}
    if bench.dataset == "cirr":
        patterns = {
            "deictic_ref": re.compile(r"\b(same|similar|instead|remove|without|replace|keep|change the|different)\b", re.I),
            "spatial_rel": re.compile(r"\b(left|right|top|bottom|front|behind|next to|background|foreground|middle|center|side)\b", re.I),
            "counting": re.compile(r"\b(one|two|three|four|five|single|multiple|more|fewer|only|couple|pair|another|second)\b", re.I),
            "negation_drop": re.compile(r"\b(no|not|without|remove|removed|less|fewer|none|gone|missing)\b", re.I),
        }
        for sname, pat in patterns.items():
            sub_recs = [rec_by_qi[i] for i, q in enumerate(bench.queries) if pat.search(q.caption)]
            if sub_recs:
                m = summarize("cirr", sub_recs)["metrics"]
                slices[sname] = {"n": len(sub_recs), "R@1": round(m["R@1"], 2), "R@5": round(m["R@5"], 2), "Rs@1": round(m["Rs@1"], 2), "Mean": round(m["mean(R@5,Rs@1)"], 2)}
        for sname, cond in [("short_le8w", lambda w: w <= 8), ("mid_9_13w", lambda w: 9 <= w <= 13), ("long_ge14w", lambda w: w >= 14)]:
            sub_recs = [rec_by_qi[i] for i, q in enumerate(bench.queries) if cond(len(q.caption.split()))]
            if sub_recs:
                m = summarize("cirr", sub_recs)["metrics"]
                slices[sname] = {"n": len(sub_recs), "R@1": round(m["R@1"], 2), "R@5": round(m["R@5"], 2), "Rs@1": round(m["Rs@1"], 2), "Mean": round(m["mean(R@5,Rs@1)"], 2)}
    else:
        patterns = {
            "ocr_graphic_pattern": re.compile(r"\b(logo|text|word|words|letter|letters|graphic|print|printed|stripe|striped|floral|plaid|pattern|writing|say|saying)\b", re.I),
            "fit_cut_part": re.compile(r"\b(sleeve|sleeves|sleeveless|neck|neckline|collar|strap|straps|hem|length|shorter|longer|tighter|looser|waist|belt|button|zipper)\b", re.I),
            "color_only_like": re.compile(r"\b(black|white|red|blue|green|yellow|pink|purple|gray|grey|brown|orange|darker|lighter|brighter)\b", re.I),
        }
        for sname, pat in patterns.items():
            sub_recs = [rec_by_qi[i] for i, q in enumerate(bench.queries) if pat.search(q.caption)]
            if sub_recs:
                r10 = 100.0 * sum(r["global_rank"] <= 10 for r in sub_recs) / len(sub_recs)
                r50 = 100.0 * sum(r["global_rank"] <= 50 for r in sub_recs) / len(sub_recs)
                slices[sname] = {"n": len(sub_recs), "R@10": round(r10, 2), "R@50": round(r50, 2), "Mean": round(0.5 * (r10 + r50), 2)}
        for sname, cond in [("short_le10w", lambda w: w <= 10), ("mid_11_16w", lambda w: 11 <= w <= 16), ("long_ge17w", lambda w: w >= 17)]:
            sub_recs = [rec_by_qi[i] for i, q in enumerate(bench.queries) if cond(len(q.caption.split()))]
            if sub_recs:
                r10 = 100.0 * sum(r["global_rank"] <= 10 for r in sub_recs) / len(sub_recs)
                r50 = 100.0 * sum(r["global_rank"] <= 50 for r in sub_recs) / len(sub_recs)
                slices[sname] = {"n": len(sub_recs), "R@10": round(r10, 2), "R@50": round(r50, 2), "Mean": round(0.5 * (r10 + r50), 2)}

    # 2. Hubness pollution audit on missed queries
    fp_hubs, tgt_hubs = [], []
    for cat, d in cat_data.items():
        qb = qb_bias_by_cat[cat].cpu().numpy()
        qb_std = max(float(qb.std()), 1e-6)
        qb_z = (qb - float(qb.mean())) / qb_std
        for qi in d["q_idx"]:
            rec = rec_by_qi[qi]
            q = bench.queries[qi]
            if q.target not in d["g_pos"]:
                continue
            t_pos = d["g_pos"][q.target]
            top1_name = rec["global_top1"]
            if top1_name != q.target and top1_name in d["g_pos"]:
                fp_pos = d["g_pos"][top1_name]
                fp_hubs.append(float(qb_z[fp_pos]))
                tgt_hubs.append(float(qb_z[t_pos]))

    hub_audit = {
        "num_top1_errors": len(fp_hubs),
        "false_pos_top1_hub_z_mean": round(float(np.mean(fp_hubs)), 4) if fp_hubs else 0.0,
        "true_target_hub_z_mean": round(float(np.mean(tgt_hubs)), 4) if tgt_hubs else 0.0,
        "hub_gap_z": round(float(np.mean(fp_hubs) - np.mean(tgt_hubs)), 4) if fp_hubs else 0.0,
    }
    return slices, hub_audit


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

    print(f"=== Big-Gaps Autopsy & Retrieval Heavyweights | {args.dataset} | {args.run} ===", flush=True)
    tr_bench = load_split(args.data_root, args.dataset, "train", 0, show_progress=False, combiner_training=True)
    va_bench = load_split(args.data_root, args.dataset, "val", 0, show_progress=False, combiner_training=True)
    model, meta = load_v2_checkpoint(ckpt_path, args.clip_path, device)
    model.eval()
    online = bool(getattr(model, "online_vision", False))

    tr_store = V2SplitStore(
        args.assets_root, args.dataset, "train",
        need_clip_cache=not online, need_dino_cls=True, need_hub=True, basis="static",
    )
    va_store = V2SplitStore(
        args.assets_root, args.dataset, "val",
        need_clip_cache=not online, need_dino_cls=True, need_hub=True, basis="static",
    )

    # 1. Sample N_bank random train queries strictly from train split (zero val leakage).
    rng = np.random.default_rng(args.seed)
    n_bank = min(args.qb_size, len(tr_bench.queries))
    bank_idx = rng.choice(len(tr_bench.queries), size=n_bank, replace=False).tolist()
    bank_queries = [tr_bench.queries[i] for i in bank_idx]

    print(f"1/3 Encoding offline train Query Bank (N={n_bank}) + val queries & gallery+protos ...", flush=True)
    bank_pack = encode_queries_with_protos(
        model, tr_store, bank_queries, device, args.batch_size, args.num_workers, tr_bench.image_paths, desc=f"train QB ({n_bank})"
    )
    q_pack = encode_queries_with_protos(
        model, va_store, va_bench.queries, device, args.batch_size, args.num_workers, va_bench.image_paths, desc="val queries"
    )
    union_gal = va_bench.index_galleries if (va_bench.dataset == "fashioniq" and va_bench.index_galleries) else va_bench.galleries
    gal_union, all_gal_protos = encode_gallery_with_protos(
        model, va_store, union_gal, device, args.batch_size, args.num_workers, va_bench.image_paths
    )

    # Audit 12-slot prototype collapse immediately!
    proto_audit = {
        "query_fused_proto": prototype_collapse_stats(q_pack["proto"]),
        "gallery_tgt_proto": prototype_collapse_stats(all_gal_protos),
    }
    print(f"  [Audit A] 12-Slot Prototype Collapse: {json.dumps(proto_audit)}", flush=True)

    bank_q = bank_pack["q_c"].to(device)  # [N_bank, 1024]
    va_dino_all = va_store.dino_cls.to(device)

    results = {
        "dataset": args.dataset,
        "run": args.run,
        "ckpt": args.ckpt,
        "qb_size": n_bank,
        "prototype_collapse_audit": proto_audit,
        "protocols": {},
    }

    for pname, mask_ref in active_protocols(va_bench.dataset, "both"):
        print(f"\n--- Protocol: {pname} (mask_ref={mask_ref}) ---", flush=True)
        g_dict = va_bench.index_galleries if (va_bench.dataset == "fashioniq" and pname == "standard") else va_bench.galleries

        cat_data = {}
        qb_bias_by_cat = {}
        for cat, names in g_dict.items():
            q_idx = [i for i, q in enumerate(va_bench.queries) if q.category == cat]
            u_pos = gal_union[cat]["pos"]
            take = torch.tensor([u_pos[n] for n in names], dtype=torch.long)
            g_rows = [va_store.row_of[n] for n in names]
            r_rows = [q_pack["ref_rows"][i] for i in q_idx]

            q_vec = q_pack["q_c"][q_idx].to(device)
            g_vec = gal_union[cat]["vec"][take.to(device)]
            g_proto = gal_union[cat]["proto"][take]
            gam = q_pack["gamma"][q_idx].to(device)

            s_clip = q_vec @ g_vec.t()
            self_mask = torch.as_tensor(r_rows, device=device).unsqueeze(1) == torch.as_tensor(g_rows, device=device).unsqueeze(0)
            s_pperp = orthogonal_complement_cosine(
                va_store.hub_slice(r_rows, device), va_store.hub_slice(g_rows, device)
            ).masked_fill(self_mask, 0.0)
            s_base = s_clip + gam * s_pperp

            # Train Query-Bank Hubness statistics for each gallery item j (100% single-query independent!)
            sim_bg = bank_q @ g_vec.t()  # [N_bank, M]
            qb_lse_t14 = (torch.logsumexp(sim_bg * 14.0, dim=0) - math.log(n_bank)) / 14.0  # [M]
            qb_lse_t20 = (torch.logsumexp(sim_bg * 20.0, dim=0) - math.log(n_bank)) / 20.0  # [M]
            qb_top20_mean = torch.topk(sim_bg, min(20, n_bank), dim=0).values.mean(dim=0)   # [M]
            qb_bias_by_cat[cat] = qb_lse_t14

            # Static Gallery k-NN density (CSLS) & Transition Graphs in CLIP and frozen DINOv3 spaces
            clip_knn_idx, clip_knn_w = build_knn_transition(g_vec, k=10, temp=0.1)
            dino_g = va_dino_all[g_rows]
            dino_knn_idx, dino_knn_w = build_knn_transition(dino_g, k=10, temp=0.1)

            g_sim_clip = g_vec @ g_vec.t()
            g_sim_clip.fill_diagonal_(float("-inf"))
            gal_csls_clip = torch.topk(g_sim_clip, min(20, g_vec.shape[0] - 1), dim=-1).values.mean(dim=-1)

            g_sim_dino = dino_g @ dino_g.t()
            g_sim_dino.fill_diagonal_(float("-inf"))
            gal_csls_dino = torch.topk(g_sim_dino, min(20, dino_g.shape[0] - 1), dim=-1).values.mean(dim=-1)

            # 12-slot prototype MaxSim delta on Top-100 candidates
            proto_maxsim = compute_proto_maxsim_topm(
                q_pack["proto"][q_idx], g_proto, s_base, self_mask, mask_ref, device, topm=100,
            )

            cat_data[cat] = {
                "q_idx": q_idx,
                "names": names,
                "g_pos": {n: i for i, n in enumerate(names)},
                "q_vec": q_vec,
                "g_vec": g_vec,
                "s_clip": s_clip,
                "s_base": s_base,
                "self_mask": self_mask,
                "qb_lse_t14": qb_lse_t14,
                "qb_lse_t20": qb_lse_t20,
                "qb_top20": qb_top20_mean,
                "gal_csls_clip": gal_csls_clip,
                "gal_csls_dino": gal_csls_dino,
                "clip_knn": (clip_knn_idx, clip_knn_w),
                "dino_knn": (dino_knn_idx, dino_knn_w),
                "proto_maxsim": proto_maxsim,
            }

        proto_res = {}
        m_clip, _ = eval_scores(va_bench, cat_data, lambda c, d: d["s_clip"], mask_ref)
        m_base, recs_base = eval_scores(va_bench, cat_data, lambda c, d: d["s_base"], mask_ref)
        proto_res["00_clip_only"] = m_clip
        proto_res["01_v22_base"] = m_base

        # Audits B & C on V2.2 baseline
        slices, hub_audit = slice_failure_autopsy(va_bench, cat_data, recs_base, qb_bias_by_cat)
        proto_res["_audit_hubness_pollution"] = hub_audit
        proto_res["_audit_semantic_slices"] = slices

        # ---- Heavyweight 1: Train Query-Bank Hubness Calibration (QB-Norm / CSLS, single-query!) ----
        for b_key in ("qb_lse_t14", "qb_lse_t20", "qb_top20"):
            for beta in (0.15, 0.30, 0.50, 0.70):
                tag = f"W1_{b_key}_b{beta:.2f}"
                proto_res[tag] = eval_scores(
                    va_bench, cat_data,
                    lambda c, d, bk=b_key, bv=beta: d["s_base"] - bv * d[bk].unsqueeze(0),
                    mask_ref,
                )[0]

        # ---- Heavyweight 2: Static Gallery CSLS Density Penalty (CLIP & DINOv3) ----
        for g_key in ("gal_csls_clip", "gal_csls_dino"):
            for beta in (0.15, 0.30, 0.50):
                tag = f"W2_{g_key}_b{beta:.2f}"
                proto_res[tag] = eval_scores(
                    va_bench, cat_data,
                    lambda c, d, gk=g_key, bv=beta: d["s_base"] - bv * d[gk].unsqueeze(0),
                    mask_ref,
                )[0]

        # ---- Heavyweight 3: Single-Query Gallery Manifold Propagation (CLIP / DINOv3 / Dual) ----
        for alpha in (0.08, 0.15, 0.25):
            proto_res[f"W3_diff_clip_a{alpha:.2f}"] = eval_scores(
                va_bench, cat_data,
                lambda c, d, av=alpha: apply_manifold_propagation(d["s_base"], *d["clip_knn"], alpha=av),
                mask_ref,
            )[0]
            proto_res[f"W3_diff_dino_a{alpha:.2f}"] = eval_scores(
                va_bench, cat_data,
                lambda c, d, av=alpha: apply_manifold_propagation(d["s_base"], *d["dino_knn"], alpha=av),
                mask_ref,
            )[0]
            proto_res[f"W3_diff_dual_a{alpha:.2f}"] = eval_scores(
                va_bench, cat_data,
                lambda c, d, av=alpha: 0.5 * apply_manifold_propagation(d["s_base"], *d["clip_knn"], alpha=av)
                + 0.5 * apply_manifold_propagation(d["s_base"], *d["dino_knn"], alpha=av),
                mask_ref,
            )[0]

        # ---- Heavyweight 4: Single-Query Alpha-QE ----
        for k_qe, eta in [(3, 0.15), (5, 0.15), (5, 0.30), (10, 0.25)]:
            proto_res[f"W4_alphaQE_k{k_qe}_e{eta:.2f}"] = eval_scores(
                va_bench, cat_data,
                lambda c, d, kk=k_qe, ee=eta: apply_alpha_qe(
                    d["q_vec"], d["g_vec"], d["s_base"], d["self_mask"], mask_ref, k=kk, eta=ee
                ) + (d["s_base"] - d["s_clip"]),
                mask_ref,
            )[0]

        # ---- Heavyweight 5: 12-Slot Prototype Late-Interaction MaxSim (Zero-Training!) ----
        for lam_m in (0.05, 0.10, 0.20, 0.40):
            proto_res[f"W5_proto12_maxsim_l{lam_m:.2f}"] = eval_scores(
                va_bench, cat_data,
                lambda c, d, lm=lam_m: d["s_base"] + lm * d["proto_maxsim"],
                mask_ref,
            )[0]

        results["protocols"][pname] = proto_res
        print(f"  [Audit C] Hubness Pollution: {json.dumps(hub_audit)}", flush=True)
        print(f"  [Audit B] Semantic Slices:   {json.dumps(slices)}", flush=True)
        print(f"\n=== Heavyweight Summary [{args.dataset} / {pname}] ===", flush=True)
        for k, v in proto_res.items():
            if k.startswith("_"):
                continue
            print(f"  {k:30s} | {json.dumps(v)}", flush=True)

    results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    write_json(out_dir / "summary.json", results)
    print(f"\nDone in {results['elapsed_sec']}s. Saved: {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
