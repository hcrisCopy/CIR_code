"""Zero-Training Synergy Verification: Offline Train QB-Norm + Twin-Aware Annealing.

Verifies whether the two newly discovered zero-training breakthroughs compose additively
with 100% IDENTICAL hyperparameters across CIRR and FashionIQ (zero val leakage, strictly
single-query independent, static gallery index):

  1. Offline Compositional Hubness Calibration (QB-Norm):
     For each gallery item j, precompute its static scalar hubness bias b_j against an
     offline bank of N_bank train-split composed queries:
       - LSE(tau): (logsumexp(tau * B g_j) - log |B|) / tau
       - TopK:     mean of top-K similarities in B g_j
     Compares global train bank vs pool-matched (same-category) train bank, and N_bank=2048 vs 4096.
     At inference time, b_j is a static per-gallery scalar bias: s_cal(q, j) = s(q, j) - beta * b_j.

  2. Twin-Aware Annealing on DINOv3 Preservation Axis:
     Attenuates s_perp^soft on unedited near-clone twins via reference-candidate proximity:
       - pow_k4 / pow_k6: (1 - clamp(v_r^T g_j, 0, 1)^k) * s_perp^soft   (threshold-free)
       - sig_mu0.65:      (1 - sigmoid(10 * (v_r^T g_j - 0.65))) * s_perp^soft

  3. Per-Slice Gain Audit & Net-Win Count:
     Measures exact per-slice deltas (short captions, negation/deletion, deictic, fit/cut, etc.)
     and helped-vs-hurt query counts against the V2.2 baseline.

Outputs strictly to `../CIR_data/analysis/probe_v3_qb_anneal_synergy/<dataset>/<run>_<ckpt>/`.

Examples (run from CIR_code/):
  python probes/probe_v3_qb_anneal_synergy.py --dataset cirr --run cirr-v22-final --clean
  python probes/probe_v3_qb_anneal_synergy.py --dataset fashioniq --run fiq-v22-final --clean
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
from eval_v2 import active_protocols, encode_unique_gallery, load_v2_checkpoint
from metrics import rank_query, summarize
from model_v2 import orthogonal_complement_cosine
from runtime import write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--ckpt", default="best.pt")
    parser.add_argument("--max-bank", type=int, default=4096, help="Max train queries encoded for offline QB bank.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis/probe_v3_qb_anneal_synergy"))
    parser.add_argument("--clip-path", type=Path, default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def encode_queries_full(model, store, queries, device, batch_size=256, num_workers=4, image_paths=None, desc="queries"):
    """Encode queries returning q_c, v_ref (gallery-space ref embedding), gamma, categories, and ref_rows."""
    ref_rows = [store.row_of[q.reference] for q in queries]
    online = bool(getattr(model, "online_vision", False))
    ds = OnlineImageRowDataset(store, image_paths, ref_rows) if online else ImageRowDataset(store, ref_rows)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    q_list, vr_list, gam_list = [], [], []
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
        "categories": [q.category for q in queries],
    }


def compute_hub_biases(bank_q_gpu, g_vec_gpu):
    """Compute static per-gallery hubness bias vectors [M] from an offline query bank [N_b, D]."""
    n_b = bank_q_gpu.shape[0]
    sim = bank_q_gpu @ g_vec_gpu.t()  # [N_b, M]
    lse_t14 = (torch.logsumexp(sim * 14.0, dim=0) - math.log(n_b)) / 14.0
    lse_t20 = (torch.logsumexp(sim * 20.0, dim=0) - math.log(n_b)) / 20.0
    top20 = torch.topk(sim, min(20, n_b), dim=0).values.mean(dim=0)
    top50 = torch.topk(sim, min(50, n_b), dim=0).values.mean(dim=0)
    return {
        "lse_t14": lse_t14,
        "lse_t20": lse_t20,
        "top20": top20,
        "top50": top50,
    }


def eval_with_records(bench, cat_data, score_fn, mask_ref):
    records = []
    for cat, d in cat_data.items():
        scores = score_fn(cat, d).cpu()
        for li, qi in enumerate(d["q_idx"]):
            records.append(rank_query(bench.queries[qi], d["names"], scores[li], d["g_pos"], mask_reference=mask_ref))
    rep = summarize(bench.dataset, records)
    return {k: round(float(v), 2) for k, v in rep["metrics"].items()}, records


def compute_slice_metrics(bench, cat_data, records):
    """Compute semantic & length slice metrics matching probe_big_gaps_autopsy.py."""
    rec_by_qi = {}
    flat = 0
    for cat, d in cat_data.items():
        for qi in d["q_idx"]:
            rec_by_qi[qi] = records[flat]
            flat += 1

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
                slices[sname] = {
                    "n": len(sub_recs),
                    "R@1": round(m["R@1"], 2),
                    "R@5": round(m["R@5"], 2),
                    "Rs@1": round(m["Rs@1"], 2),
                    "Mean": round(m["mean(R@5,Rs@1)"], 2),
                }
        for sname, cond in [("short_le8w", lambda w: w <= 8), ("mid_9_13w", lambda w: 9 <= w <= 13), ("long_ge14w", lambda w: w >= 14)]:
            sub_recs = [rec_by_qi[i] for i, q in enumerate(bench.queries) if cond(len(q.caption.split()))]
            if sub_recs:
                m = summarize("cirr", sub_recs)["metrics"]
                slices[sname] = {
                    "n": len(sub_recs),
                    "R@1": round(m["R@1"], 2),
                    "R@5": round(m["R@5"], 2),
                    "Rs@1": round(m["Rs@1"], 2),
                    "Mean": round(m["mean(R@5,Rs@1)"], 2),
                }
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
    return slices


def net_win_stats(dataset, recs_base, recs_new):
    """Count helped vs hurt queries on primary metrics."""
    if dataset == "cirr":
        specs = [("R@1", lambda r: r["global_rank"] <= 1), ("R@5", lambda r: r["global_rank"] <= 5), ("Rs@1", lambda r: r["subset_rank"] == 1)]
    else:
        specs = [("R@10", lambda r: r["global_rank"] <= 10), ("R@50", lambda r: r["global_rank"] <= 50)]
    out = {}
    for name, fn in specs:
        helped = sum(1 for rb, rn in zip(recs_base, recs_new) if fn(rn) and not fn(rb))
        hurt = sum(1 for rb, rn in zip(recs_base, recs_new) if fn(rb) and not fn(rn))
        out[name] = {"helped": helped, "hurt": hurt, "net": helped - hurt}
    return out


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

    print(f"=== V3 Synergy Probe (QB-Norm + Twin Annealing) | {args.dataset} | {args.run} ===", flush=True)
    tr_bench = load_split(args.data_root, args.dataset, "train", 0, show_progress=False, combiner_training=True)
    va_bench = load_split(args.data_root, args.dataset, "val", 0, show_progress=False, combiner_training=True)
    model, _ = load_v2_checkpoint(ckpt_path, args.clip_path, device)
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

    # Sample train queries uniformly per-category (up to max_bank per category AND global max_bank).
    # On CIRR there is 1 category ("all"); on FashionIQ there are 3 ("dress", "shirt", "toptee").
    rng = np.random.default_rng(args.seed)
    tr_cats = sorted({q.category for q in tr_bench.queries})
    chosen_set = set()

    # Global random bank indices (exact prefix [:2048] and [:4096])
    n_global = min(args.max_bank, len(tr_bench.queries))
    global_idx = rng.choice(len(tr_bench.queries), size=n_global, replace=False).tolist()
    chosen_set.update(global_idx)

    # Pool-matched per-category bank indices (up to 2048 per category)
    pool_idx_by_cat = {}
    for cat in tr_cats:
        c_all = [i for i, q in enumerate(tr_bench.queries) if q.category == cat]
        n_c = min(2048, len(c_all))
        c_pick = rng.choice(c_all, size=n_c, replace=False).tolist()
        pool_idx_by_cat[cat] = c_pick
        chosen_set.update(c_pick)

    unique_tr_idx = sorted(chosen_set)
    tr_pos_map = {orig_i: pos for pos, orig_i in enumerate(unique_tr_idx)}
    tr_sub_queries = [tr_bench.queries[i] for i in unique_tr_idx]

    print(
        f"1/2 Encoding {len(tr_sub_queries)} unique train QB queries + {len(va_bench.queries)} val queries + gallery ...",
        flush=True,
    )
    bank_pack = encode_queries_full(
        model, tr_store, tr_sub_queries, device, args.batch_size, args.num_workers, tr_bench.image_paths, desc="train QB"
    )
    q_pack = encode_queries_full(
        model, va_store, va_bench.queries, device, args.batch_size, args.num_workers, va_bench.image_paths, desc="val queries"
    )
    union_gal = va_bench.index_galleries if (va_bench.dataset == "fashioniq" and va_bench.index_galleries) else va_bench.galleries
    gal_union = encode_unique_gallery(
        model, va_store, union_gal, device, args.batch_size, args.num_workers, show_progress=True, image_paths=va_bench.image_paths
    )

    bank_q_all = bank_pack["q_c"].to(device)
    g2048_pos = torch.tensor([tr_pos_map[i] for i in global_idx[: min(2048, n_global)]], dtype=torch.long, device=device)
    g4096_pos = torch.tensor([tr_pos_map[i] for i in global_idx], dtype=torch.long, device=device)

    results = {
        "dataset": args.dataset,
        "run": args.run,
        "ckpt": args.ckpt,
        "bank_sizes": {
            "global_2048": int(g2048_pos.numel()),
            "global_4096": int(g4096_pos.numel()),
            "pool_per_cat": {c: len(v) for c, v in pool_idx_by_cat.items()},
        },
        "protocols": {},
    }

    for pname, mask_ref in active_protocols(va_bench.dataset, "both"):
        print(f"\n--- Protocol: {pname} (mask_ref={mask_ref}) ---", flush=True)
        g_dict = va_bench.index_galleries if (va_bench.dataset == "fashioniq" and pname == "standard") else va_bench.galleries

        cat_data = {}
        for cat, names in g_dict.items():
            q_idx = [i for i, q in enumerate(va_bench.queries) if q.category == cat]
            u_pos = gal_union[cat]["pos"]
            take = torch.tensor([u_pos[n] for n in names], dtype=torch.long)
            g_rows = [va_store.row_of[n] for n in names]
            r_rows = [q_pack["ref_rows"][i] for i in q_idx]

            q_vec = q_pack["q_c"][q_idx].to(device)
            v_ref = q_pack["v_ref"][q_idx].to(device)
            g_vec = gal_union[cat]["vec"][take.to(device)]
            gam = q_pack["gamma"][q_idx].to(device)

            s_clip = q_vec @ g_vec.t()
            clip_prox = (v_ref @ g_vec.t()).clamp(-1.0, 1.0)
            self_mask = torch.as_tensor(r_rows, device=device).unsqueeze(1) == torch.as_tensor(g_rows, device=device).unsqueeze(0)
            s_pperp = orthogonal_complement_cosine(
                va_store.hub_slice(r_rows, device), va_store.hub_slice(g_rows, device)
            ).masked_fill(self_mask, 0.0)

            # Precompute annealed base matrices
            prox_pos = clip_prox.clamp_min(0.0)
            s_variants = {
                "none": s_clip + gam * s_pperp,
                "pow_k4": s_clip + gam * (1.0 - prox_pos.pow(4)) * s_pperp,
                "pow_k6": s_clip + gam * (1.0 - prox_pos.pow(6)) * s_pperp,
                "sig_mu0.65": s_clip + gam * (1.0 - torch.sigmoid(10.0 * (clip_prox - 0.65))) * s_pperp,
            }

            # Precompute offline QB-Norm static gallery biases for global2048, global4096, and pool2048
            pool_pos = torch.tensor([tr_pos_map[i] for i in pool_idx_by_cat[cat]], dtype=torch.long, device=device)
            biases = {
                "g2048": compute_hub_biases(bank_q_all[g2048_pos], g_vec),
                "g4096": compute_hub_biases(bank_q_all[g4096_pos], g_vec),
                "pool2048": compute_hub_biases(bank_q_all[pool_pos], g_vec),
            }

            cat_data[cat] = {
                "q_idx": q_idx,
                "names": names,
                "g_pos": {n: i for i, n in enumerate(names)},
                "s_clip": s_clip,
                "s_variants": s_variants,
                "biases": biases,
            }

        proto_res = {}
        m_clip, _ = eval_with_records(va_bench, cat_data, lambda c, d: d["s_clip"], mask_ref)
        m_base, recs_base = eval_with_records(va_bench, cat_data, lambda c, d: d["s_variants"]["none"], mask_ref)
        proto_res["00_clip_only"] = m_clip
        proto_res["01_v22_base"] = m_base

        # 1. Annealing alone
        for aname in ("pow_k4", "pow_k6", "sig_mu0.65"):
            m_a, _ = eval_with_records(va_bench, cat_data, lambda c, d, an=aname: d["s_variants"][an], mask_ref)
            proto_res[f"A_anneal_{aname}"] = m_a

        # 2. QB-Norm bank comparison (global 2048 vs 4096 vs pool 2048) on vanilla s_base
        for bsrc in ("g2048", "g4096", "pool2048"):
            for est in ("lse_t14", "lse_t20", "top20", "top50"):
                for beta in (0.40, 0.50, 0.60, 0.70):
                    # Keep grid focused: sweep all betas on pool2048 + g4096, and beta=0.50 on g2048
                    if bsrc == "g2048" and beta != 0.50:
                        continue
                    if bsrc == "g4096" and est in ("lse_t20", "top50"):
                        continue
                    tag = f"B_qb_{bsrc}_{est}_b{beta:.2f}"
                    m_q, _ = eval_with_records(
                        va_bench, cat_data,
                        lambda c, d, bs=bsrc, es=est, bv=beta: d["s_variants"]["none"] - bv * d["biases"][bs][es].unsqueeze(0),
                        mask_ref,
                    )
                    proto_res[tag] = m_q

        # 3. Full Synergy Grid: QB-Norm + Twin-Aware Annealing (100% identical hyperparams across domains!)
        synergy_audits = {}
        base_slices = compute_slice_metrics(va_bench, cat_data, recs_base)
        synergy_audits["_base_slices"] = base_slices

        for bsrc in ("pool2048", "g4096"):
            for est in ("lse_t14", "top20"):
                for beta in (0.45, 0.50, 0.60, 0.70):
                    for aname in ("pow_k4", "pow_k6", "sig_mu0.65"):
                        if bsrc == "g4096" and (beta not in (0.50, 0.60) or aname == "pow_k6"):
                            continue
                        tag = f"S_{bsrc}_{est}_b{beta:.2f}__{aname}"
                        m_s, recs_s = eval_with_records(
                            va_bench, cat_data,
                            lambda c, d, bs=bsrc, es=est, bv=beta, an=aname: d["s_variants"][an] - bv * d["biases"][bs][es].unsqueeze(0),
                            mask_ref,
                        )
                        proto_res[tag] = m_s

                        # Detailed slice + net-win audit on headline candidates
                        if bsrc == "pool2048" and beta == 0.50 and aname in ("pow_k4", "sig_mu0.65"):
                            s_slices = compute_slice_metrics(va_bench, cat_data, recs_s)
                            delta_slices = {}
                            for sl_k, sl_v in s_slices.items():
                                bv_sl = base_slices[sl_k]
                                delta_slices[sl_k] = {
                                    "n": sl_v["n"],
                                    "base_Mean": bv_sl["Mean"],
                                    "new_Mean": sl_v["Mean"],
                                    "delta_Mean": round(sl_v["Mean"] - bv_sl["Mean"], 2),
                                    **(
                                        {"base_Rs@1": bv_sl["Rs@1"], "new_Rs@1": sl_v["Rs@1"], "delta_Rs@1": round(sl_v["Rs@1"] - bv_sl["Rs@1"], 2)}
                                        if va_bench.dataset == "cirr"
                                        else {"base_R@10": bv_sl["R@10"], "new_R@10": sl_v["R@10"], "delta_R@10": round(sl_v["R@10"] - bv_sl["R@10"], 2)}
                                    ),
                                }
                            synergy_audits[tag] = {
                                "metrics": m_s,
                                "net_wins_vs_v22": net_win_stats(va_bench.dataset, recs_base, recs_s),
                                "slice_deltas": delta_slices,
                            }

        results["protocols"][pname] = {"table": proto_res, "audits": synergy_audits}

        print(f"\n=== Synergy Table [{args.dataset} / {pname}] ===", flush=True)
        for k, v in proto_res.items():
            if k.startswith(("00_", "01_", "A_", "B_qb_pool2048_lse_t14", "B_qb_pool2048_top20", "B_qb_g4096", "S_pool2048")):
                print(f"  {k:40s} | {json.dumps(v)}", flush=True)
        print(f"\n--- Headline Slice & Net-Win Audits [{args.dataset} / {pname}] ---", flush=True)
        for k, v in synergy_audits.items():
            if k.startswith("_"):
                continue
            print(f"  [{k}] net_wins={json.dumps(v['net_wins_vs_v22'])}", flush=True)
            for sl_k, sl_v in v["slice_deltas"].items():
                print(f"     slice {sl_k:20s}: {json.dumps(sl_v)}", flush=True)

    results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    write_json(out_dir / "summary.json", results)
    print(f"\nDone in {results['elapsed_sec']}s. Saved: {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
