"""Unified zero-training falsification probe for V3 hypotheses (H1 / H2 / H3 / H4).

Runs directly on any trained V2.2 checkpoint (e.g. `cirr-v22-final`, `fiq-v22-final`) without
modifying main training/eval code or touching `runs_v2/`. Outputs strictly into
`../CIR_data/analysis/probe_v3_hypotheses/<dataset>/<run>_<ckpt>/`.

Tests four falsifiable hypotheses with explicit counterfactual controls:
  * H1 (Query-Conditioned Edit-Null-Space P_perp(q)):
      Uses train-fitted displacement cross-covariance E[(dh)(dd)^T] + CLIP edit displacement
      dh_q = unit((q_c - v_r) W_H) to dynamically erase edit-triggered DINOv3 spectral modes
      (H1a) or apply Rank-1 closed-form concept erasure + directional check (H1b / H1c).
      Includes a Shuffled-Query control to prove gains come from query-specific geometry.
  * H2 (Uncertainty & Edit-Magnitude Gating — CDIM / EviCast):
      Diagnoses CLIP Top-K entropy, Top1-Top2 margin, and edit magnitude ||q_c - v_r|| on
      helped vs hurt queries, then tests zero-training entropy/margin/magnitude modulation.
  * H3 (Text-Complement Spatial DINOv3 Preservation — zero MLP):
      Extracts 256-patch spatial edit attention from TextGuidedPatchReader (plus CLIP patch-word
      cosine control), builds inverted keep mask m_keep = softmax(-beta * zscore(m_edit)),
      and evaluates both static-gallery single-vector pooling (H3a) and Top-M local MaxSim (H3b)
      against Uniform and Edit-Only counterfactual masks.
  * H4 (Relative Edit Displacement / Chord + Magnitude Calibration):
      Evaluates reference-anchored displacement cosine cos(q_c - v_r, v_j - v_r) and magnitude
      matching, specifically diagnosing CIRR 5-image twin subset discrimination (Rs@1).

Examples (run from CIR_code/):
  python probes/probe_v3_hypotheses.py --dataset cirr --run cirr-v22-final
  python probes/probe_v3_hypotheses.py --dataset fashioniq --run fiq-v22-final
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
from derive import dino_to_clip_grid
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
    parser.add_argument("--run", required=True, help="Trained V2.2 run directory under runs_v2/<dataset>/.")
    parser.add_argument("--ckpt", default="best.pt", help="Checkpoint file under train/ (default: best.pt).")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="Limit queries for fast debug (0 = full val).")
    parser.add_argument("--topm-local", type=int, default=50, help="Top-M candidates for H3b local MaxSim.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis/probe_v3_hypotheses"))
    parser.add_argument(
        "--clip-path",
        type=Path,
        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"),
    )
    parser.add_argument("--clean", action="store_true", help="Remove existing output folder before running.")
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _eval_scores(bench, cat_data, score_fn, mask_ref):
    """Evaluate a score matrix generator across categories using official rank_query + summarize."""
    records = []
    for cat, item in cat_data.items():
        scores = score_fn(cat, item).cpu()
        q_idx = item["q_idx"]
        names = item["names"]
        g_pos = item["g_pos"]
        for li, qi in enumerate(q_idx):
            records.append(rank_query(bench.queries[qi], names, scores[li], g_pos, mask_reference=mask_ref))
    rep = summarize(bench.dataset, records)
    return {k: round(float(v), 2) for k, v in rep["metrics"].items()}, records


@torch.inference_mode()
def extract_query_diagnostics(model, store, queries, device, batch_size=256, num_workers=4, image_paths=None):
    """Run exact V2.2 query encoding while recording v_ref, text_eos, and 256-patch edit attention."""
    ref_rows = [store.row_of[q.reference] for q in queries]
    online = bool(getattr(model, "online_vision", False))
    if online:
        if image_paths is None:
            raise ValueError("online_vision checkpoint requires image_paths.")
        ds = OnlineImageRowDataset(store, image_paths, ref_rows)
    else:
        ds = ImageRowDataset(store, ref_rows)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    q_c_list, v_ref_list, g_ref_list, text_eos_list, gamma_list = [], [], [], [], []
    attn_reader_list, attn_word_list = [], []

    offset = 0
    verified = False
    for batch in tqdm(loader, desc="Extracting query signals", leave=False):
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

            # Mirror SymmetricComposerV21.compose_query exactly while capturing patch_reader weights.
            comp = model.composer
            q_in = comp.xattn_q_norm(f_ref)
            kv_in = comp.xattn_kv_norm(text_words)
            ctx, _ = comp.xattn(q_in, kv_in, kv_in, key_padding_mask=~text_mask, need_weights=False)
            f_ref_ctx = F.normalize(f_ref + comp.xattn_drop(ctx), dim=-1)

            pr = comp.patch_reader
            pr_q = pr.ln_q(f_ref_ctx + f_mod)
            pr_kv = pr.ln_kv(spatial_256 + pr.pos_emb.to(spatial_256.dtype))
            pr_ctx, pr_w = pr.attn(
                pr_q, pr_kv, pr_kv,
                key_padding_mask=~patch_mask,
                need_weights=True,
                average_attn_weights=True,
            )  # pr_w: [B, 12, 256]
            f_ref_ctx = F.normalize(f_ref_ctx + pr.drop(pr_ctx), dim=-1)

            cup = comp._compose_saa(torch.cat([f_ref_ctx, f_mod], dim=1))
            w_r = comp.remain_gate(torch.cat([cup, f_ref_ctx], dim=-1))
            w_m = comp.remain_gate(torch.cat([cup, f_mod], dim=-1))
            fused_proto = w_r * f_ref_ctx + w_m * f_mod

            if comp.tangent_edit:
                r_u = F.normalize(g.float(), dim=-1)
                e_f = fused_proto.mean(dim=1).float()
                tangent = e_f - (e_f * r_u).sum(dim=-1, keepdim=True) * r_u
                tangent_dir = F.normalize(tangent, dim=-1, eps=1e-6)
                theta = 0.15 + 1.20 * torch.sigmoid(comp.q_skip_gate(torch.cat([g, text_eos], dim=-1)).float())
                q_c = F.normalize(torch.cos(theta) * r_u + torch.sin(theta) * tangent_dir, dim=-1)
            else:
                if comp.free_skips:
                    q_skip = 0.80 * torch.sigmoid(comp.q_skip_gate(torch.cat([g, text_eos], dim=-1)))
                else:
                    q_skip = 0.15 + 0.70 * torch.sigmoid(comp.q_skip_gate(torch.cat([g, text_eos], dim=-1)))
                q_c = F.normalize(fused_proto.mean(dim=1) + q_skip * g, dim=-1)

            gamma = model.hub_scorer.gamma(text_eos) if model.hub_scorer is not None else torch.zeros((bs, 1), device=device)

            if not verified:
                # Strict numerical parity check against model.encode_query_batch on batch 0.
                if online:
                    q_ref_check, _ = model.encode_query_batch(caps, ref_pixel=px)
                else:
                    q_ref_check, _ = model.encode_query_batch(caps, ref_global, ref_patch, ref_value)
                cos_parity = (F.normalize(q_c.float(), dim=-1) * F.normalize(q_ref_check.float(), dim=-1)).sum(dim=-1).min().item()
                if cos_parity < 0.9995:
                    raise RuntimeError(f"Parity check failed: min cosine={cos_parity:.6f} < 0.9995.")
                verified = True

            # Alternative edit heatmap: max unsigned cosine between 256 spatial tokens and content text tokens.
            sp_u = F.normalize(spatial_256.float(), dim=-1)
            tw_u = F.normalize(text_words.float(), dim=-1)
            valid_tw = text_mask.clone()
            valid_tw[:, 0] = False
            eos_pos = text_mask.sum(dim=-1) - 1
            valid_tw[torch.arange(bs, device=device), eos_pos] = False
            empty_tw = ~valid_tw.any(dim=-1)
            if empty_tw.any():
                valid_tw[empty_tw] = text_mask[empty_tw]
            sim_pw = torch.einsum("bpd,btd->bpt", sp_u, tw_u).abs()
            sim_pw = sim_pw.masked_fill(~valid_tw.unsqueeze(1), -1.0)
            word_edit = sim_pw.max(dim=-1).values  # [B, 256]

        q_c_list.append(F.normalize(q_c.float(), dim=-1).cpu())
        v_ref_list.append(F.normalize(v_ref.float(), dim=-1).cpu())
        g_ref_list.append(F.normalize(g.float(), dim=-1).cpu())
        text_eos_list.append(F.normalize(text_eos.float(), dim=-1).cpu())
        gamma_list.append(gamma.float().cpu())
        attn_reader_list.append(pr_w.float().mean(dim=1).cpu())  # [B, 256]
        attn_word_list.append(word_edit.float().cpu())           # [B, 256]

    return {
        "q_c": torch.cat(q_c_list, dim=0),
        "v_ref": torch.cat(v_ref_list, dim=0),
        "g_ref": torch.cat(g_ref_list, dim=0),
        "text_eos": torch.cat(text_eos_list, dim=0),
        "gamma": torch.cat(gamma_list, dim=0),
        "attn_reader": torch.cat(attn_reader_list, dim=0),
        "attn_word": torch.cat(attn_word_list, dim=0),
        "ref_rows": ref_rows,
    }


def dynamic_pperp_cosine(ref_white, ref_z, ref_norm_sq, cand_white, cand_z, cand_norm_sq, weights_bk, eps=1e-6):
    """Exact O(K) query-conditioned continuous-spectrum orthogonal complement cosine.

    Args:
      ref_white:    [B, D]
      ref_z:        [B, K]
      ref_norm_sq:  [B]
      cand_white:   [M, D]
      cand_z:       [M, K]
      cand_norm_sq: [M]
      weights_bk:   [B, K] in [0, 1] per-query spectral erasure weights.
    Returns:
      Pairwise cosine [B, M] where query i uses metric W_perp(i) = I - U_D diag(w_i) U_D^T.
    """
    w = weights_bk.float().clamp(0.0, 1.0)
    full_dot = ref_white.float() @ cand_white.float().t()                  # [B, M]
    shared_dot = (ref_z.float() * w) @ cand_z.float().t()                  # [B, M]
    perp_dot = full_dot - shared_dot

    ref_perp_sq = (ref_norm_sq.float() - (ref_z.float().square() * w).sum(dim=-1)).clamp_min(eps)  # [B]
    # Note: cand norm depends on query i's weights w_i: ||c||^2 - sum_k w_{i,k} z_{j,k}^2
    cand_shared_sq = w @ cand_z.float().square().t()                       # [B, M]
    cand_perp_sq = (cand_norm_sq.float().unsqueeze(0) - cand_shared_sq).clamp_min(eps)  # [B, M]
    denom = ref_perp_sq.sqrt().unsqueeze(1) * cand_perp_sq.sqrt()
    return (perp_dot / denom).clamp(-1.0, 1.0)


def rank1_erased_pperp_cosine(ref_hub, cand_hub, edit_dir_d, alpha=1.0, eps=1e-6):
    """Apply static soft P_perp followed by Rank-1 query-specific null-space erasure along edit_dir_d.

    Works in O(K) + O(D) without materializing any [D, D] matrix:
      x_perp_after = W_perp^{1/2} x - alpha * <W_perp^{1/2} x, u> u
    Equivalently with metric M_q = W_perp - alpha * u u^T (where u is unit-norm in white DINO space):
      <r, c>_{M_q} = <r, c>_{W_perp} - alpha * (r^T u)(c^T u).
    """
    w = ref_hub["weights"].float().clamp(0.0, 1.0).unsqueeze(0)
    full_dot = ref_hub["white"].float() @ cand_hub["white"].float().t()
    shared_dot = (ref_hub["z"].float() * w) @ cand_hub["z"].float().t()
    base_dot = full_dot - shared_dot

    ref_base_sq = (ref_hub["norm_sq"].float() - (ref_hub["z"].float().square() * w).sum(dim=-1)).clamp_min(eps)
    cand_base_sq = (cand_hub["norm_sq"].float() - (cand_hub["z"].float().square() * w).sum(dim=-1)).clamp_min(eps)

    u = F.normalize(edit_dir_d.float(), dim=-1)  # [B, D]
    ru = (ref_hub["white"].float() * u).sum(dim=-1)                        # [B]
    cu = u @ cand_hub["white"].float().t()                                 # [B, M]

    erased_dot = base_dot - alpha * ru.unsqueeze(1) * cu
    ref_sq = (ref_base_sq - alpha * ru.square()).clamp_min(eps)            # [B]
    cand_sq = (cand_base_sq.unsqueeze(0) - alpha * cu.square()).clamp_min(eps)  # [B, M]
    return (erased_dot / (ref_sq.sqrt().unsqueeze(1) * cand_sq.sqrt())).clamp(-1.0, 1.0)


def build_keep_mask(edit_map, beta, mode="keep"):
    """Build [B, 256] spatial weights from [B, 256] edit attention heatmap."""
    if mode == "uniform":
        return torch.full_like(edit_map, 1.0 / edit_map.shape[-1])
    mean = edit_map.mean(dim=-1, keepdim=True)
    std = edit_map.std(dim=-1, keepdim=True).clamp_min(1e-6)
    z = (edit_map - mean) / std
    if mode == "keep":
        return torch.softmax(-beta * z, dim=-1)
    if mode == "edit":
        return torch.softmax(beta * z, dim=-1)
    raise ValueError(f"Unknown spatial mask mode: {mode!r}")


@torch.inference_mode()
def load_dpatch_16x16(assets_root, dataset, split, store_count, device):
    """Stream raw/dpatch_last.f16 [N, 441, 1024] -> area-pooled unit [N, 256, 1024] fp16 on CPU + mean [N, 1024]."""
    raw_dir = assets.split_dir(assets_root, dataset, "raw", split)
    mm = assets.open_rows(raw_dir, "dpatch_last", store_count)
    n = store_count
    pooled_cpu = torch.empty((n, 256, 1024), dtype=torch.float16)
    mean_cpu = torch.empty((n, 1024), dtype=torch.float32)
    chunk = 512
    for s in tqdm(range(0, n, chunk), desc="Pooling DINOv3 21x21 -> 16x16", leave=False):
        e = min(s + chunk, n)
        arr = torch.from_numpy(np.array(mm[s:e], dtype=np.float32)).to(device)
        grid = dino_to_clip_grid(arr)  # [c, 256, 1024], L2-normalized per token
        pooled_cpu[s:e] = grid.half().cpu()
        mean_cpu[s:e] = F.normalize(grid.mean(dim=1), dim=-1).cpu()
    return pooled_cpu, mean_cpu


def run_h2_autopsy(bench, cat_data, recs_clip, recs_base, q_diag, mask_ref):
    """Diagnose CLIP Top-K entropy, Top1-Top2 margin, and edit magnitude on helped vs hurt queries."""
    helped, hurt, unchanged = [], [], []
    # Match rank lists aligned with query order in cat_data.
    key_k = 5 if bench.dataset == "cirr" else 10
    rec_c_map = {}
    rec_b_map = {}
    idx_flat = 0
    for cat, item in cat_data.items():
        for li, qi in enumerate(item["q_idx"]):
            rec_c_map[qi] = recs_clip[idx_flat]
            rec_b_map[qi] = recs_base[idx_flat]
            idx_flat += 1

    stats_by_group = {"helped": [], "hurt": [], "same": []}
    for cat, item in cat_data.items():
        s_clip = item["s_clip"]  # [Bq, M]
        if mask_ref:
            s_masked = s_clip.masked_fill(item["self_mask"], float("-inf"))
        else:
            s_masked = s_clip
        k_ent = min(10, s_masked.shape[1])
        topv = torch.topk(s_masked, k_ent, dim=-1).values  # [Bq, k_ent]
        # Temperature 14.0 matches model's calm logit scale.
        probs = torch.softmax(topv * 14.0, dim=-1)
        ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1) / math.log(k_ent)  # [0, 1]
        margin = topv[:, 0] - topv[:, 1]
        q_idx = item["q_idx"]
        emag = (q_diag["q_c"][q_idx] - q_diag["v_ref"][q_idx]).norm(dim=-1)
        rtcos = (q_diag["v_ref"][q_idx] * q_diag["text_eos"][q_idx]).sum(dim=-1)

        for li, qi in enumerate(q_idx):
            rc = rec_c_map[qi]
            rb = rec_b_map[qi]
            if bench.dataset == "cirr":
                # Track subset Rs@1 improvement/regression primarily, fallback to R@5.
                hc = 1 if (rc.get("subset_rank") == 1) else 0
                hb = 1 if (rb.get("subset_rank") == 1) else 0
                if hc == hb:
                    hc = 1 if (rc["global_rank"] <= 5) else 0
                    hb = 1 if (rb["global_rank"] <= 5) else 0
            else:
                hc = 1 if (rc["global_rank"] <= key_k) else 0
                hb = 1 if (rb["global_rank"] <= key_k) else 0
            entry = (float(ent[li]), float(margin[li]), float(emag[li]), float(rtcos[li]))
            if hb > hc:
                stats_by_group["helped"].append(entry)
            elif hb < hc:
                stats_by_group["hurt"].append(entry)
            else:
                stats_by_group["same"].append(entry)

    summary = {}
    for gname, rows in stats_by_group.items():
        if not rows:
            summary[gname] = {"count": 0}
            continue
        arr = np.array(rows, dtype=np.float64)
        summary[gname] = {
            "count": int(len(rows)),
            "entropy_mean": round(float(arr[:, 0].mean()), 4),
            "margin_mean": round(float(arr[:, 1].mean()), 4),
            "edit_mag_mean": round(float(arr[:, 2].mean()), 4),
            "ref_text_cos_mean": round(float(arr[:, 3].mean()), 4),
        }
    return summary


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

    print(f"=== V3 Hypothesis Probe | {args.dataset} | {args.run}/{args.ckpt} | device={device} ===", flush=True)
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

    # Load both `static` and `displacement` hub bases explicitly from train-fitted hub_svd.pt.
    hub_stat = load_hub(args.assets_root, args.dataset, basis="static")
    hub_disp = load_hub(args.assets_root, args.dataset, basis="displacement")

    # Precompute displacement-basis coordinates z_disp for all val images (from whitened DINOv3).
    white_d_all = store.white_d.to(device)                          # [N_val, 1024]
    norm_sq_all = store.norm_sq.to(device)                          # [N_val]
    z_disp_all = white_d_all @ hub_disp["U_D"].to(device)           # [N_val, K]
    sigma_disp = hub_disp["sigma"].to(device).clamp(0.0, 1.0)
    sigma_stat = hub_stat["sigma"].to(device).clamp(0.0, 1.0)
    W_H = hub_stat["W_H"].to(device)
    U_H_disp = hub_disp["U_H"].to(device)
    U_D_disp = hub_disp["U_D"].to(device)
    U_H_stat = hub_stat["U_H"].to(device)
    U_D_stat = hub_stat["U_D"].to(device)

    print("1/5 Extracting query diagnostics & gallery embeddings ...", flush=True)
    q_diag = extract_query_diagnostics(
        model, store, bench.queries, device,
        batch_size=args.batch_size, num_workers=args.num_workers, image_paths=bench.image_paths,
    )
    union_gal = bench.index_galleries if (bench.dataset == "fashioniq" and bench.index_galleries) else bench.galleries
    gal_union = encode_unique_gallery(
        model, store, union_gal, device,
        batch_size=args.batch_size, num_workers=args.num_workers,
        show_progress=True, image_paths=bench.image_paths,
    )

    print("2/5 Loading DINOv3 21x21 dense patches -> 16x16 grid for H3 ...", flush=True)
    dpatch_16, dpatch_mean = load_dpatch_16x16(args.assets_root, args.dataset, "val", store.count, device)
    # Precompute whitened + static-projected versions of dpatch_mean for H3a single-vector test.
    mu_D = hub_stat["mu_D"].to(device)
    W_D = hub_stat["W_D"].to(device)
    dmean_white_all = (dpatch_mean.to(device) - mu_D) @ W_D
    dmean_z_all = dmean_white_all @ U_D_stat
    dmean_nsq_all = dmean_white_all.square().sum(dim=-1)

    all_results = {
        "dataset": args.dataset,
        "run": args.run,
        "ckpt": args.ckpt,
        "epoch": meta.get("epoch"),
        "num_queries": len(bench.queries),
        "gamma_stats": {
            "mean": round(float(q_diag["gamma"].mean()), 4),
            "std": round(float(q_diag["gamma"].std()), 4),
            "min": round(float(q_diag["gamma"].min()), 4),
            "max": round(float(q_diag["gamma"].max()), 4),
        },
        "protocols": {},
    }

    # Build per-query CLIP displacements in whitened H space (both q_c - v_ref and text_eos).
    dh_edit_all = F.normalize((q_diag["q_c"].to(device) - q_diag["v_ref"].to(device)) @ W_H, dim=-1)
    dh_text_all = F.normalize(q_diag["text_eos"].to(device) @ W_H, dim=-1)

    # Precompute displacement-coupled edit activations a_k(q) and Rank-1 predicted DINOv3 edit directions.
    act_disp_edit = (sigma_disp.unsqueeze(0) ** 2) * ((dh_edit_all @ U_H_disp) ** 2)  # [Nq, K]
    act_disp_edit_norm = act_disp_edit / (act_disp_edit.mean(dim=-1, keepdim=True) + 1e-8)

    act_stat_edit = (sigma_stat.unsqueeze(0) ** 2) * ((dh_edit_all @ U_H_stat) ** 2)  # [Nq, K]
    act_stat_edit_norm = act_stat_edit / (act_stat_edit.mean(dim=-1, keepdim=True) + 1e-8)

    # Shuffled-Query counterfactual control (same distribution of activations, mismatched query!).
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    shuf_perm = torch.randperm(len(bench.queries), generator=gen).to(device)

    # Closed-form Rank-1 predicted DINOv3 edit direction via displacement cross-covariance.
    pred_dd_edit = F.normalize(((dh_edit_all @ U_H_disp) * sigma_disp.unsqueeze(0)) @ U_D_disp.t(), dim=-1)
    pred_dd_text = F.normalize(((dh_text_all @ U_H_disp) * sigma_disp.unsqueeze(0)) @ U_D_disp.t(), dim=-1)
    pred_dd_shuf = pred_dd_edit[shuf_perm]

    # Precompute H3a query-side keep/uniform/edit pooled DINOv3 patch vectors in whitened space.
    h3a_q_hubs = {}
    ref_rows_t = torch.tensor(q_diag["ref_rows"], dtype=torch.long)
    for src_name, heatmap_cpu in [("reader", q_diag["attn_reader"]), ("word", q_diag["attn_word"])]:
        for mode_name, beta in [("uniform", 0.0), ("keep_b1", 1.0), ("keep_b2", 2.0), ("edit_b2", 2.0)]:
            if src_name == "word" and mode_name == "uniform":
                continue
            tag = f"{src_name}_{mode_name}"
            m_mode = "uniform" if mode_name == "uniform" else ("keep" if mode_name.startswith("keep") else "edit")
            w_mask = build_keep_mask(heatmap_cpu, beta=beta, mode=m_mode)  # [Nq, 256]
            pooled_q = torch.empty((len(bench.queries), 1024), dtype=torch.float32)
            for s in range(0, len(bench.queries), 512):
                e = min(s + 512, len(bench.queries))
                r_ids = ref_rows_t[s:e]
                dp = dpatch_16[r_ids].to(device=device, dtype=torch.float32)  # [c, 256, 1024]
                wm = w_mask[s:e].to(device=device, dtype=torch.float32)       # [c, 256]
                pooled_q[s:e] = F.normalize(torch.einsum("bp,bpd->bd", wm, dp), dim=-1).cpu()
            pq_white = (pooled_q.to(device) - mu_D) @ W_D
            h3a_q_hubs[tag] = {
                "white": pq_white,
                "z": pq_white @ U_D_stat,
                "norm_sq": pq_white.square().sum(dim=-1),
                "weights": sigma_stat,
            }

    for pname, mask_ref in active_protocols(bench.dataset, "both"):
        print(f"\n--- Evaluating Protocol: {pname} (mask_ref={mask_ref}) ---", flush=True)
        g_dict = bench.index_galleries if (bench.dataset == "fashioniq" and pname == "standard") else bench.galleries

        cat_data = {}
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

            r_hub = store.hub_slice(r_rows, device)
            g_hub = store.hub_slice(g_rows, device)
            s_pperp_base = orthogonal_complement_cosine(r_hub, g_hub).masked_fill(self_mask, 0.0)

            cat_data[cat] = {
                "q_idx": q_idx,
                "names": names,
                "g_pos": g_pos,
                "r_rows": r_rows,
                "g_rows": g_rows,
                "q_vec": q_vec,
                "v_ref": v_ref,
                "g_vec": g_vec,
                "gamma": gam,
                "s_clip": s_clip,
                "self_mask": self_mask,
                "r_hub": r_hub,
                "g_hub": g_hub,
                "s_pperp_base": s_pperp_base,
            }

        proto_res = {}

        # 0. Exact baselines
        m_clip, recs_clip = _eval_scores(bench, cat_data, lambda c, d: d["s_clip"], mask_ref)
        m_base, recs_base = _eval_scores(
            bench, cat_data, lambda c, d: d["s_clip"] + d["gamma"] * d["s_pperp_base"], mask_ref
        )
        proto_res["00_clip_only"] = m_clip
        proto_res["01_v22_base_static_pperp"] = m_base
        print(f"  00_clip_only             | {m_clip}", flush=True)
        print(f"  01_v22_base_static_pperp | {m_base}", flush=True)

        # --------------------------------------------------------------------- H1: Query-Conditioned P_perp(q)
        print("  [H1] Query-Conditioned Edit-Null-Space P_perp(q) ...", flush=True)
        # H1d: Pure displacement basis static control (same soft spectrum, displacement SVD instead of static SVD)
        def _score_disp_static(c, d):
            r_idx = torch.as_tensor(d["r_rows"], device=device)
            g_idx = torch.as_tensor(d["g_rows"], device=device)
            w_bk = sigma_disp.unsqueeze(0).expand(len(d["r_rows"]), -1)
            pp = dynamic_pperp_cosine(
                white_d_all[r_idx], z_disp_all[r_idx], norm_sq_all[r_idx],
                white_d_all[g_idx], z_disp_all[g_idx], norm_sq_all[g_idx],
                w_bk,
            ).masked_fill(d["self_mask"], 0.0)
            return d["s_clip"] + d["gamma"] * pp

        proto_res["H1_disp_basis_static"] = _eval_scores(bench, cat_data, _score_disp_static, mask_ref)[0]

        # H1a: Dynamic spectral weights w_k(q) = clip(sigma_stat + eta * act_stat_edit_norm(q), 0, 1)
        for eta in (0.15, 0.30, 0.50):
            def _make_h1a(eta_val, use_shuf=False, use_disp_basis=False):
                def _fn(c, d):
                    q_t = torch.as_tensor(d["q_idx"], device=device)
                    r_idx = torch.as_tensor(d["r_rows"], device=device)
                    g_idx = torch.as_tensor(d["g_rows"], device=device)
                    if use_disp_basis:
                        act = act_disp_edit_norm[shuf_perm[q_t]] if use_shuf else act_disp_edit_norm[q_t]
                        w_bk = (sigma_disp.unsqueeze(0) + eta_val * act).clamp(0.0, 1.0)
                        pp = dynamic_pperp_cosine(
                            white_d_all[r_idx], z_disp_all[r_idx], norm_sq_all[r_idx],
                            white_d_all[g_idx], z_disp_all[g_idx], norm_sq_all[g_idx],
                            w_bk,
                        )
                    else:
                        act = act_stat_edit_norm[shuf_perm[q_t]] if use_shuf else act_stat_edit_norm[q_t]
                        w_bk = (sigma_stat.unsqueeze(0) + eta_val * act).clamp(0.0, 1.0)
                        pp = dynamic_pperp_cosine(
                            d["r_hub"]["white"], d["r_hub"]["z"], d["r_hub"]["norm_sq"],
                            d["g_hub"]["white"], d["g_hub"]["z"], d["g_hub"]["norm_sq"],
                            w_bk,
                        )
                    return d["s_clip"] + d["gamma"] * pp.masked_fill(d["self_mask"], 0.0)
                return _fn

            proto_res[f"H1a_dyn_stat_eta{eta:.2f}"] = _eval_scores(bench, cat_data, _make_h1a(eta, False, False), mask_ref)[0]
            proto_res[f"H1a_dyn_disp_eta{eta:.2f}"] = _eval_scores(bench, cat_data, _make_h1a(eta, False, True), mask_ref)[0]
        proto_res["H1a_ctrl_shuf_eta0.30"] = _eval_scores(bench, cat_data, _make_h1a(0.30, True, False), mask_ref)[0]

        # H1b: Rank-1 closed-form concept erasure along predicted DINOv3 edit direction pred_dd
        for name_dir, dir_bank in [("edit", pred_dd_edit), ("text", pred_dd_text), ("ctrl_shuf", pred_dd_shuf)]:
            for alpha in (0.5, 1.0):
                if name_dir != "edit" and alpha != 1.0:
                    continue
                def _make_h1b(dbank, a_val):
                    def _fn(c, d):
                        q_t = torch.as_tensor(d["q_idx"], device=device)
                        pp = rank1_erased_pperp_cosine(d["r_hub"], d["g_hub"], dbank[q_t], alpha=a_val)
                        return d["s_clip"] + d["gamma"] * pp.masked_fill(d["self_mask"], 0.0)
                    return _fn
                proto_res[f"H1b_rank1_{name_dir}_a{alpha:.1f}"] = _eval_scores(
                    bench, cat_data, _make_h1b(dir_bank, alpha), mask_ref
                )[0]

        # H1c: Rank-1 erasure + directional progress along predicted DINOv3 edit direction pred_dd_edit
        for lam_dir in (0.02, 0.04, 0.08):
            def _make_h1c(l_val):
                def _fn(c, d):
                    q_t = torch.as_tensor(d["q_idx"], device=device)
                    u = pred_dd_edit[q_t]  # [Bq, D]
                    pp = rank1_erased_pperp_cosine(d["r_hub"], d["g_hub"], u, alpha=1.0).masked_fill(d["self_mask"], 0.0)
                    # Projected displacement (d_j^w - d_r^w) along predicted edit direction u, normalized by ||d_j^w - d_r^w||.
                    rw = d["r_hub"]["white"].float()
                    gw = d["g_hub"]["white"].float()
                    diff_dot_u = (u @ gw.t()) - (rw * u).sum(dim=-1, keepdim=True)  # [Bq, M]
                    # Exact ||gw - rw||^2 = ||gw||^2 + ||rw||^2 - 2 rw^T gw
                    diff_sq = (
                        d["g_hub"]["norm_sq"].float().unsqueeze(0)
                        + d["r_hub"]["norm_sq"].float().unsqueeze(1)
                        - 2.0 * (rw @ gw.t())
                    ).clamp_min(1e-4)
                    dir_cos = (diff_dot_u / diff_sq.sqrt()).clamp(-1.0, 1.0).masked_fill(d["self_mask"], 0.0)
                    return d["s_clip"] + d["gamma"] * pp + l_val * dir_cos
                return _fn
            proto_res[f"H1c_rank1_dir_l{lam_dir:.2f}"] = _eval_scores(bench, cat_data, _make_h1c(lam_dir), mask_ref)[0]

        # --------------------------------------------------------------------- H2: Uncertainty & Magnitude Gate
        print("  [H2] Uncertainty & Edit-Magnitude Gate ...", flush=True)
        h2_autopsy = run_h2_autopsy(bench, cat_data, recs_clip, recs_base, q_diag, mask_ref)
        proto_res["H2_autopsy_helped_vs_hurt"] = h2_autopsy

        for power in (0.5, 1.0, 2.0):
            def _make_h2_ent(p_val):
                def _fn(c, d):
                    s_m = d["s_clip"].masked_fill(d["self_mask"], float("-inf")) if mask_ref else d["s_clip"]
                    k_e = min(10, s_m.shape[1])
                    topv = torch.topk(s_m, k_e, dim=-1).values
                    probs = torch.softmax(topv * 14.0, dim=-1)
                    ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1, keepdim=True) / math.log(k_e)
                    mult = (ent / ent.mean().clamp_min(1e-6)).pow(p_val).clamp(0.0, 2.5)
                    return d["s_clip"] + (d["gamma"] * mult) * d["s_pperp_base"]
                return _fn
            proto_res[f"H2a_entropy_gate_p{power:.1f}"] = _eval_scores(bench, cat_data, _make_h2_ent(power), mask_ref)[0]

        for kappa in (5.0, 10.0, 20.0):
            def _make_h2_margin(k_val):
                def _fn(c, d):
                    s_m = d["s_clip"].masked_fill(d["self_mask"], float("-inf")) if mask_ref else d["s_clip"]
                    top2 = torch.topk(s_m, 2, dim=-1).values
                    margin = (top2[:, 0:1] - top2[:, 1:2]).clamp_min(0.0)
                    w_m = torch.exp(-k_val * margin)
                    mult = w_m / w_m.mean().clamp_min(1e-6)
                    return d["s_clip"] + (d["gamma"] * mult) * d["s_pperp_base"]
                return _fn
            proto_res[f"H2b_margin_gate_k{int(kappa)}"] = _eval_scores(bench, cat_data, _make_h2_margin(kappa), mask_ref)[0]

        for kappa in (1.0, 2.0, 4.0):
            def _make_h2_mag(k_val):
                def _fn(c, d):
                    emag = (d["q_vec"] - d["v_ref"]).norm(dim=-1, keepdim=True)
                    w_m = torch.exp(-k_val * (emag - emag.mean()))
                    mult = (w_m / w_m.mean().clamp_min(1e-6)).clamp(0.0, 2.5)
                    return d["s_clip"] + (d["gamma"] * mult) * d["s_pperp_base"]
                return _fn
            proto_res[f"H2c_editmag_gate_k{kappa:.1f}"] = _eval_scores(bench, cat_data, _make_h2_mag(kappa), mask_ref)[0]

        # --------------------------------------------------------------------- H3: Spatial Anti-Mask DINOv3
        print("  [H3] Spatial Anti-Mask DINOv3 (Single-Vec H3a + Top-M MaxSim H3b) ...", flush=True)
        for tag, qhub_all in h3a_q_hubs.items():
            def _make_h3a(qhub_src):
                def _fn(c, d):
                    q_t = torch.as_tensor(d["q_idx"], device=device)
                    g_t = torch.as_tensor(d["g_rows"], device=device)
                    rq = {
                        "white": qhub_src["white"][q_t],
                        "z": qhub_src["z"][q_t],
                        "norm_sq": qhub_src["norm_sq"][q_t],
                        "weights": sigma_stat,
                    }
                    gq = {
                        "white": dmean_white_all[g_t],
                        "z": dmean_z_all[g_t],
                        "norm_sq": dmean_nsq_all[g_t],
                        "weights": sigma_stat,
                    }
                    pp = orthogonal_complement_cosine(rq, gq).masked_fill(d["self_mask"], 0.0)
                    return d["s_clip"] + d["gamma"] * pp
                return _fn
            proto_res[f"H3a_1vec_{tag}"] = _eval_scores(bench, cat_data, _make_h3a(qhub_all), mask_ref)[0]

        # H3b: Top-M Local MaxSim on raw 16x16 DINOv3 patches (for CIRR, also always includes the 5 subset twins!)
        topm_cache = {}
        for cat, d in cat_data.items():
            s_base = d["s_clip"] + d["gamma"] * d["s_pperp_base"]
            m_lim = min(args.topm_local, s_base.shape[1])
            s_for_top = s_base.masked_fill(d["self_mask"], float("-inf")) if mask_ref else s_base
            top_idx = torch.topk(s_for_top, m_lim, dim=-1).indices.cpu()  # [Bq, M_lim]
            # On CIRR, explicitly include the 5 subset group images in the candidate set so Rs@1 is 100% covered.
            if bench.dataset == "cirr":
                cand_lists = []
                for li, qi in enumerate(d["q_idx"]):
                    cur = top_idx[li].tolist()
                    cur_set = set(cur)
                    for gname in bench.queries[qi].group:
                        gp = d["g_pos"].get(gname)
                        if gp is not None and gp not in cur_set:
                            cur.append(gp)
                            cur_set.add(gp)
                    cand_lists.append(cur)
                max_len = max(len(x) for x in cand_lists)
                padded = torch.full((len(cand_lists), max_len), -1, dtype=torch.long)
                for li, cur in enumerate(cand_lists):
                    padded[li, :len(cur)] = torch.tensor(cur, dtype=torch.long)
                top_idx = padded

            # Compute per-query [Bq, L, 256] patch-wise max similarity: max_u cos(d_r^p, d_j^u) ONCE,
            # excluding self-reference candidates to keep scoring strictly leakage-free.
            bq, l_cand = top_idx.shape
            max_sim_patch = torch.zeros((bq, l_cand, 256), dtype=torch.float32)
            cand_valid_mask = torch.zeros((bq, l_cand), dtype=torch.bool)
            g_rows_arr = np.array(d["g_rows"], dtype=np.int64)
            r_rows_arr = np.array(d["r_rows"], dtype=np.int64)
            for li in tqdm(range(bq), desc=f"H3b MaxSim [{pname}/{cat}]", leave=False):
                row_c = top_idx[li]
                valid_pos = (row_c >= 0)
                if not valid_pos.any():
                    continue
                valid_c = row_c[valid_pos]
                c_rows = g_rows_arr[valid_c.numpy()]
                not_self = (c_rows != r_rows_arr[li])
                keep_idx = valid_pos.nonzero(as_tuple=False).squeeze(-1)[torch.from_numpy(not_self)]
                if keep_idx.numel() == 0:
                    continue
                cand_valid_mask[li, keep_idx] = True
                r_patch = dpatch_16[r_rows_arr[li]].to(device=device, dtype=torch.float16)  # [256_r, 1024]
                c_patch = dpatch_16[c_rows[not_self]].to(device=device, dtype=torch.float16)  # [C, 256_c, 1024]
                # cuBLAS GEMM: [C, 256_c, 1024] @ [1024, 256_r] -> [C, 256_c, 256_r] -> max over dim=1 -> [C, 256_r]
                sim_mat = torch.matmul(c_patch, r_patch.t())
                max_sim_patch[li, keep_idx] = sim_mat.max(dim=1).values.float().cpu()
            topm_cache[cat] = (top_idx, max_sim_patch, cand_valid_mask)

        for src_name, heatmap_cpu in [("reader", q_diag["attn_reader"]), ("word", q_diag["attn_word"])]:
            for mode_name, beta in [("uniform", 0.0), ("keep_b1", 1.0), ("keep_b2", 2.0), ("edit_b2", 2.0)]:
                if src_name == "word" and mode_name == "uniform":
                    continue
                m_mode = "uniform" if mode_name == "uniform" else ("keep" if mode_name.startswith("keep") else "edit")
                w_all = build_keep_mask(heatmap_cpu, beta=beta, mode=m_mode)  # [Nq, 256]
                for lam_loc in (0.04, 0.08):
                    def _make_h3b(w_src, l_val):
                        def _fn(c, d):
                            s_tot = (d["s_clip"] + d["gamma"] * d["s_pperp_base"]).clone()
                            top_idx, max_sim, valid_m = topm_cache[c]
                            q_t = torch.as_tensor(d["q_idx"], dtype=torch.long)
                            wq = w_src[q_t]  # [Bq, 256]
                            loc_scores = torch.einsum("bp,blp->bl", wq, max_sim)  # [Bq, L]
                            # Center per-query local score across valid non-self candidates.
                            mean_loc = (loc_scores * valid_m.float()).sum(dim=-1, keepdim=True) / valid_m.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
                            delta_loc = (loc_scores - mean_loc) * valid_m.float()
                            row_ids = torch.arange(top_idx.shape[0]).unsqueeze(1).expand_as(top_idx)
                            s_tot[row_ids[valid_m].to(device), top_idx[valid_m].to(device)] += l_val * delta_loc[valid_m].to(device)
                            return s_tot
                        return _fn
                    proto_res[f"H3b_maxsim_{src_name}_{mode_name}_l{lam_loc:.2f}"] = _eval_scores(
                        bench, cat_data, _make_h3b(w_all, lam_loc), mask_ref
                    )[0]

        # --------------------------------------------------------------------- H4: Relative Edit Displacement (Chord)
        print("  [H4] Relative Edit Displacement (Chord + Magnitude) ...", flush=True)
        for lam_ch in (0.03, 0.06, 0.10):
            def _make_h4(l_val, with_mag=False):
                def _fn(c, d):
                    dq = d["q_vec"] - d["v_ref"]                                    # [Bq, D]
                    dq_u = F.normalize(dq, dim=-1, eps=1e-6)
                    # Exact cos(dq, v_j - v_r) = (dq_u^T v_j - dq_u^T v_r) / ||v_j - v_r||
                    num = (dq_u @ d["g_vec"].t()) - (dq_u * d["v_ref"]).sum(dim=-1, keepdim=True)
                    vr_g = d["v_ref"] @ d["g_vec"].t()
                    dist_sq = (2.0 - 2.0 * vr_g).clamp_min(1e-4)
                    chord = (num / dist_sq.sqrt()).clamp(-1.0, 1.0)
                    if with_mag:
                        # Gaussian penalty on displacement magnitude mismatch ||(v_j - v_r)|| vs ||(q_c - v_r)||
                        q_mag = dq.norm(dim=-1, keepdim=True)
                        g_mag = dist_sq.sqrt()
                        mag_match = torch.exp(-((g_mag - q_mag) ** 2) / 0.25)
                        chord = chord * mag_match
                    chord = chord.masked_fill(d["self_mask"], 0.0)
                    return d["s_clip"] + d["gamma"] * d["s_pperp_base"] + l_val * chord
                return _fn
            proto_res[f"H4_chord_l{lam_ch:.2f}"] = _eval_scores(bench, cat_data, _make_h4(lam_ch, False), mask_ref)[0]
            proto_res[f"H4_chord_mag_l{lam_ch:.2f}"] = _eval_scores(bench, cat_data, _make_h4(lam_ch, True), mask_ref)[0]

        all_results["protocols"][pname] = proto_res

        # Compact terminal table for this protocol
        print(f"\n=== Summary Table [{args.dataset} / {pname}] ===", flush=True)
        for k, v in proto_res.items():
            if k == "H2_autopsy_helped_vs_hurt":
                print(f"  {k:34s} | {json.dumps(v)}", flush=True)
            else:
                print(f"  {k:34s} | {json.dumps(v)}", flush=True)

    all_results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    write_json(out_dir / "summary.json", all_results)
    print(f"\nDone in {all_results['elapsed_sec']}s. Saved: {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
