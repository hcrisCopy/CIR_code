"""Step 1 zero-training verification for Pillar 1 mathematical reformulation.

Runs three strictly read-only, zero-training diagnostics across CIRR, FashionIQ
(15.4k Standard & 8.6k COMBINER), and Shoes using official `metrics.py`:

  1. Exact zero-free-parameter Bidirectional Gibbs dual scoring on trained
     single-tower `v4_base` checkpoints (beta = 0.5, tau = tau_train) vs
     raw cosine and manual QB-Norm (tau = 14.0), plus bank-size convergence
     (N in {512, 1024, 2048, 4096}).
  2. Single-pass inference-time internal path audit on trained `v4_base`
     checkpoints: quantifies zero-training impact of Add-and-Erase, 256-patch
     CrossAttn, word CrossAttn, and visual slot groups (global/cpatch/cvalue).
  3. Pre-pooling latent local knowledge probe on BOTH 100% frozen pretrained
     CLIP-ViT-H/14 and fine-tuned global baseline `v41-plain`: compares final
     pooled `[CLS]`, penultimate `V31 [CLS]`, pre-pooling `cpatch`, and
     last-attention `cvalue`, plus unmasked reference self-retrieval rate.

Outputs strictly to `../CIR_data/analysis/p1_step1_verify/`.
"""

import argparse
from contextlib import contextmanager
import gc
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
from backbone import ClipTower
from data import load_split
from data_v2 import OnlineImageRowDataset, V2SplitStore
from eval_v2 import active_protocols, load_v2_checkpoint
from metrics import rank_query, summarize
from runtime import write_json


DEFAULT_RUNS = {
    "cirr": {"v4_base": "cirr-v4-base", "plain": "cirr-v41-plain"},
    "fashioniq": {"v4_base": "fiq-v4-base-nodict", "plain": "fiq-v41-plain-nodict"},
    "shoes": {"v4_base": "shoes-v4-base", "plain": "shoes-v41-plain"},
}

QUERY_ONLY_MODES = ("full", "no_add_erase", "no_patch_reader", "no_word_xattn")
SLOT_DROP_MODES = ("drop_glob_slots", "drop_cpatch_slots", "drop_cvalue_slots")
ALL_AUDIT_MODES = QUERY_ONLY_MODES + SLOT_DROP_MODES


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--datasets",
        default="cirr,fashioniq,shoes",
        help="Comma-separated datasets to verify (subset of cirr,fashioniq,shoes).",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("../CIR_data/analysis/p1_step1_verify"),
    )
    parser.add_argument(
        "--clip-path",
        type=Path,
        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"),
    )
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def primary_metric(dataset, metrics_dict):
    if dataset == "cirr":
        return float(metrics_dict["mean(R@5,Rs@1)"])
    if dataset == "fashioniq":
        return float(metrics_dict["mean(R@10,R@50)"])
    if dataset == "shoes":
        return float(metrics_dict["mean(R@1,R@10,R@50)"])
    raise ValueError(f"Unsupported dataset {dataset!r}.")


def eval_scores_official(bench, q_vecs_by_cat, gal_vecs_by_cat, bias_by_cat,
                         beta, proto_list, device):
    """Evaluate query/gallery cosine scores (minus optional static bias) via official metrics.py."""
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
            qv = q_vecs_by_cat[cat].to(device, dtype=torch.float32)
            g_entry = gal_vecs_by_cat[cat]
            names = g_dict[cat]
            pos = {n: i for i, n in enumerate(names)}
            if names == g_entry["names"]:
                gv = g_entry["vec"].to(device, dtype=torch.float32)
                bias = bias_by_cat[cat].to(device, dtype=torch.float32) if bias_by_cat is not None else None
            else:
                take = torch.tensor([g_entry["pos"][n] for n in names], dtype=torch.long)
                gv = g_entry["vec"][take].to(device, dtype=torch.float32)
                bias = bias_by_cat[cat][take].to(device, dtype=torch.float32) if bias_by_cat is not None else None

            scores = qv @ gv.t()
            if bias is not None and beta > 0.0:
                scores = scores - float(beta) * bias.unsqueeze(0)
            scores_np = scores.cpu().numpy()
            for local_i, qi in enumerate(q_idx):
                records.append(
                    rank_query(
                        bench.queries[qi],
                        names,
                        scores_np[local_i],
                        pos,
                        mask_reference=mask_ref,
                    )
                )
        rep = summarize(bench.dataset, records)
        results[pname] = {
            "primary": round(primary_metric(bench.dataset, rep["metrics"]), 2),
            "metrics": {k: round(float(v), 2) for k, v in rep["metrics"].items()},
        }
    return results


def compute_unmasked_ref_top1(bench, q_vecs_by_cat, gal_vecs_by_cat, device):
    """Measure how often the unmodified reference image itself ranks #1 when unmasked."""
    total = 0
    ref_top1 = 0
    ref_beats_tgt = 0
    for cat in dict.fromkeys(q.category for q in bench.queries):
        q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
        qv = q_vecs_by_cat[cat].to(device, dtype=torch.float32)
        g_entry = gal_vecs_by_cat[cat]
        gv = g_entry["vec"].to(device, dtype=torch.float32)
        pos = g_entry["pos"]
        scores = (qv @ gv.t()).cpu().numpy()
        top1 = scores.argmax(axis=1)
        for local_i, qi in enumerate(q_idx):
            q = bench.queries[qi]
            r_idx = pos[q.reference]
            t_idx = pos[q.target]
            if r_idx == t_idx:
                continue
            total += 1
            if int(top1[local_i]) == r_idx:
                ref_top1 += 1
            if float(scores[local_i, r_idx]) >= float(scores[local_i, t_idx]):
                ref_beats_tgt += 1
    return {
        "n_valid": total,
        "ref_top1_pct": round(100.0 * ref_top1 / max(1, total), 2),
        "ref_beats_tgt_pct": round(100.0 * ref_beats_tgt / max(1, total), 2),
    }


@contextmanager
def patch_composer_mode(model, mode):
    """Temporarily ablate one internal composer path (zero-training audit)."""
    comp = model.composer
    orig_add_erase = comp.add_erase
    orig_pr_fwd = comp.patch_reader.forward
    orig_xattn_fwd = comp.xattn.forward
    try:
        if mode == "no_add_erase":
            comp.add_erase = False
        elif mode == "no_patch_reader":
            comp.patch_reader.forward = lambda f_ref_ctx, f_mod, spatial_256, patch_mask: f_ref_ctx
        elif mode == "no_word_xattn":
            comp.xattn.forward = lambda q, k, v, **kw: (torch.zeros_like(q), None)
        yield
    finally:
        comp.add_erase = orig_add_erase
        comp.patch_reader.forward = orig_pr_fwd
        comp.xattn.forward = orig_xattn_fwd


def mask_visual_slots(f_vis, mode):
    if mode == "drop_glob_slots":
        out = f_vis.clone()
        out[:, 0:4, :] = 0.0
        return out
    if mode == "drop_cpatch_slots":
        out = f_vis.clone()
        out[:, 4:8, :] = 0.0
        return out
    if mode == "drop_cvalue_slots":
        out = f_vis.clone()
        out[:, 8:12, :] = 0.0
        return out
    return f_vis


@torch.inference_mode()
def encode_v4_base_single_pass(model, bench, store, device, batch_size, num_workers):
    """Run CLIP vision ONCE for gallery and ONCE for queries, producing all 7 audit variants."""
    union_gal = (
        bench.index_galleries
        if (bench.dataset == "fashioniq" and bench.index_galleries)
        else bench.galleries
    )
    unique_rows = sorted({store.row_of[n] for names in union_gal.values() for n in names})
    row_to_pos = {r: i for i, r in enumerate(unique_rows)}

    # 1) Single-pass gallery encoding for full + 3 slot-drop variants.
    gal_modes = ("full",) + SLOT_DROP_MODES
    g_chunks = {m: [] for m in gal_modes}
    ds_g = OnlineImageRowDataset(store, bench.image_paths, unique_rows)
    ld_g = DataLoader(
        ds_g, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    for batch in tqdm(ld_g, desc=f"v4_base gallery ({bench.dataset})", leave=False):
        px = batch["pixel"].to(device, dtype=torch.bfloat16, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            g_glob, g_patch, g_val = model.clip.encode_images_online(px)
            f_vis, g_out = model.visual(g_glob, g_patch, g_val, return_spatial=False)
            for m in gal_modes:
                fv = mask_visual_slots(f_vis, m)
                emb, _ = model.composer.encode_gallery(fv, g_out)
                g_chunks[m].append(F.normalize(emb.float(), dim=-1).cpu())

    gal_by_mode = {}
    for m in gal_modes:
        g_all = torch.cat(g_chunks[m], dim=0)
        gal_by_mode[m] = {}
        for cat, names in union_gal.items():
            take = torch.tensor([row_to_pos[store.row_of[n]] for n in names], dtype=torch.long)
            gal_by_mode[m][cat] = {
                "names": names,
                "pos": {n: i for i, n in enumerate(names)},
                "vec": g_all[take],
            }

    # 2) Single-pass query encoding for all 7 audit modes (CLIP vision + text run ONCE per batch).
    q_chunks = {m: [] for m in ALL_AUDIT_MODES}
    ref_rows = [store.row_of[q.reference] for q in bench.queries]
    ds_q = OnlineImageRowDataset(store, bench.image_paths, ref_rows)
    ld_q = DataLoader(
        ds_q, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    offset = 0
    for batch in tqdm(ld_q, desc=f"v4_base queries ({bench.dataset})", leave=False):
        bs = batch["pixel"].shape[0]
        caps = [bench.queries[offset + i].caption for i in range(bs)]
        offset += bs
        px = batch["pixel"].to(device, dtype=torch.bfloat16, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r_glob, r_patch, r_val = model.clip.encode_images_online(px)
            text_words, text_mask, text_eos = model.clip.encode_text(caps, device)
            f_ref, g_out, sp256, pmask = model.visual(
                r_glob, r_patch, r_val, return_spatial=True
            )
            f_mod = model.text_enc(text_eos, text_words, text_mask)

            for m in QUERY_ONLY_MODES:
                with patch_composer_mode(model, m):
                    qv, _, _ = model.composer.compose_query(
                        f_ref, g_out, sp256, pmask, f_mod, text_words, text_mask, text_eos
                    )
                q_chunks[m].append(F.normalize(qv.float(), dim=-1).cpu())

            for m in SLOT_DROP_MODES:
                fr = mask_visual_slots(f_ref, m)
                qv, _, _ = model.composer.compose_query(
                    fr, g_out, sp256, pmask, f_mod, text_words, text_mask, text_eos
                )
                q_chunks[m].append(F.normalize(qv.float(), dim=-1).cpu())

    q_by_mode = {}
    for m in ALL_AUDIT_MODES:
        q_all = torch.cat(q_chunks[m], dim=0)
        q_by_mode[m] = {}
        for cat in dict.fromkeys(q.category for q in bench.queries):
            q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
            q_by_mode[m][cat] = q_all[q_idx]

    return q_by_mode, gal_by_mode


@torch.inference_mode()
def encode_train_query_bank(model, args, dataset, categories, use_dict, device, max_size=4096):
    """Encode up to `max_size` train queries per category once (seed=42, zero val/test leakage)."""
    tr_bench = load_split(
        args.data_root, dataset, "train", 0, show_progress=False, combiner_text=use_dict
    )
    tr_store = V2SplitStore(args.assets_root, dataset, "train", need_clip_cache=False)
    rng = np.random.default_rng(args.seed)

    pool_idx_by_cat = {}
    chosen = set()
    for cat in sorted(categories):
        c_all = [i for i, q in enumerate(tr_bench.queries) if q.category == cat]
        if not c_all:
            raise ValueError(f"No train queries for category {cat!r} in {dataset}.")
        n_c = min(int(max_size), len(c_all))
        picked = rng.choice(c_all, size=n_c, replace=False).tolist()
        pool_idx_by_cat[cat] = picked
        chosen.update(picked)

    unique_idx = sorted(chosen)
    pos_map = {orig_i: pos for pos, orig_i in enumerate(unique_idx)}
    sub_queries = [tr_bench.queries[i] for i in unique_idx]
    ref_rows = [tr_store.row_of[q.reference] for q in sub_queries]
    ds = OnlineImageRowDataset(tr_store, tr_bench.image_paths, ref_rows)
    ld = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True
    )
    chunks = []
    offset = 0
    for batch in tqdm(ld, desc=f"Train bank ({dataset})", leave=False):
        bs = batch["pixel"].shape[0]
        caps = [sub_queries[offset + i].caption for i in range(bs)]
        offset += bs
        px = batch["pixel"].to(device, dtype=torch.bfloat16, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            qv, _ = model.encode_query_batch(caps, ref_pixel=px, return_edit_dir=False)
        chunks.append(F.normalize(qv.float(), dim=-1).cpu())
    bank_all = torch.cat(chunks, dim=0)

    bank_by_cat = {}
    for cat, orig_indices in pool_idx_by_cat.items():
        pos = torch.tensor([pos_map[i] for i in orig_indices], dtype=torch.long)
        bank_by_cat[cat] = bank_all[pos]
    return bank_by_cat


@torch.inference_mode()
def compute_dual_log_partition(bank_by_cat, gal_by_cat, tau, device, n_sub=None):
    """Compute (1/tau) * (logsumexp(tau * B @ V^T) - log(N)) per gallery vector."""
    bias_by_cat = {}
    for cat, g in gal_by_cat.items():
        b_q = bank_by_cat[cat]
        if n_sub is not None and n_sub < b_q.shape[0]:
            b_q = b_q[:n_sub]
        b_q = b_q.to(device, dtype=torch.float32)
        g_vec = g["vec"].to(device, dtype=torch.float32)
        n_b = b_q.shape[0]
        sim = b_q @ g_vec.t()
        bias_by_cat[cat] = (
            (torch.logsumexp(sim * float(tau), dim=0) - math.log(n_b)) / float(tau)
        ).cpu()
    return bias_by_cat


@torch.inference_mode()
def encode_images_clip_layers(clip_tower, store, image_paths, unique_rows, ref_row_set, device,
                              batch_size, num_workers, desc):
    """Memory-safe single-pass extraction of V31 CLS, V32 CLS, cpatch, and last-attn cvalue via hooks."""
    ds = OnlineImageRowDataset(store, image_paths, unique_rows)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    proj = clip_tower.model.visual_projection
    post_ln = clip_tower.model.vision_model.post_layernorm
    layers = clip_tower.model.vision_model.encoder.layers
    v31_mod = layers[-2]
    v_proj_mod = layers[-1].self_attn.v_proj

    out_cls, out_v31, out_patch_mean, out_val_mean = [], [], [], []
    ref_val_tokens = {}
    capture = {}

    def hook_v31(_module, _inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        capture["v31_cls"] = hs[:, 0, :].detach()

    def hook_vproj(_module, _inputs, output):
        capture["value"] = output.detach()

    h1 = v31_mod.register_forward_hook(hook_v31)
    h2 = v_proj_mod.register_forward_hook(hook_vproj)
    offset = 0
    try:
        for batch in tqdm(loader, desc=desc, leave=False):
            bs = batch["pixel"].shape[0]
            batch_rows = unique_rows[offset : offset + bs]
            offset += bs
            px = batch["pixel"].to(device, dtype=torch.bfloat16, non_blocking=True)
            capture.clear()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                vis_out = clip_tower.model.vision_model(pixel_values=px)
                hidden = vis_out.last_hidden_state
                pooled_row = (
                    vis_out.pooler_output
                    if vis_out.pooler_output is not None
                    else hidden[:, 0, :]
                )
                v31_cls_raw = post_ln(capture["v31_cls"])
                patch_tok = hidden[:, 1:, :]
                val_tok = capture["value"][:, 1:, :]

                g_cls = F.normalize(proj(pooled_row).float(), dim=-1)
                g_v31 = F.normalize(proj(v31_cls_raw).float(), dim=-1)
                p_proj = F.normalize(proj(patch_tok).float(), dim=-1)
                v_proj_t = F.normalize(proj(val_tok).float(), dim=-1)

                p_mean = F.normalize(p_proj.mean(dim=1), dim=-1)
                v_mean = F.normalize(v_proj_t.mean(dim=1), dim=-1)

            out_cls.append(g_cls.cpu())
            out_v31.append(g_v31.cpu())
            out_patch_mean.append(p_mean.cpu())
            out_val_mean.append(v_mean.cpu())
            v_half = v_proj_t.half().cpu()
            for local_i, r_id in enumerate(batch_rows):
                if r_id in ref_row_set:
                    ref_val_tokens[r_id] = v_half[local_i]
    finally:
        h1.remove()
        h2.remove()

    return {
        "cls": torch.cat(out_cls, dim=0),
        "v31_cls": torch.cat(out_v31, dim=0),
        "cpatch_mean": torch.cat(out_patch_mean, dim=0),
        "cvalue_mean": torch.cat(out_val_mean, dim=0),
        "ref_cvalue_tokens": ref_val_tokens,
    }


@torch.inference_mode()
def encode_captions_clip(clip_tower, captions, device, batch_size):
    chunks = []
    for s in range(0, len(captions), batch_size):
        sub = captions[s : s + batch_size]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, _, eos = clip_tower.encode_text(sub, device)
        chunks.append(F.normalize(eos.float(), dim=-1).cpu())
    return torch.cat(chunks, dim=0)


def run_prepooling_latent_probe(label, clip_tower, bench, store, device,
                                batch_size, num_workers):
    """Measure pre-pooling latent visual knowledge (CLS vs V31 vs cpatch vs cvalue) with zero training."""
    union_gal = (
        bench.index_galleries
        if (bench.dataset == "fashioniq" and bench.index_galleries)
        else bench.galleries
    )
    ref_row_set = {store.row_of[q.reference] for q in bench.queries}
    unique_rows = sorted(
        {store.row_of[n] for names in union_gal.values() for n in names} | ref_row_set
    )
    row_to_pos = {r: i for i, r in enumerate(unique_rows)}

    feats = encode_images_clip_layers(
        clip_tower,
        store,
        bench.image_paths,
        unique_rows,
        ref_row_set,
        device,
        batch_size,
        num_workers,
        desc=f"{label} vision ({bench.dataset})",
    )
    txt_eos = encode_captions_clip(
        clip_tower, [q.caption for q in bench.queries], device, batch_size
    )

    proto_list = active_protocols(bench.dataset, "both")
    probe_out = {}

    for feat_key in ("cls", "v31_cls", "cpatch_mean", "cvalue_mean"):
        img_mat = feats[feat_key]
        gal_by_cat = {}
        for cat, names in union_gal.items():
            take = torch.tensor([row_to_pos[store.row_of[n]] for n in names], dtype=torch.long)
            gal_by_cat[cat] = {
                "names": names,
                "pos": {n: i for i, n in enumerate(names)},
                "vec": img_mat[take],
            }
        q_by_cat = {}
        for cat in dict.fromkeys(q.category for q in bench.queries):
            q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
            r_take = torch.tensor(
                [row_to_pos[store.row_of[bench.queries[i].reference]] for i in q_idx],
                dtype=torch.long,
            )
            q_by_cat[cat] = F.normalize(img_mat[r_take] + txt_eos[q_idx], dim=-1)
        res = eval_scores_official(bench, q_by_cat, gal_by_cat, None, 0.0, proto_list, device)
        self_trap = compute_unmasked_ref_top1(bench, q_by_cat, gal_by_cat, device)
        probe_out[feat_key] = {"protocols": res, "unmasked_self": self_trap}

    val_mean = feats["cvalue_mean"]
    gal_val = {}
    for cat, names in union_gal.items():
        take = torch.tensor([row_to_pos[store.row_of[n]] for n in names], dtype=torch.long)
        gal_val[cat] = {
            "names": names,
            "pos": {n: i for i, n in enumerate(names)},
            "vec": val_mean[take],
        }
    ref_val_toks = feats["ref_cvalue_tokens"]
    for mode_name, temp in (
        ("cvalue_txt_complement_t10", -10.0),
        ("cvalue_txt_aligned_t10", 10.0),
    ):
        q_by_cat = {}
        for cat in dict.fromkeys(q.category for q in bench.queries):
            q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
            q_chunks = []
            for s in range(0, len(q_idx), batch_size):
                sub = q_idx[s : s + batch_size]
                tok = torch.stack(
                    [ref_val_toks[store.row_of[bench.queries[i].reference]] for i in sub],
                    dim=0,
                ).to(device, dtype=torch.float32)
                tv = txt_eos[sub].to(device, dtype=torch.float32)
                aff = torch.einsum("bpd,bd->bp", tok, tv)
                w = torch.softmax(temp * aff, dim=-1)
                r_local = F.normalize(torch.einsum("bp,bpd->bd", w, tok), dim=-1)
                q_chunks.append(F.normalize(r_local + tv, dim=-1).cpu())
            q_by_cat[cat] = torch.cat(q_chunks, dim=0)
        res = eval_scores_official(bench, q_by_cat, gal_val, None, 0.0, proto_list, device)
        probe_out[mode_name] = {"protocols": res}

    return probe_out


def verify_one_dataset(dataset, args, device):
    t0 = time.perf_counter()
    runs = DEFAULT_RUNS[dataset]
    v4_ckpt = args.runs_root / dataset / runs["v4_base"] / "train" / "best.pt"
    plain_ckpt = args.runs_root / dataset / runs["plain"] / "train" / "best.pt"

    # Stage 1: v4_base (single GPU resident model at a time)
    model_v4, meta_v4 = load_v2_checkpoint(v4_ckpt, args.clip_path, device)
    use_dict = bool(meta_v4.get("use_dict", True))
    tau_train = float(model_v4.scale.detach().float().item())

    bench = load_split(
        args.data_root, dataset, "val", 0, show_progress=False, combiner_text=use_dict
    )
    store = V2SplitStore(args.assets_root, dataset, "val", need_clip_cache=False)
    proto_list = active_protocols(dataset, "both")

    print(
        f"\n================ [{dataset.upper()}] tau_train={tau_train:.4f} (use_dict={use_dict}) ================",
        flush=True,
    )
    q_by_mode, gal_by_mode = encode_v4_base_single_pass(
        model_v4, bench, store, device, args.batch_size, args.num_workers
    )
    bank_v4 = encode_train_query_bank(
        model_v4, args, dataset, gal_by_mode["full"].keys(), use_dict, device, max_size=4096
    )
    del model_v4
    gc.collect()
    torch.cuda.empty_cache()

    q_full = q_by_mode["full"]
    gal_full = gal_by_mode["full"]

    dual_results = {}
    dual_results["raw_cosine"] = eval_scores_official(
        bench, q_full, gal_full, None, 0.0, proto_list, device
    )
    dual_results["manual_qb_tau14_b0p5"] = eval_scores_official(
        bench,
        q_full,
        gal_full,
        compute_dual_log_partition(bank_v4, gal_full, tau=14.0, device=device, n_sub=4096),
        0.50,
        proto_list,
        device,
    )
    for n_b in (512, 1024, 2048, 4096):
        bias_n = compute_dual_log_partition(bank_v4, gal_full, tau=tau_train, device=device, n_sub=n_b)
        dual_results[f"exact_dual_tau_train_N{n_b}"] = eval_scores_official(
            bench, q_full, gal_full, bias_n, 0.50, proto_list, device
        )
    v4_self_raw = compute_unmasked_ref_top1(bench, q_full, gal_full, device)

    exact_bias_4096 = compute_dual_log_partition(bank_v4, gal_full, tau=tau_train, device=device, n_sub=4096)
    internal_audit = {
        "full_exact_dual": dual_results["exact_dual_tau_train_N4096"],
        "full_raw_cosine": dual_results["raw_cosine"],
    }
    for mode in ("no_add_erase", "no_patch_reader", "no_word_xattn"):
        internal_audit[f"{mode}_dual"] = eval_scores_official(
            bench, q_by_mode[mode], gal_full, exact_bias_4096, 0.50, proto_list, device
        )
    for mode in SLOT_DROP_MODES:
        internal_audit[f"{mode}_raw"] = eval_scores_official(
            bench, q_by_mode[mode], gal_by_mode[mode], None, 0.0, proto_list, device
        )
    del q_by_mode, gal_by_mode, bank_v4
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 2: 100% frozen pretrained CLIP-ViT-H/14
    frozen_clip = ClipTower(args.clip_path, need_text=True, need_vision=True).to(device).eval()
    frozen_probe = run_prepooling_latent_probe(
        "frozen_clip", frozen_clip, bench, store, device, args.batch_size, args.num_workers
    )
    del frozen_clip
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 3: fine-tuned Plain CLIP-ViT-H/14
    model_plain, _ = load_v2_checkpoint(plain_ckpt, args.clip_path, device)
    plain_probe = run_prepooling_latent_probe(
        "plain_ft_clip", model_plain.clip, bench, store, device, args.batch_size, args.num_workers
    )
    del model_plain
    gc.collect()
    torch.cuda.empty_cache()

    elapsed = round(time.perf_counter() - t0, 1)
    report = {
        "dataset": dataset,
        "v4_base_run": runs["v4_base"],
        "plain_run": runs["plain"],
        "use_dict": use_dict,
        "tau_train": round(tau_train, 4),
        "v4_base_unmasked_self_raw": v4_self_raw,
        "dual_gibbs_scoring": dual_results,
        "v4_base_internal_knockout": internal_audit,
        "frozen_clip_prepooling_probe": frozen_probe,
        "plain_ft_clip_prepooling_probe": plain_probe,
        "elapsed_sec": elapsed,
    }
    print(f"Done [{dataset}] in {elapsed}s", flush=True)
    return report


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")

    if args.clean and args.output_root.exists():
        shutil.rmtree(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    summary = {}
    for ds in datasets:
        out_file = args.output_root / f"{ds}.json"
        if out_file.is_file() and not args.clean:
            print(f"Reusing cached {out_file}", flush=True)
            summary[ds] = json.loads(out_file.read_text(encoding="utf-8"))
            continue
        rep = verify_one_dataset(ds, args, device)
        write_json(out_file, rep)
        summary[ds] = rep

    write_json(args.output_root / "summary.json", summary)

    print("\n==================== STEP 1 VERIFICATION SUMMARY ====================", flush=True)
    for ds, rep in summary.items():
        print(
            f"\n[{ds.upper()}] tau_train={rep['tau_train']} | "
            f"v4_base unmasked ref@1={rep['v4_base_unmasked_self_raw']['ref_top1_pct']}%",
            flush=True,
        )
        print("  -- Exact Dual Gibbs Scoring --", flush=True)
        for k, v in rep["dual_gibbs_scoring"].items():
            p_str = " | ".join(f"{pk}={pv['primary']:.2f}" for pk, pv in v.items())
            print(f"    {k:28s}: {p_str}", flush=True)
        print("  -- v4_base Internal Zero-Training Knockouts --", flush=True)
        for k, v in rep["v4_base_internal_knockout"].items():
            p_str = " | ".join(f"{pk}={pv['primary']:.2f}" for pk, pv in v.items())
            print(f"    {k:28s}: {p_str}", flush=True)
        print("  -- Pre-Pooling Latent Probe (Frozen CLIP vs Fine-Tuned Plain CLIP) --", flush=True)
        for tag, key in (("Frozen", "frozen_clip_prepooling_probe"), ("PlainFT", "plain_ft_clip_prepooling_probe")):
            for fk, fv in rep[key].items():
                p_str = " | ".join(f"{pk}={pv['primary']:.2f}" for pk, pv in fv["protocols"].items())
                self_s = f" | ref@1={fv['unmasked_self']['ref_top1_pct']}%" if "unmasked_self" in fv else ""
                print(f"    {tag:7s} {fk:26s}: {p_str}{self_s}", flush=True)


if __name__ == "__main__":
    main()
