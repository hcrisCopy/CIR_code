"""Step 0 minimal falsification probe for DINOv3 Keep-vs-Edit spatial oracle & dual-space teacher.

Tests three falsifiable questions on already-extracted offline caches (zero ViT forward pass):

  Part 1 (Oracle Geometry):
    Does frozen DINOv3 dense patch matching p_i* = max_j cos(d_r^i, d_t^j) produce spatially
    selective keep/edit maps (non-trivial intra-image variance) and separate true targets from
    hard negatives better than CLIP patch matching?

  Part 2 (Causal Retrieval Headroom):
    In zero-shot CLIP retrieval, does replacing uniform reference patches with DINOv3-kept
    patches (weighted by softmax(p_i*/T)) outperform uniform, randomly-permuted, and inverted
    (1 - p_i*) masks? Tests both FashionIQ (standard + combiner) and CIRR (val + subset).

  Part 3 (Learnability + Caption-Shuffled Control):
    Can a lightweight gate g(I_r, T) trained ONLY on the train split predict held-out val p_i*
    without seeing I_t? Crucially compares g(I_r, T_true) against g(I_r, T_shuffled) to separate
    caption-conditioned edit localization from image-only foreground/background priors.

  Part 4 (Dual-Space Soft Teacher Check):
    Does blending CLIP and DINOv3 target-target affinity yield cleaner soft neighbors (higher
    CIRR visual-group precision / FashionIQ same-category precision) than CLIP-only affinity?

Outputs JSON summary to ../CIR_data/analysis/probe_keep_edit/<dataset>/.

Example (run from CIR_code/):
  python probes/probe_keep_edit.py --dataset fashioniq
  python probes/probe_keep_edit.py --dataset cirr
"""

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import assets
from backbone import ClipTower
from data import load_split
from metrics import rank_query, summarize
from runtime import write_json
from spec import CLIP_GRID, DINO_GRID


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--val-queries", type=int, default=1500,
                        help="Max val queries for Parts 1-3 (0 = all).")
    parser.add_argument("--train-queries", type=int, default=4000,
                        help="Train queries for Part 3 lightweight learnability probe.")
    parser.add_argument("--mask-temp", type=float, default=0.10,
                        help="Softmax temperature on p_i* for Part 2 causal intervention.")
    parser.add_argument("--text-scale", type=float, default=1.0,
                        help="Text weight alpha in zero-shot ref + alpha * text.")
    parser.add_argument("--probe-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--clip-path", type=Path,
                        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_split_tables(assets_root, dataset, split):
    """Open global, value and raw memmaps with strict index alignment."""
    g_dir = assets.split_dir(assets_root, dataset, "global", split)
    v_dir = assets.split_dir(assets_root, dataset, "value", split)
    r_dir = assets.split_dir(assets_root, dataset, "raw", split)

    g_ids = assets.read_index(g_dir)
    v_ids = assets.read_index(v_dir)
    r_ids = assets.read_index(r_dir)
    if not (g_ids == v_ids == r_ids):
        raise ValueError(f"Index mismatch across global/value/raw for {dataset}/{split}.")
    n = len(g_ids)
    return {
        "ids": g_ids,
        "row_of": assets.row_of(g_ids),
        "global": assets.open_rows(g_dir, "global", n),
        "cls": assets.open_rows(g_dir, "cls", n),
        "cvalue": assets.open_rows(v_dir, "cvalue", n),
        "cpatch": assets.open_rows(r_dir, "cpatch", n),
        "dpatch_mid": assets.open_rows(r_dir, "dpatch_mid", n),
        "dpatch_last": assets.open_rows(r_dir, "dpatch_last", n),
    }


def downsample_dino_to_clip(dpatch):
    """Resize DINOv3 patches [B, 441, D] (21x21) onto CLIP's 16x16 grid [B, 256, D] (unit)."""
    b, n_tok, d = dpatch.shape
    if n_tok != DINO_GRID * DINO_GRID:
        raise ValueError(f"Expected {DINO_GRID * DINO_GRID} DINO tokens, got {n_tok}.")
    grid = dpatch.float().transpose(1, 2).reshape(b, d, DINO_GRID, DINO_GRID)
    resized = F.interpolate(grid, size=(CLIP_GRID, CLIP_GRID), mode="bilinear", align_corners=False)
    tokens = resized.flatten(2).transpose(1, 2)
    return F.normalize(tokens, dim=-1)


def max_match_oracle(ref_tok, tgt_tok):
    """p_i* = max_j cos(ref_i, tgt_j), shape [B, N]. Both inputs must be unit-normalized."""
    sim = torch.bmm(ref_tok, tgt_tok.transpose(1, 2))
    return sim.max(dim=-1).values


def same_pos_oracle(ref_tok, tgt_tok):
    """Same-grid cosine cos(ref_i, tgt_i), shape [B, N]."""
    return (ref_tok * tgt_tok).sum(dim=-1)


def batch_auroc(scores, labels):
    """Exact rank-based AUROC per row of [B, N] where labels is bool [B, N]."""
    out = []
    sc_np = scores.detach().cpu().numpy()
    lb_np = labels.detach().cpu().numpy().astype(bool)
    for s, y in zip(sc_np, lb_np):
        pos = s[y]
        neg = s[~y]
        if len(pos) == 0 or len(neg) == 0:
            continue
        merged = np.concatenate([pos, neg])
        ranks = np.argsort(np.argsort(merged)) + 1.0
        auc = (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))
        out.append(float(auc))
    return float(np.mean(out)) if out else float("nan")


def batch_pearson(x, y):
    """Mean per-image Pearson correlation across patches [B, N]."""
    x0 = x - x.mean(dim=-1, keepdim=True)
    y0 = y - y.mean(dim=-1, keepdim=True)
    denom = (x0.norm(dim=-1) * y0.norm(dim=-1)).clamp_min(1e-8)
    return float(((x0 * y0).sum(dim=-1) / denom).mean().item())


@torch.inference_mode()
def encode_captions(clip, captions, device, batch_size=256):
    """Encode captions into unit pooled EOS vectors [Q, D] and per-token [Q, T_max, D] + mask."""
    eos_list = []
    word_list = []
    mask_list = []
    max_t = 0
    for i in range(0, len(captions), batch_size):
        word, mask, eos = clip.encode_text(captions[i:i + batch_size], device)
        eos_list.append(eos.float().cpu())
        word_list.append(word.float().cpu())
        mask_list.append(mask.cpu())
        max_t = max(max_t, word.shape[1])
    padded_words = []
    padded_masks = []
    for w, m in zip(word_list, mask_list):
        if w.shape[1] < max_t:
            pad_n = max_t - w.shape[1]
            w = F.pad(w, (0, 0, 0, pad_n))
            m = F.pad(m, (0, pad_n), value=False)
        padded_words.append(w)
        padded_masks.append(m)
    return torch.cat(eos_list, dim=0), torch.cat(padded_words, dim=0), torch.cat(padded_masks, dim=0)


def eval_retrieval(bench, queries, query_vecs, gal_global_all, row_of, device):
    """Evaluate query vectors [Q, D] against full CLIP global galleries."""
    results = {}
    if bench.dataset == "fashioniq":
        protos = [("standard", bench.index_galleries, False), ("combiner", bench.galleries, True)]
    else:
        protos = [("cirr", bench.galleries, True)]

    for pname, g_dict, mask_ref in protos:
        records = []
        for cat in dict.fromkeys(q.category for q in queries):
            names = g_dict[cat]
            pos = {name: idx for idx, name in enumerate(names)}
            g_rows = [row_of[n] for n in names]
            g_vec = gal_global_all[g_rows].to(device)

            q_idx = [i for i, q in enumerate(queries) if q.category == cat]
            q_vec = query_vecs[q_idx].to(device)
            scores = (q_vec @ g_vec.t()).cpu()
            for local_i, qi in enumerate(q_idx):
                records.append(rank_query(queries[qi], names, scores[local_i], pos, mask_reference=mask_ref))
        results[pname] = summarize(bench.dataset, records)["metrics"]
    return results


def part1_and_part2(bench, val_tbl, queries, text_eos, text_words, text_masks, args, device):
    """Part 1: Oracle geometry stats. Part 2: Causal retrieval intervention."""
    row_of = val_tbl["row_of"]
    gal_global = F.normalize(torch.from_numpy(np.array(val_tbl["global"], dtype=np.float32)), dim=-1)
    n_q = len(queries)

    # Pre-find 1 hard negative per query: top-1 CLIP neighbor of ref (excluding ref & target).
    hard_neg_rows = np.empty(n_q, dtype=np.int64)
    g_map = bench.index_galleries if bench.dataset == "fashioniq" else bench.galleries
    gal_global_dev = gal_global.to(device)
    cat_cache = {}
    for cat, names in g_map.items():
        g_rows = torch.tensor([row_of[n] for n in names], dtype=torch.long)
        cat_cache[cat] = (g_rows, gal_global_dev[g_rows.to(device)])
    for i, q in enumerate(queries):
        ref_r, tgt_r = row_of[q.reference], row_of[q.target]
        if bench.dataset == "cirr":
            negs = [n for n in q.group if n not in (q.reference, q.target)]
            n_rows = torch.tensor([row_of[n] for n in negs], dtype=torch.long)
            sims = gal_global_dev[n_rows.to(device)] @ gal_global_dev[ref_r]
            hard_neg_rows[i] = int(n_rows[int(sims.argmax().item())].item())
        else:
            g_rows, g_vec = cat_cache[q.category]
            sims = g_vec @ gal_global_dev[ref_r]
            sims = sims.masked_fill(((g_rows == ref_r) | (g_rows == tgt_r)).to(device), -1e9)
            hard_neg_rows[i] = int(g_rows[int(sims.argmax().item())].item())

    # Accumulators for Part 1 stats & Part 2 intervention query embeddings.
    stats = {k: [] for k in (
        "dino_last_std", "dino_last_p10", "dino_last_p50", "dino_last_p90",
        "dino_last_pos_mean", "dino_last_neg_mean",
        "dino_mid_std", "dino_mid_pos_mean", "dino_mid_neg_mean",
        "clip_patch_std", "clip_patch_pos_mean", "clip_patch_neg_mean",
        "zs_corr_eos_edit", "zs_corr_word_edit",
    )}

    qvecs = {k: torch.zeros(n_q, gal_global.shape[1], dtype=torch.float32) for k in (
        "zs_global",
        "zs_uniform_cvalue",
        "oracle_keep_dino_last",
        "oracle_keep_dino_mid",
        "oracle_keep_clip",
        "oracle_edit_dino_last",
        "random_perm_dino_last",
        "blend_global_keep_dino_last",
        "blend_global_edit_dino_last",
        "blend_global_rand_dino_last",
    )}

    rng = torch.Generator(device=device)
    rng.manual_seed(args.seed)
    alpha = args.text_scale
    temp = args.mask_temp

    for start in tqdm(range(0, n_q, args.batch_size), desc="Parts 1-2 (oracle & intervention)"):
        end = min(start + args.batch_size, n_q)
        batch_q = queries[start:end]
        r_idx = np.array([row_of[q.reference] for q in batch_q], dtype=np.int64)
        t_idx = np.array([row_of[q.target] for q in batch_q], dtype=np.int64)
        n_idx = hard_neg_rows[start:end]

        ref_g = F.normalize(torch.from_numpy(np.array(val_tbl["global"][r_idx], dtype=np.float32)).to(device), dim=-1)
        ref_cv = F.normalize(torch.from_numpy(np.array(val_tbl["cvalue"][r_idx], dtype=np.float32)).to(device), dim=-1)
        ref_cp = F.normalize(torch.from_numpy(np.array(val_tbl["cpatch"][r_idx], dtype=np.float32)).to(device), dim=-1)
        tgt_cp = F.normalize(torch.from_numpy(np.array(val_tbl["cpatch"][t_idx], dtype=np.float32)).to(device), dim=-1)
        neg_cp = F.normalize(torch.from_numpy(np.array(val_tbl["cpatch"][n_idx], dtype=np.float32)).to(device), dim=-1)

        ref_dl = downsample_dino_to_clip(torch.from_numpy(np.array(val_tbl["dpatch_last"][r_idx], dtype=np.float32)).to(device))
        tgt_dl = downsample_dino_to_clip(torch.from_numpy(np.array(val_tbl["dpatch_last"][t_idx], dtype=np.float32)).to(device))
        neg_dl = downsample_dino_to_clip(torch.from_numpy(np.array(val_tbl["dpatch_last"][n_idx], dtype=np.float32)).to(device))

        ref_dm = downsample_dino_to_clip(torch.from_numpy(np.array(val_tbl["dpatch_mid"][r_idx], dtype=np.float32)).to(device))
        tgt_dm = downsample_dino_to_clip(torch.from_numpy(np.array(val_tbl["dpatch_mid"][t_idx], dtype=np.float32)).to(device))
        neg_dm = downsample_dino_to_clip(torch.from_numpy(np.array(val_tbl["dpatch_mid"][n_idx], dtype=np.float32)).to(device))

        p_dl = max_match_oracle(ref_dl, tgt_dl)       # [B, 256]
        p_dl_neg = max_match_oracle(ref_dl, neg_dl)
        p_dm = max_match_oracle(ref_dm, tgt_dm)
        p_dm_neg = max_match_oracle(ref_dm, neg_dm)
        p_cp = max_match_oracle(ref_cp, tgt_cp)
        p_cp_neg = max_match_oracle(ref_cp, neg_cp)

        # Zero-shot CLIP text-patch affinity vs (1 - p_dl) edit signal.
        txt_e = text_eos[start:end].to(device)
        txt_w = text_words[start:end].to(device)
        txt_m = text_masks[start:end].to(device)
        aff_eos = torch.einsum("bnd,bd->bn", ref_cv, txt_e)
        # Exclude BOS (0) and EOS (last valid token) when measuring word-patch alignment.
        w_sim = torch.einsum("bnd,btd->bnt", ref_cv, txt_w)
        valid_content = txt_m.clone()
        valid_content[:, 0] = False
        eos_pos = txt_m.sum(dim=-1) - 1
        valid_content[torch.arange(len(batch_q), device=device), eos_pos] = False
        # Fallback if a caption has zero content tokens (e.g. blank test caption).
        no_content = ~valid_content.any(dim=-1)
        if no_content.any():
            valid_content[no_content] = txt_m[no_content]
        w_sim = w_sim.masked_fill(~valid_content.unsqueeze(1), -1e9)
        aff_word = w_sim.max(dim=-1).values

        stats["dino_last_std"].append(float(p_dl.std(dim=-1).mean().item()))
        stats["dino_last_p10"].append(float(torch.quantile(p_dl, 0.10, dim=-1).mean().item()))
        stats["dino_last_p50"].append(float(torch.quantile(p_dl, 0.50, dim=-1).mean().item()))
        stats["dino_last_p90"].append(float(torch.quantile(p_dl, 0.90, dim=-1).mean().item()))
        stats["dino_last_pos_mean"].append(float(p_dl.mean().item()))
        stats["dino_last_neg_mean"].append(float(p_dl_neg.mean().item()))

        stats["dino_mid_std"].append(float(p_dm.std(dim=-1).mean().item()))
        stats["dino_mid_pos_mean"].append(float(p_dm.mean().item()))
        stats["dino_mid_neg_mean"].append(float(p_dm_neg.mean().item()))

        stats["clip_patch_std"].append(float(p_cp.std(dim=-1).mean().item()))
        stats["clip_patch_pos_mean"].append(float(p_cp.mean().item()))
        stats["clip_patch_neg_mean"].append(float(p_cp_neg.mean().item()))

        stats["zs_corr_eos_edit"].append(batch_pearson(aff_eos, 1.0 - p_dl))
        stats["zs_corr_word_edit"].append(batch_pearson(aff_word, 1.0 - p_dl))

        # Part 2: causal pooling interventions in CLIP cvalue space.
        def pool_weighted(weights):
            return F.normalize(torch.einsum("bn,bnd->bd", weights, ref_cv), dim=-1)

        w_unif = torch.full_like(p_dl, 1.0 / p_dl.shape[1])
        w_keep_dl = torch.softmax(p_dl / temp, dim=-1)
        w_keep_dm = torch.softmax(p_dm / temp, dim=-1)
        w_keep_cp = torch.softmax(p_cp / temp, dim=-1)
        w_edit_dl = torch.softmax((1.0 - p_dl) / temp, dim=-1)
        perm = torch.argsort(torch.rand(p_dl.shape, generator=rng, device=device), dim=-1)
        w_rand_dl = torch.gather(w_keep_dl, 1, perm)

        v_unif = pool_weighted(w_unif)
        v_k_dl = pool_weighted(w_keep_dl)
        v_k_dm = pool_weighted(w_keep_dm)
        v_k_cp = pool_weighted(w_keep_cp)
        v_e_dl = pool_weighted(w_edit_dl)
        v_r_dl = pool_weighted(w_rand_dl)

        qvecs["zs_global"][start:end] = F.normalize(ref_g + alpha * txt_e, dim=-1).cpu()
        qvecs["zs_uniform_cvalue"][start:end] = F.normalize(v_unif + alpha * txt_e, dim=-1).cpu()
        qvecs["oracle_keep_dino_last"][start:end] = F.normalize(v_k_dl + alpha * txt_e, dim=-1).cpu()
        qvecs["oracle_keep_dino_mid"][start:end] = F.normalize(v_k_dm + alpha * txt_e, dim=-1).cpu()
        qvecs["oracle_keep_clip"][start:end] = F.normalize(v_k_cp + alpha * txt_e, dim=-1).cpu()
        qvecs["oracle_edit_dino_last"][start:end] = F.normalize(v_e_dl + alpha * txt_e, dim=-1).cpu()
        qvecs["random_perm_dino_last"][start:end] = F.normalize(v_r_dl + alpha * txt_e, dim=-1).cpu()
        qvecs["blend_global_keep_dino_last"][start:end] = F.normalize(0.5 * ref_g + 0.5 * v_k_dl + alpha * txt_e, dim=-1).cpu()
        qvecs["blend_global_edit_dino_last"][start:end] = F.normalize(0.5 * ref_g + 0.5 * v_e_dl + alpha * txt_e, dim=-1).cpu()
        qvecs["blend_global_rand_dino_last"][start:end] = F.normalize(0.5 * ref_g + 0.5 * v_r_dl + alpha * txt_e, dim=-1).cpu()

    part1_summary = {k: round(float(np.mean(v)), 4) for k, v in stats.items()}
    part1_summary["dino_last_pos_minus_neg"] = round(
        part1_summary["dino_last_pos_mean"] - part1_summary["dino_last_neg_mean"], 4)
    part1_summary["dino_mid_pos_minus_neg"] = round(
        part1_summary["dino_mid_pos_mean"] - part1_summary["dino_mid_neg_mean"], 4)
    part1_summary["clip_patch_pos_minus_neg"] = round(
        part1_summary["clip_patch_pos_mean"] - part1_summary["clip_patch_neg_mean"], 4)

    part2_summary = {}
    for name, qv in qvecs.items():
        part2_summary[name] = eval_retrieval(bench, queries, qv, gal_global, row_of, device)
    return part1_summary, part2_summary


class TinyKeepGate(nn.Module):
    """Minimal gate predicting per-patch keep logits from (CLIP value, DINO patch, text tokens)."""

    def __init__(self, dim=1024, hidden=256):
        super().__init__()
        self.vis_proj = nn.Linear(dim * 2, hidden)
        self.txt_proj = nn.Linear(dim, hidden)
        self.pos_emb = nn.Parameter(torch.zeros(1, CLIP_GRID * CLIP_GRID, hidden))
        nn.init.normal_(self.pos_emb, std=0.02)
        self.attn = nn.MultiheadAttention(hidden, num_heads=4, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, 1),
        )

    def forward(self, ref_cv, ref_dl, text_words, text_mask):
        # ref_cv, ref_dl: [B, 256, 1024]; text_words: [B, T, 1024]; text_mask: [B, T]
        v = self.vis_proj(torch.cat([ref_cv, ref_dl], dim=-1)) + self.pos_emb
        t = self.txt_proj(text_words)
        ctx, _ = self.attn(self.norm(v), t, t, key_padding_mask=~text_mask, need_weights=False)
        return self.head(torch.cat([v, ctx], dim=-1)).squeeze(-1)


def precompute_gate_dataset(tbl, queries, text_words, text_masks, device, batch_size=128):
    """Precompute compact [Q, 256, D] (float16 on CPU) + oracle targets p_i* for fast gate probe."""
    row_of = tbl["row_of"]
    n_q = len(queries)
    cv_all = torch.empty(n_q, 256, 1024, dtype=torch.float16)
    dl_all = torch.empty(n_q, 256, 1024, dtype=torch.float16)
    p_all = torch.empty(n_q, 256, dtype=torch.float32)

    for start in tqdm(range(0, n_q, batch_size), desc="Preparing Part 3 gate tensors"):
        end = min(start + batch_size, n_q)
        batch_q = queries[start:end]
        r_idx = np.array([row_of[q.reference] for q in batch_q], dtype=np.int64)
        t_idx = np.array([row_of[q.target] for q in batch_q], dtype=np.int64)
        ref_cv = F.normalize(torch.from_numpy(np.array(tbl["cvalue"][r_idx], dtype=np.float32)).to(device), dim=-1)
        ref_dl = downsample_dino_to_clip(torch.from_numpy(np.array(tbl["dpatch_last"][r_idx], dtype=np.float32)).to(device))
        tgt_dl = downsample_dino_to_clip(torch.from_numpy(np.array(tbl["dpatch_last"][t_idx], dtype=np.float32)).to(device))
        p_dl = max_match_oracle(ref_dl, tgt_dl)
        cv_all[start:end] = ref_cv.half().cpu()
        dl_all[start:end] = ref_dl.half().cpu()
        p_all[start:end] = p_dl.cpu()
    return cv_all, dl_all, p_all, text_words, text_masks


def part3_learnability(train_tbl, val_tbl, train_queries, val_queries, clip, args, device):
    """Train tiny gate on train split -> evaluate on val split (true caption vs shuffled caption)."""
    _, tr_words, tr_masks = encode_captions(clip, [q.caption for q in train_queries], device)
    _, va_words, va_masks = encode_captions(clip, [q.caption for q in val_queries], device)

    tr_cv, tr_dl, tr_p, tr_w, tr_m = precompute_gate_dataset(train_tbl, train_queries, tr_words, tr_masks, device)
    va_cv, va_dl, va_p, va_w, va_m = precompute_gate_dataset(val_tbl, val_queries, va_words, va_masks, device)

    # Also build an image-only baseline (zero text) to isolate pure visual prior vs caption signal.
    gate = TinyKeepGate().to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=1e-3, weight_decay=1e-2)
    n_tr = len(train_queries)

    for epoch in range(args.probe_epochs):
        gate.train()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, args.batch_size):
            idx = perm[s:s + args.batch_size]
            cv = tr_cv[idx].float().to(device)
            dl = tr_dl[idx].float().to(device)
            w = tr_w[idx].to(device)
            m = tr_m[idx].to(device)
            p = tr_p[idx].to(device)
            # Per-image standardized continuous target + median-split binary target.
            p_z = (p - p.mean(dim=-1, keepdim=True)) / p.std(dim=-1, keepdim=True).clamp_min(1e-4)
            y_bin = (p >= p.median(dim=-1, keepdim=True).values).float()

            logits = gate(cv, dl, w, m)
            loss = F.binary_cross_entropy_with_logits(logits, y_bin) + 0.5 * F.smooth_l1_loss(logits, p_z)
            opt.zero_grad()
            loss.backward()
            opt.step()

    gate.eval()
    n_va = len(val_queries)
    # Deterministic derangement for caption-shuffled control.
    shuf_idx = (torch.arange(n_va) + max(1, n_va // 3)) % n_va

    preds_true, preds_shuf, targets = [], [], []
    with torch.inference_mode():
        for s in range(0, n_va, args.batch_size):
            e = min(s + args.batch_size, n_va)
            cv = va_cv[s:e].float().to(device)
            dl = va_dl[s:e].float().to(device)
            preds_true.append(gate(cv, dl, va_w[s:e].to(device), va_m[s:e].to(device)).cpu())
            si = shuf_idx[s:e]
            preds_shuf.append(gate(cv, dl, va_w[si].to(device), va_m[si].to(device)).cpu())
            targets.append(va_p[s:e])

    pt = torch.cat(preds_true, dim=0)
    ps = torch.cat(preds_shuf, dim=0)
    gt = torch.cat(targets, dim=0)
    y_bin = gt >= gt.median(dim=-1, keepdim=True).values

    # Also measure top-25% kept vs bottom-25% edited AUROC (excluding ambiguous middle band).
    q75 = torch.quantile(gt, 0.75, dim=-1, keepdim=True)
    q25 = torch.quantile(gt, 0.25, dim=-1, keepdim=True)
    extreme_aucs_t, extreme_aucs_s = [], []
    for i in range(n_va):
        hi = gt[i] >= q75[i]
        lo = gt[i] <= q25[i]
        sel = hi | lo
        extreme_aucs_t.append(batch_auroc(pt[i:i + 1, sel], hi[sel].unsqueeze(0)))
        extreme_aucs_s.append(batch_auroc(ps[i:i + 1, sel], hi[sel].unsqueeze(0)))

    auroc_t = batch_auroc(pt, y_bin)
    auroc_s = batch_auroc(ps, y_bin)
    pear_t = batch_pearson(pt, gt)
    pear_s = batch_pearson(ps, gt)

    return {
        "train_queries": n_tr,
        "val_queries": n_va,
        "val_auroc_true_caption": round(auroc_t, 4),
        "val_auroc_shuffled_caption": round(auroc_s, 4),
        "delta_auroc_caption_signal": round(auroc_t - auroc_s, 4),
        "val_extreme_auroc_true": round(float(np.mean(extreme_aucs_t)), 4),
        "val_extreme_auroc_shuffled": round(float(np.mean(extreme_aucs_s)), 4),
        "delta_extreme_auroc_caption": round(float(np.mean(extreme_aucs_t) - np.mean(extreme_aucs_s)), 4),
        "val_pearson_true_caption": round(pear_t, 4),
        "val_pearson_shuffled_caption": round(pear_s, 4),
        "delta_pearson_caption_signal": round(pear_t - pear_s, 4),
    }


def part4_dual_teacher(bench, val_tbl, queries, device):
    """Compare pure CLIP vs DINOv3 vs CLIP+DINO target-target neighbor purity (for L_klp)."""
    row_of = val_tbl["row_of"]
    g_clip = F.normalize(torch.from_numpy(np.array(val_tbl["global"], dtype=np.float32)).to(device), dim=-1)
    g_dino = F.normalize(torch.from_numpy(np.array(val_tbl["cls"], dtype=np.float32)).to(device), dim=-1)

    if bench.dataset == "cirr":
        # Measure fraction of top-5 gallery neighbors of target that belong to the same CIRR visual group!
        names = bench.galleries["cirr"]
        pos = {n: i for i, n in enumerate(names)}
        g_rows = torch.tensor([row_of[n] for n in names], dtype=torch.long, device=device)
        gc = g_clip[g_rows]
        gd = g_dino[g_rows]

        out = {}
        for mode, wc, wd in (("clip_only", 1.0, 0.0), ("dino_only", 0.0, 1.0),
                             ("blend_0.7c_0.3d", 0.7, 0.3), ("blend_0.5c_0.5d", 0.5, 0.5)):
            hits5, hits10 = [], []
            for q in queries:
                t_pos = pos[q.target]
                group_set = {pos[n] for n in q.group if n != q.target}
                sim = wc * (gc[t_pos] @ gc.t()) + wd * (gd[t_pos] @ gd.t())
                sim[t_pos] = -1e9
                top10 = torch.topk(sim, 10).indices.cpu().tolist()
                hits5.append(sum(1 for x in top10[:5] if x in group_set) / 5.0)
                hits10.append(sum(1 for x in top10 if x in group_set) / min(len(group_set), 10))
            out[mode] = {
                "group_precision@5": round(float(np.mean(hits5)), 4),
                "group_recall@10": round(float(np.mean(hits10)), 4),
            }
        return out

    # FashionIQ: measure how often target's top-5 neighbors across ALL categories stay in same category
    # AND whether (ref, target) pair rank among target's neighbors is cleaner under CLIP+DINO.
    all_names = sorted({n for names in bench.index_galleries.values() for n in names})
    cat_of = {}
    for cat, names in bench.index_galleries.items():
        for n in names:
            cat_of.setdefault(n, set()).add(cat)
    pos = {n: i for i, n in enumerate(all_names)}
    g_rows = torch.tensor([row_of[n] for n in all_names], dtype=torch.long, device=device)
    gc = g_clip[g_rows]
    gd = g_dino[g_rows]
    # Sample unique targets for speed.
    sample_q = queries[:min(1000, len(queries))]
    out = {}
    for mode, wc, wd in (("clip_only", 1.0, 0.0), ("dino_only", 0.0, 1.0),
                         ("blend_0.7c_0.3d", 0.7, 0.3), ("blend_0.5c_0.5d", 0.5, 0.5)):
        same_cat5, ref_in_top20 = [], []
        for q in sample_q:
            t_pos = pos[q.target]
            r_pos = pos[q.reference]
            sim = wc * (gc[t_pos] @ gc.t()) + wd * (gd[t_pos] @ gd.t())
            sim[t_pos] = -1e9
            top20 = torch.topk(sim, 20).indices.cpu().tolist()
            same_cat5.append(sum(1 for idx in top20[:5] if q.category in cat_of[all_names[idx]]) / 5.0)
            ref_in_top20.append(1.0 if r_pos in top20 else 0.0)
        out[mode] = {
            "same_category@5": round(float(np.mean(same_cat5)), 4),
            "ref_in_tgt_top20": round(float(np.mean(ref_in_top20)), 4),
        }
    return out


def main():
    t0 = time.perf_counter()
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_bench = load_split(args.data_root, args.dataset, "val", args.val_queries, show_progress=False)
    train_bench = load_split(args.data_root, args.dataset, "train", args.train_queries, show_progress=False)

    val_tbl = load_split_tables(args.assets_root, args.dataset, "val")
    train_tbl = load_split_tables(args.assets_root, args.dataset, "train")

    clip = ClipTower(args.clip_path, need_text=True, need_vision=False).to(device).eval()
    val_eos, val_words, val_masks = encode_captions(clip, [q.caption for q in val_bench.queries], device)

    p1, p2 = part1_and_part2(val_bench, val_tbl, val_bench.queries, val_eos, val_words, val_masks, args, device)
    p3 = part3_learnability(train_tbl, val_tbl, train_bench.queries, val_bench.queries, clip, args, device)
    p4 = part4_dual_teacher(val_bench, val_tbl, val_bench.queries, device)

    elapsed = round(time.perf_counter() - t0, 1)
    report = {
        "dataset": args.dataset,
        "val_queries": len(val_bench.queries),
        "train_queries_for_gate": len(train_bench.queries),
        "elapsed_sec": elapsed,
        "part1_oracle_geometry": p1,
        "part2_causal_intervention": p2,
        "part3_learnability_probe": p3,
        "part4_dual_teacher_purity": p4,
    }
    out_dir = args.output_root / "probe_keep_edit" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "summary.json", report)

    print(f"\n================ PROBE KEEP/EDIT: {args.dataset} ({elapsed}s) ================")
    print("\n--- Part 1: Oracle Geometry ---")
    print(json.dumps(p1, indent=2))
    print("\n--- Part 2: Causal Intervention (Zero-Shot Retrieval) ---")
    for name, protos in p2.items():
        if args.dataset == "fashioniq":
            s_m = protos["standard"]["mean(R@10,R@50)"]
            c_m = protos["combiner"]["mean(R@10,R@50)"]
            print(f"  {name:30s} | FIQ-15.4k mean={s_m:6.2f} | FIQ-8.6k mean={c_m:6.2f}")
        else:
            m = protos["cirr"]
            print(f"  {name:30s} | R@1={m['R@1']:5.2f} R@5={m['R@5']:5.2f} Rs@1={m['Rs@1']:5.2f} Avg={m['mean(R@5,Rs@1)']:5.2f}")
    print("\n--- Part 3: Gate Learnability (Train -> Val, True vs Shuffled Caption) ---")
    print(json.dumps(p3, indent=2))
    print("\n--- Part 4: Dual-Space Target-Target Affinity Purity ---")
    print(json.dumps(p4, indent=2))
    print(f"\nSaved: {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
