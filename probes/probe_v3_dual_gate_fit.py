"""Zero-leakage train->val verification for V3 DualGeometryScorer (100% dataset-agnostic).

Validates the exact training dynamics of upgrading V2.2's single-axis `StaticHubScorer` (gamma)
to a symmetric dual-axis `DualGeometryScorer` (gamma for twin-annealed DINOv3 P_perp preservation,
lambda for magnitude-aware tangent-space edit displacement s_delta^mag), trained STRICTLY on the
`train` split using the exact V2.2 `VisualNeighborhoodBatchSampler(cluster_size=8, bs=128)` and
Stop-Gradient Top-8 hard-boundary `loss_gate`, then evaluated zero-leakage on `val`.

Runs in ~1.5 min on CIRR and ~3.0 min on FashionIQ by encoding every unique image ONCE through
the online CLIP ViT-H tower while grouping all captions sharing the same reference image.
Outputs cleanly into `../CIR_data/analysis/probe_v3_dual_gate_fit/<dataset>/<run>_<ckpt>/`.

Examples (run from CIR_code/):
  python probes/probe_v3_dual_gate_fit.py --dataset cirr --run cirr-v22-final --clean
  python probes/probe_v3_dual_gate_fit.py --dataset fashioniq --run fiq-v22-final --clean
"""

import argparse
import json
import math
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import assets
from data import load_split
from data_v2 import (
    ImageRowDataset,
    OnlineImageRowDataset,
    V2SplitStore,
    VisualNeighborhoodBatchSampler,
)
from eval_v2 import active_protocols, load_v2_checkpoint
from metrics import rank_query, summarize
from model_v2 import orthogonal_complement_cosine
from model_v21 import masked_smooth_ce
from runtime import write_json
from spec import CLIP_DIM


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--ckpt", default="best.pt")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hard-cluster-size", type=int, default=8)
    parser.add_argument("--gate-topk", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--gamma-max", type=float, default=0.18)
    parser.add_argument("--lam-max", type=float, default=0.18)
    parser.add_argument("--enc-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis/probe_v3_dual_gate_fit"))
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


def compute_s_delta_mag(q_vec, v_ref, g_vec, self_mask=None, sigma_sq=0.25):
    """Exact closed-form magnitude-aware tangent/chord edit displacement score [Bq, M]."""
    q_f = q_vec.float()
    vr_f = v_ref.float()
    g_f = g_vec.float()
    clip_prox = (vr_f @ g_f.t()).clamp(-1.0, 1.0)
    dq = q_f - vr_f
    dq_u = F.normalize(dq, dim=-1, eps=1e-6)
    num = (dq_u @ g_f.t()) - (dq_u * vr_f).sum(dim=-1, keepdim=True)
    dist_sq = (2.0 - 2.0 * clip_prox).clamp_min(1e-4)
    chord_dir = (num / dist_sq.sqrt()).clamp(-1.0, 1.0)
    q_mag = dq.norm(dim=-1, keepdim=True)
    g_mag = dist_sq.sqrt()
    mag_match = torch.exp(-((g_mag - q_mag) ** 2) / sigma_sq)
    out = chord_dir * mag_match
    if self_mask is not None:
        out = out.masked_fill(self_mask, 0.0)
    return out, clip_prox


class DualGeometryScorer(nn.Module):
    """Symmetric dual-axis query gate predicting (gamma for P_perp, lambda for s_delta^mag)."""

    def __init__(self, dim=CLIP_DIM, extra_scalars=0, gamma_max=0.18, lam_max=0.18, dropout=0.3):
        super().__init__()
        self.gamma_max = float(gamma_max)
        self.lam_max = float(lam_max)
        in_dim = dim + int(extra_scalars)
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, dim // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 4, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        # Gentle symmetric initialization (~0.18 * max ~= 0.032 for both axes).
        nn.init.constant_(self.net[-1].bias, -1.5)

    def forward(self, text_eos, extra=None):
        x = torch.cat([text_eos, extra], dim=-1) if extra is not None else text_eos
        logits = self.net(x)
        gamma = self.gamma_max * torch.sigmoid(logits[:, 0:1])
        lam = self.lam_max * torch.sigmoid(logits[:, 1:2])
        return gamma, lam


@torch.inference_mode()
def encode_split_once(model, store, bench, device, batch_size=256, num_workers=4, desc_prefix="split"):
    """Encode every unique image ONCE through ViT-H, producing gallery v_c and query (q_c, v_ref, text_eos).

    Grouping queries by reference image avoids redundant ViT-H passes when multiple captions
    share the same reference image (2x-3x faster on train splits, mathematically identical).
    """
    queries = bench.queries
    n_q = len(queries)
    ref_rows = [store.row_of[q.reference] for q in queries]
    tgt_rows = [store.row_of[q.target] if q.target is not None else -1 for q in queries]

    # Collect union of all unique image rows needed in this split (refs + targets + galleries).
    unique_set = set(ref_rows)
    for tr in tgt_rows:
        if tr >= 0:
            unique_set.add(tr)
    gal_dicts = [bench.galleries]
    if bench.dataset == "fashioniq" and bench.index_galleries:
        gal_dicts.append(bench.index_galleries)
    for gd in gal_dicts:
        for names in gd.values():
            for n in names:
                unique_set.add(store.row_of[n])
    unique_rows = sorted(unique_set)
    row_to_upos = {r: i for i, r in enumerate(unique_rows)}

    # Map each unique image row -> list of query indices using it as reference.
    ref_to_qidx = defaultdict(list)
    for qi, r in enumerate(ref_rows):
        ref_to_qidx[r].append(qi)

    text_eos_all = torch.empty((n_q, CLIP_DIM), dtype=torch.float32)

    online = bool(getattr(model, "online_vision", False))
    if online:
        ds = OnlineImageRowDataset(store, bench.image_paths, unique_rows)
    else:
        ds = ImageRowDataset(store, unique_rows)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    gal_vec_all = torch.empty((len(unique_rows), CLIP_DIM), dtype=torch.float32)
    q_vec_all = torch.empty((n_q, CLIP_DIM), dtype=torch.float32)
    gamma_orig_all = torch.empty((n_q, 1), dtype=torch.float32)

    offset = 0
    for batch in tqdm(loader, desc=f"Encoding {desc_prefix} (unique imgs)", leave=False):
        bs = batch["pixel"].shape[0] if online else batch["global"].shape[0]
        batch_rows = unique_rows[offset:offset + bs]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if online:
                px = batch["pixel"].to(device, dtype=torch.bfloat16, non_blocking=True)
                g_img, p_img, v_img = model.clip.encode_images_online(px)
            else:
                g_img = batch["global"].to(device, dtype=torch.bfloat16, non_blocking=True)
                p_img = batch["patch"].to(device, dtype=torch.bfloat16, non_blocking=True)
                v_img = batch["value"].to(device, dtype=torch.bfloat16, non_blocking=True)

            f_vis, g_clean, sp256, pmask = model.visual(g_img, p_img, v_img, return_spatial=True)
            v_gal, _ = model.composer.encode_gallery(f_vis, g_clean)
            gal_vec_all[offset:offset + bs] = F.normalize(v_gal.float(), dim=-1).cpu()

            # Compose all queries whose reference image lies in this batch (chunked by 256 captions).
            local_img_ids, local_q_ids = [], []
            for li, r in enumerate(batch_rows):
                for qi in ref_to_qidx.get(r, ()):
                    local_img_ids.append(li)
                    local_q_ids.append(qi)

            for s in range(0, len(local_q_ids), 256):
                e = min(s + 256, len(local_q_ids))
                sub_li = torch.tensor(local_img_ids[s:e], device=device, dtype=torch.long)
                sub_qi = local_q_ids[s:e]
                caps = [queries[qi].caption for qi in sub_qi]
                tw, tm, teos = model.clip.encode_text(caps, device)
                f_mod = model.text_enc(teos, tw, tm)
                q_c, _, _ = model.composer.compose_query(
                    f_vis[sub_li], g_clean[sub_li], sp256[sub_li], pmask[sub_li],
                    f_mod, tw, tm, teos,
                )
                gam = (
                    model.hub_scorer.gamma(teos)
                    if model.hub_scorer is not None else torch.zeros((len(sub_qi), 1), device=device)
                )
                idx_t = torch.tensor(sub_qi, dtype=torch.long)
                q_vec_all[idx_t] = F.normalize(q_c.float(), dim=-1).cpu()
                text_eos_all[idx_t] = F.normalize(teos.float(), dim=-1).cpu()
                gamma_orig_all[idx_t] = gam.float().cpu()
        offset += bs

    ref_upos = torch.tensor([row_to_upos[r] for r in ref_rows], dtype=torch.long)
    v_ref_all = gal_vec_all[ref_upos]
    return {
        "unique_rows": unique_rows,
        "row_to_upos": row_to_upos,
        "gal_vec": gal_vec_all,
        "q_c": q_vec_all,
        "v_ref": v_ref_all,
        "text_eos": text_eos_all,
        "gamma_orig": gamma_orig_all,
        "ref_rows": ref_rows,
        "tgt_rows": tgt_rows,
    }


def train_dual_gate(tr_pack, tr_store, args, device, *, twin_anneal=False, use_geom_in=False, use_ent=False):
    """Fit DualGeometryScorer strictly on train split using exact V2.2 Top-8 hard-boundary loss."""
    set_seed(args.seed)
    n_q = tr_pack["q_c"].shape[0]
    q_c_all = tr_pack["q_c"].to(device)
    v_ref_all = tr_pack["v_ref"].to(device)
    teos_all = tr_pack["text_eos"].to(device)
    ref_rows_t = torch.tensor(tr_pack["ref_rows"], device=device, dtype=torch.long)
    tgt_rows_t = torch.tensor(tr_pack["tgt_rows"], device=device, dtype=torch.long)
    tgt_upos_t = torch.tensor([tr_pack["row_to_upos"][r] for r in tr_pack["tgt_rows"]], dtype=torch.long)
    v_tgt_all = tr_pack["gal_vec"][tgt_upos_t].to(device)

    # Precompute 2 query-level geometric scalars: edit_mag & ref_text_cos.
    emag_all = (q_c_all - v_ref_all).norm(dim=-1, keepdim=True)
    rtcos_all = (v_ref_all * teos_all).sum(dim=-1, keepdim=True)
    extra_all = torch.cat([emag_all, rtcos_all], dim=-1) if use_geom_in else None

    # Precompute frozen CLIP target features for VisualNeighborhoodBatchSampler (identical to train_v2.py).
    tgt_clip_feats = tr_store.clip_global[torch.tensor(tr_pack["tgt_rows"], dtype=torch.long)]
    sampler = VisualNeighborhoodBatchSampler(
        tgt_clip_feats, batch_size=args.batch_size, cluster_size=args.hard_cluster_size, seed=args.seed,
    )

    white_d = tr_store.white_d.to(device)
    z_d = tr_store.z.to(device)
    nsq_d = tr_store.norm_sq.to(device)
    sigma_w = tr_store.hub_sigma.to(device)

    scorer = DualGeometryScorer(
        dim=CLIP_DIM,
        extra_scalars=(2 if use_geom_in else 0),
        gamma_max=args.gamma_max,
        lam_max=args.lam_max,
        dropout=0.3,
    ).to(device)
    opt = torch.optim.AdamW(scorer.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scale = 14.0  # Calm logit scale matching V2.2.

    for ep in range(args.epochs):
        sampler.set_epoch(ep)
        scorer.train()
        for batch_ids in sampler:
            idx = torch.tensor(batch_ids, device=device, dtype=torch.long)
            b = idx.shape[0]
            qc = q_c_all[idx]
            vr = v_ref_all[idx]
            vt = v_tgt_all[idx]
            te = teos_all[idx]
            ex = extra_all[idx] if extra_all is not None else None
            rr = ref_rows_t[idx]
            tr = tgt_rows_t[idx]

            eye = torch.eye(b, dtype=torch.bool, device=device)
            dup_t = (tr.unsqueeze(1) == tr.unsqueeze(0)) & (~eye)
            self_m = (rr.unsqueeze(1) == tr.unsqueeze(0))

            sim_clip = qc @ vt.t()
            r_hub = {"white": white_d[rr], "z": z_d[rr], "norm_sq": nsq_d[rr], "weights": sigma_w}
            t_hub = {"white": white_d[tr], "z": z_d[tr], "norm_sq": nsq_d[tr], "weights": sigma_w}
            s_pperp = orthogonal_complement_cosine(r_hub, t_hub).masked_fill(self_m, 0.0)
            s_delta, clip_prox = compute_s_delta_mag(qc, vr, vt, self_mask=self_m)

            if twin_anneal:
                tau = torch.sigmoid(10.0 * (clip_prox - 0.65))
                s_pperp = (1.0 - tau) * s_pperp

            gamma, lam = scorer(te, ex)
            if use_ent:
                k_e = min(10, b)
                topv = torch.topk(sim_clip, k_e, dim=-1).values
                probs = torch.softmax(topv * scale, dim=-1)
                ent_abs = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1, keepdim=True) / math.log(k_e)
                gamma_eff = gamma * ent_abs.pow(2.0)
            else:
                gamma_eff = gamma

            fused = sim_clip + gamma_eff * s_pperp + lam * s_delta

            # Exact V2.2 Top-K hard-boundary gate loss.
            neg_clip = sim_clip.masked_fill(eye | dup_t, float("-inf"))
            k_sel = min(args.gate_topk, b - 1)
            top_idx = torch.topk(neg_clip, k_sel, dim=-1).indices
            labels_pos = torch.arange(b, device=device).unsqueeze(1)
            sel = torch.cat([labels_pos, top_idx], dim=1)
            valid_sel = torch.cat([
                torch.ones((b, 1), dtype=torch.bool, device=device),
                torch.isfinite(neg_clip.gather(1, top_idx)),
            ], dim=1)
            loss = masked_smooth_ce(
                fused.gather(1, sel) * scale,
                torch.zeros(b, dtype=torch.long, device=device),
                valid_sel,
                label_smoothing=0.05,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

    scorer.eval()
    return scorer


def eval_scores(bench, cat_data, score_fn, mask_ref):
    records = []
    for cat, d in cat_data.items():
        scores = score_fn(cat, d).cpu()
        for li, qi in enumerate(d["q_idx"]):
            records.append(rank_query(bench.queries[qi], d["names"], scores[li], d["g_pos"], mask_reference=mask_ref))
    rep = summarize(bench.dataset, records)
    return {k: round(float(v), 2) for k, v in rep["metrics"].items()}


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

    print(f"=== V3 DualGate Train->Val Verification | {args.dataset} | {args.run}/{args.ckpt} ===", flush=True)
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

    print("1/3 Encoding train split unique images once ...", flush=True)
    tr_pack = encode_split_once(
        model, tr_store, tr_bench, device,
        batch_size=args.enc_batch_size, num_workers=args.num_workers, desc_prefix=f"{args.dataset}/train",
    )
    print("2/3 Encoding val split unique images once ...", flush=True)
    va_pack = encode_split_once(
        model, va_store, va_bench, device,
        batch_size=args.enc_batch_size, num_workers=args.num_workers, desc_prefix=f"{args.dataset}/val",
    )

    print("3/3 Fitting 4 dataset-agnostic DualGeometryScorer configs on train -> evaluating on val ...", flush=True)
    configs = [
        ("DualGate_base", dict(twin_anneal=False, use_geom_in=False, use_ent=False)),
        ("DualGate_twin_anneal", dict(twin_anneal=True, use_geom_in=False, use_ent=False)),
        ("DualGate_twin_geom_in", dict(twin_anneal=True, use_geom_in=True, use_ent=False)),
        ("DualGate_twin_ent", dict(twin_anneal=True, use_geom_in=False, use_ent=True)),
    ]
    trained_scorers = {}
    gate_stats = {}
    va_teos_all = va_pack["text_eos"].to(device)
    va_emag_all = (va_pack["q_c"].to(device) - va_pack["v_ref"].to(device)).norm(dim=-1, keepdim=True)
    va_rtcos_all = (va_pack["v_ref"].to(device) * va_teos_all).sum(dim=-1, keepdim=True)
    va_extra_all = torch.cat([va_emag_all, va_rtcos_all], dim=-1)

    for cname, cfg in configs:
        sc = train_dual_gate(tr_pack, tr_store, args, device, **cfg)
        trained_scorers[cname] = (sc, cfg)
        with torch.inference_mode():
            g_v, l_v = sc(va_teos_all, va_extra_all if cfg["use_geom_in"] else None)
        gate_stats[cname] = {
            "gamma_mean": round(float(g_v.mean()), 4),
            "gamma_std": round(float(g_v.std()), 4),
            "lam_mean": round(float(l_v.mean()), 4),
            "lam_std": round(float(l_v.std()), 4),
        }
        print(f"  Trained {cname:24s} | val gates: {json.dumps(gate_stats[cname])}", flush=True)

    results = {
        "dataset": args.dataset,
        "run": args.run,
        "ckpt": args.ckpt,
        "epoch": meta.get("epoch"),
        "orig_gamma_mean": round(float(va_pack["gamma_orig"].mean()), 4),
        "learned_gate_stats": gate_stats,
        "protocols": {},
    }

    for pname, mask_ref in active_protocols(va_bench.dataset, "both"):
        g_dict = va_bench.index_galleries if (va_bench.dataset == "fashioniq" and pname == "standard") else va_bench.galleries
        cat_data = {}
        for cat, names in g_dict.items():
            q_idx = [i for i, q in enumerate(va_bench.queries) if q.category == cat]
            g_rows = [va_store.row_of[n] for n in names]
            r_rows = [va_pack["ref_rows"][i] for i in q_idx]
            g_pos = {n: i for i, n in enumerate(names)}
            g_upos = torch.tensor([va_pack["row_to_upos"][r] for r in g_rows], dtype=torch.long)

            q_vec = va_pack["q_c"][q_idx].to(device)
            v_ref = va_pack["v_ref"][q_idx].to(device)
            g_vec = va_pack["gal_vec"][g_upos].to(device)
            gam_orig = va_pack["gamma_orig"][q_idx].to(device)

            s_clip = q_vec @ g_vec.t()
            r_t = torch.as_tensor(r_rows, device=device).unsqueeze(1)
            g_t = torch.as_tensor(g_rows, device=device).unsqueeze(0)
            self_mask = (r_t == g_t)

            r_hub = va_store.hub_slice(r_rows, device)
            g_hub = va_store.hub_slice(g_rows, device)
            s_pperp = orthogonal_complement_cosine(r_hub, g_hub).masked_fill(self_mask, 0.0)
            s_delta, clip_prox = compute_s_delta_mag(q_vec, v_ref, g_vec, self_mask=self_mask)
            tau_ann = torch.sigmoid(10.0 * (clip_prox - 0.65))

            s_m = s_clip.masked_fill(self_mask, float("-inf")) if mask_ref else s_clip
            top10 = torch.topk(s_m, min(10, s_m.shape[1]), dim=-1).values
            probs10 = torch.softmax(top10 * 14.0, dim=-1)
            ent_abs = -(probs10 * probs10.clamp_min(1e-12).log()).sum(dim=-1, keepdim=True) / math.log(top10.shape[1])

            cat_data[cat] = {
                "q_idx": q_idx,
                "names": names,
                "g_pos": g_pos,
                "s_clip": s_clip,
                "s_pperp": s_pperp,
                "s_pperp_ann": (1.0 - tau_ann) * s_pperp,
                "s_delta": s_delta,
                "gam_orig": gam_orig,
                "ent_abs": ent_abs,
                "teos": va_teos_all[q_idx],
                "extra": va_extra_all[q_idx],
            }

        proto_res = {}
        proto_res["00_clip_only"] = eval_scores(va_bench, cat_data, lambda c, d: d["s_clip"], mask_ref)
        proto_res["01_v22_base"] = eval_scores(va_bench, cat_data, lambda c, d: d["s_clip"] + d["gam_orig"] * d["s_pperp"], mask_ref)

        for cname, (sc, cfg) in trained_scorers.items():
            def _make_learned(sc_m=sc, cfg_m=cfg):
                @torch.inference_mode()
                def _fn(c, d):
                    g_l, l_l = sc_m(d["teos"], d["extra"] if cfg_m["use_geom_in"] else None)
                    pp = d["s_pperp_ann"] if cfg_m["twin_anneal"] else d["s_pperp"]
                    if cfg_m["use_ent"]:
                        g_l = g_l * d["ent_abs"].pow(2.0)
                    return d["s_clip"] + g_l * pp + l_l * d["s_delta"]
                return _fn
            proto_res[f"LEARNED_{cname}"] = eval_scores(va_bench, cat_data, _make_learned(), mask_ref)

        # Reference headroom sweep: twin-annealed P_perp + fixed lambda * s_delta_mag (diagnostic only).
        for lv in (0.04, 0.08, 0.12, 0.16):
            proto_res[f"REF_ann_plus_l{lv:.2f}"] = eval_scores(
                va_bench, cat_data, lambda c, d, lv=lv: d["s_clip"] + d["gam_orig"] * d["s_pperp_ann"] + lv * d["s_delta"], mask_ref
            )

        results["protocols"][pname] = proto_res
        print(f"\n=== Train->Val Summary [{args.dataset} / {pname}] ===", flush=True)
        for k, v in proto_res.items():
            print(f"  {k:32s} | {json.dumps(v)}", flush=True)

    results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    write_json(out_dir / "summary.json", results)
    print(f"\nDone in {results['elapsed_sec']}s. Saved: {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
