"""Evidence Pack 2: Controlled offline A/B training verification for training-only L_delta^mag.

Strictly isolates whether adding the training-only Magnitude-Aware Relative Displacement loss
L_delta^mag to Space 1 improves CIRR Rs@1 WITHOUT hurting FashionIQ, before touching any main
code or spending GPU time on online ViT-H training.

Runs 3 strictly controlled variants on frozen offline CLIP features (identical model architecture,
seed=42, VisualNeighborhoodBatchSampler(cluster=8, bs=128), optimizer, schedule, and epochs):
  * A_v22_baseline     Pure V2.2 loss (bidirectional InfoNCE + Dual-Space KL + Top-8 gate loss).
  * B_plus_dir_only    + 0.15 * L_dir (pure direction chord InfoNCE, matching PACT/V2.0 control).
  * C_plus_dir_mag     + 0.15 * L_delta^mag (direction x magnitude Gaussian matching InfoNCE).

Evaluates every epoch's validation score strictly with pure Space 1 (`clip_only`), `v22_pperp`,
and `v22_pperp + pow_k4` (zero extra inference cost from L_delta^mag!).
Outputs strictly to `../CIR_data/analysis/probe_v3_evidence_train_ab/<dataset>/`.

Examples (run from CIR_code/):
  python probes/probe_v3_evidence_train_ab.py --dataset cirr --clean
  python probes/probe_v3_evidence_train_ab.py --dataset fashioniq --clean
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
from backbone import ClipTower
from data import load_split
from data_v2 import (
    TrainTripletDataset,
    V2SplitStore,
    VisualNeighborhoodBatchSampler,
    collate_train_batch,
    move_batch,
)
from eval_v2 import active_protocols, encode_all_queries, encode_unique_gallery
from metrics import rank_query, summarize
from model_v2 import orthogonal_complement_cosine
from model_v21 import CIRModelV21, masked_smooth_ce
from runtime import write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hard-cluster-size", type=int, default=8)
    parser.add_argument("--gate-topk", type=int, default=8)
    parser.add_argument("--text-lr", type=float, default=3e-6)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--delta-weight", type=float, default=0.15)
    parser.add_argument("--delta-temp", type=float, default=10.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis/probe_v3_evidence_train_ab"))
    parser.add_argument("--clip-path", type=Path, default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_displacement_loss(q_c, v_ref, v_tgt, dup_t, self_m, temp=10.0, with_mag=True, label_smoothing=0.05):
    """Training-only masked InfoNCE over relative edit displacement (direction or direction x magnitude)."""
    b = q_c.shape[0]
    device = q_c.device
    qf = q_c.float()
    vr = v_ref.float()
    vt = v_tgt.float()

    dq = qf - vr
    dq_u = F.normalize(dq, dim=-1, eps=1e-6)
    vr_vt = (vr @ vt.t()).clamp(-1.0, 1.0)
    num = (dq_u @ vt.t()) - (dq_u * vr).sum(dim=-1, keepdim=True)
    dist_sq = (2.0 - 2.0 * vr_vt).clamp_min(1e-4)
    score = (num / dist_sq.sqrt()).clamp(-1.0, 1.0)
    if with_mag:
        q_mag = dq.norm(dim=-1, keepdim=True)
        g_mag = dist_sq.sqrt()
        score = score * torch.exp(-((g_mag - q_mag) ** 2) / 0.25)

    valid = (~dup_t) & (~self_m)
    labels = torch.arange(b, device=device)
    # Positive column must remain valid even if an edge case occurs.
    valid[labels, labels] = True
    return masked_smooth_ce(score * temp, labels, valid, label_smoothing=label_smoothing)


@torch.inference_mode()
def evaluate_clean(model, bench, store, device, batch_size=256, num_workers=4):
    """Evaluate clip_only, v22_pperp, and v22_pperp + pow_k4 cleanly."""
    model.eval()
    q_all, aux_all, ref_rows = encode_all_queries(model, store, bench.queries, device, batch_size, num_workers, show_progress=False)
    union_gal = bench.index_galleries if (bench.dataset == "fashioniq" and bench.index_galleries) else bench.galleries
    gal_union = encode_unique_gallery(model, store, union_gal, device, batch_size, num_workers, show_progress=False)

    # Also collect v_ref from gal_union or direct encode for pow_k4 check.
    ref_unique = sorted(set(ref_rows))
    ref_map = {r: i for i, r in enumerate(ref_unique)}
    # Build ref gallery vectors cleanly from store.
    ref_vecs = []
    for s in range(0, len(ref_unique), batch_size):
        sub_r = ref_unique[s:s + batch_size]
        g = store.clip_global[sub_r].to(device, dtype=torch.bfloat16)
        p = torch.stack([store.read_visual_item(r)["patch"] for r in sub_r], dim=0).to(device, dtype=torch.bfloat16)
        v = torch.stack([store.read_visual_item(r)["value"] for r in sub_r], dim=0).to(device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            vr, _ = model.encode_gallery_batch(g, p, v)
        ref_vecs.append(F.normalize(vr.float(), dim=-1).cpu())
    ref_vecs_all = torch.cat(ref_vecs, dim=0)
    v_ref_q = ref_vecs_all[torch.tensor([ref_map[r] for r in ref_rows], dtype=torch.long)]

    out = {}
    for pname, mask_ref in active_protocols(bench.dataset, "both"):
        g_dict = bench.index_galleries if (bench.dataset == "fashioniq" and pname == "standard") else bench.galleries
        recs_clip, recs_base, recs_pow4 = [], [], []
        for cat, names in g_dict.items():
            q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
            u_pos = gal_union[cat]["pos"]
            take = torch.tensor([u_pos[n] for n in names], dtype=torch.long)
            g_rows = [store.row_of[n] for n in names]
            r_rows = [ref_rows[i] for i in q_idx]
            g_pos = {n: i for i, n in enumerate(names)}

            qv = q_all[q_idx].to(device)
            vr = v_ref_q[q_idx].to(device)
            gv = gal_union[cat]["vec"][take.to(device)]
            gam = aux_all["gamma"][q_idx].to(device)

            s_clip = qv @ gv.t()
            self_mask = torch.as_tensor(r_rows, device=device).unsqueeze(1) == torch.as_tensor(g_rows, device=device).unsqueeze(0)
            s_pperp = orthogonal_complement_cosine(
                store.hub_slice(r_rows, device), store.hub_slice(g_rows, device)
            ).masked_fill(self_mask, 0.0)
            prox = (vr @ gv.t()).clamp(0.0, 1.0)
            s_pow4 = (1.0 - prox.pow(4)) * s_pperp

            sc_cpu = s_clip.cpu()
            sb_cpu = (s_clip + gam * s_pperp).cpu()
            sp_cpu = (s_clip + gam * s_pow4).cpu()
            for li, qi in enumerate(q_idx):
                recs_clip.append(rank_query(bench.queries[qi], names, sc_cpu[li], g_pos, mask_reference=mask_ref))
                recs_base.append(rank_query(bench.queries[qi], names, sb_cpu[li], g_pos, mask_reference=mask_ref))
                recs_pow4.append(rank_query(bench.queries[qi], names, sp_cpu[li], g_pos, mask_reference=mask_ref))

        out[pname] = {
            "clip_only": {k: round(float(v), 2) for k, v in summarize(bench.dataset, recs_clip)["metrics"].items()},
            "v22_pperp": {k: round(float(v), 2) for k, v in summarize(bench.dataset, recs_base)["metrics"].items()},
            "pperp_pow4": {k: round(float(v), 2) for k, v in summarize(bench.dataset, recs_pow4)["metrics"].items()},
        }
    return out


def forward_with_optional_delta(model, batch, mode, delta_weight, delta_temp):
    """Exact single-pass CIRModelV21 forward plus optional training-only displacement loss."""
    device = batch["ref_global"].device
    b = batch["ref_global"].shape[0]
    labels = torch.arange(b, device=device)
    eye = torch.eye(b, dtype=torch.bool, device=device)

    tgt_rows = batch["tgt_row"]
    ref_rows = batch["ref_row"]
    dup_t = (tgt_rows.unsqueeze(1) == tgt_rows.unsqueeze(0)) & (~eye)
    dup_r = (tgt_rows.unsqueeze(1) == ref_rows.unsqueeze(0))
    valid_q2t = torch.cat([~dup_t, ~dup_r], dim=1)
    valid_t2q = ~dup_t.t()

    text_words, text_mask, text_eos = model.clip.encode_text(batch["captions"], device)
    f_ref, r_g, r_sp256, r_pmask = model.visual(
        batch["ref_global"], batch["ref_patch"], batch["ref_value"], return_spatial=True,
    )
    f_tgt, t_g = model.visual(
        batch["tgt_global"], batch["tgt_patch"], batch["tgt_value"], return_spatial=False,
    )
    f_mod = model.text_enc(text_eos, text_words, text_mask)

    q_c, _, _ = model.composer.compose_query(
        f_ref, r_g, r_sp256, r_pmask, f_mod, text_words, text_mask, text_eos,
    )
    v_tgt, tgt_proto = model.composer.encode_gallery(f_tgt, t_g)
    v_ref, _ = model.composer.encode_gallery(f_ref, r_g)

    sim_clip_qt = q_c.float() @ v_tgt.float().t()
    sim_clip_qr = q_c.float() @ v_ref.float().t()

    scale = model.scale.float()
    loss_q2t = masked_smooth_ce(
        torch.cat([sim_clip_qt, sim_clip_qr], dim=1) * scale, labels, valid_q2t, model.label_smoothing,
    )
    loss_t2q = masked_smooth_ce(sim_clip_qt.t() * scale, labels, valid_t2q, model.label_smoothing)
    loss_nce = 0.5 * (loss_q2t + loss_t2q)
    loss_kl = model._soft_kl_loss(q_c, v_tgt, tgt_proto, batch.get("tgt_dino_cls"))

    # Stop-gradient Top-K gate loss (exact V2.2).
    gamma = model.hub_scorer.gamma(text_eos).float()
    s_perp_qt = orthogonal_complement_cosine(batch["ref_hub"], batch["tgt_hub"])
    fused_qt = sim_clip_qt.detach() + gamma * s_perp_qt
    neg_clip = sim_clip_qt.detach().masked_fill(eye | dup_t, float("-inf"))
    k_sel = min(model.gate_topk, b - 1)
    top_idx = torch.topk(neg_clip, k_sel, dim=-1).indices
    sel = torch.cat([labels.unsqueeze(1), top_idx], dim=1)
    valid_sel = torch.cat([
        torch.ones((b, 1), dtype=torch.bool, device=device),
        torch.isfinite(neg_clip.gather(1, top_idx)),
    ], dim=1)
    loss_gate = masked_smooth_ce(
        fused_qt.gather(1, sel) * scale.detach(),
        torch.zeros(b, dtype=torch.long, device=device),
        valid_sel,
        model.label_smoothing,
    )

    total = loss_nce + model.kl_weight * loss_kl + 0.5 * loss_gate
    d_val = 0.0
    if mode in ("dir_only", "dir_mag"):
        self_m = (ref_rows.unsqueeze(1) == tgt_rows.unsqueeze(0))
        loss_d = compute_displacement_loss(
            q_c, v_ref, v_tgt, dup_t, self_m,
            temp=delta_temp, with_mag=(mode == "dir_mag"), label_smoothing=model.label_smoothing,
        )
        total = total + delta_weight * loss_d
        d_val = float(loss_d.detach().item())
    return total, d_val


def run_one_arm(arm_name, mode, args, tr_bench, va_bench, tr_store, va_store, device):
    """Train one controlled arm (same seed=42, same batches, same schedule) and return val history."""
    set_seed(args.seed)
    clip_tower = ClipTower(args.clip_path, need_text=True, need_vision=False)
    model = CIRModelV21(
        clip_tower=clip_tower,
        variant="v22_ours",
        dropout=0.5,
        patch_drop=0.4,
        feat_noise=0.25,
        label_smoothing=0.05,
        kl_temp=0.1,
        kl_weight=1.0,
        dino_kl_weight=0.35,
        hub_gamma_max=0.18,
        online_vision=False,
        free_skips=True,
        gate_topk=args.gate_topk,
    ).to(device)

    ds = TrainTripletDataset(tr_bench, tr_store)
    tgt_feats = tr_store.clip_global[torch.tensor([tr_store.row_of[q.target] for q in tr_bench.queries], dtype=torch.long)]
    sampler = VisualNeighborhoodBatchSampler(
        tgt_feats, batch_size=args.batch_size, cluster_size=args.hard_cluster_size, seed=args.seed,
    )
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_train_batch)

    groups = model.parameter_groups(text_lr=args.text_lr, head_lr=args.head_lr, weight_decay=args.weight_decay)
    opt = torch.optim.AdamW(groups)
    total_steps = args.epochs * len(loader)
    warmup_steps = len(loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        prog = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    history = []
    for ep in range(1, args.epochs + 1):
        sampler.set_epoch(ep - 1)
        model.train()
        tot_dloss, n_steps = 0.0, 0
        for raw_batch in tqdm(loader, desc=f"[{arm_name}] Ep {ep}/{args.epochs}", leave=False):
            batch = move_batch(raw_batch, device, dtype=torch.bfloat16)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, d_val = forward_with_optional_delta(
                    model, batch, mode, args.delta_weight, args.delta_temp,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_dloss += d_val
            n_steps += 1

        val_res = evaluate_clean(model, va_bench, va_store, device)
        history.append({"epoch": ep, "d_loss": round(tot_dloss / max(1, n_steps), 4), "val": val_res})
        print(f"  [{arm_name}] Ep {ep} | d_loss={tot_dloss/max(1,n_steps):.3f} | {json.dumps(val_res)}", flush=True)

    del model, clip_tower, opt
    torch.cuda.empty_cache()
    return history


def main():
    t0 = time.perf_counter()
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = args.output_root / args.dataset
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Evidence Pack 2 (Offline Controlled A/B Training) | {args.dataset} ===", flush=True)
    tr_bench = load_split(args.data_root, args.dataset, "train", 0, show_progress=False, combiner_training=True)
    va_bench = load_split(args.data_root, args.dataset, "val", 0, show_progress=False, combiner_training=True)
    tr_store = V2SplitStore(args.assets_root, args.dataset, "train", need_clip_cache=True, need_dino_cls=True, need_hub=True, basis="static")
    va_store = V2SplitStore(args.assets_root, args.dataset, "val", need_clip_cache=True, need_dino_cls=True, need_hub=True, basis="static")

    arms = [
        ("A_v22_baseline", "base"),
        ("B_plus_dir_only", "dir_only"),
        ("C_plus_dir_mag", "dir_mag"),
    ]
    results = {"dataset": args.dataset, "epochs": args.epochs, "delta_weight": args.delta_weight, "arms": {}}
    for arm_name, mode in arms:
        results["arms"][arm_name] = run_one_arm(arm_name, mode, args, tr_bench, va_bench, tr_store, va_store, device)

    results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    write_json(out_dir / "summary.json", results)
    print(f"\nDone in {results['elapsed_sec']}s. Saved: {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
