"""Fast (< 90s) falsification probe: Decoupled Dual-Space DINOv3 CIR headroom.

Tests a core hypothesis: instead of squeezing DINOv3 into a tiny CLIP residual (where it either
destroys CLIP geometry or gets strangled at alpha=0.04), train a dedicated DINOv3-space CIR
predictor `q_d -> v_d` directly in the 336px DINOv3-ViT-L/16 manifold (using CLIP text embeddings
+ reference DINOv3 features) and evaluate factorized dual-space retrieval:

    S(q, j) = S_clip(q_c, v_c) + beta * S_dino(q_d, v_d) + gamma * P_perp(r, j)

Uses an already-trained CLIP-only V2 checkpoint (e.g. fiq-v2-base-reg) as Space 1 so the probe
takes ~60 seconds end-to-end on a single GPU and directly measures the exact headroom of Space 2.

Example (run from CIR_code/):
  python probes/probe_dualspace_headroom.py --dataset fashioniq --run fiq-v2-base-reg
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import assets
from data import load_split
from data_v2 import V2SplitStore
from eval_v2 import active_protocols, encode_all_queries, encode_unique_gallery, load_v2_checkpoint
from metrics import rank_query, summarize
from model_v2 import orthogonal_complement_cosine
from runtime import write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    parser.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    parser.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    parser.add_argument("--output-root", type=Path, default=Path("../CIR_data/analysis"))
    parser.add_argument("--clip-path", type=Path,
                        default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    return parser.parse_args()


class DinoSpaceHead(nn.Module):
    """Lightweight CIR composer operating natively in DINOv3-ViT-L/16 space."""

    def __init__(self, dim=1024, dropout=0.4):
        super().__init__()
        self.q_mlp = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Dropout(dropout),
            nn.Linear(dim * 3, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        nn.init.zeros_(self.q_mlp[-1].weight)
        nn.init.zeros_(self.q_mlp[-1].bias)

        self.g_mlp = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        nn.init.zeros_(self.g_mlp[-1].weight)
        nn.init.zeros_(self.g_mlp[-1].bias)

        self.logit_scale = nn.Parameter(torch.tensor(float(np.log(14.0))))

    def encode_query(self, ref_d_cls, ref_d_mode0, text_eos):
        x = torch.cat([ref_d_cls, ref_d_mode0, text_eos], dim=-1)
        return F.normalize(ref_d_cls + self.q_mlp(x), dim=-1)

    def encode_gallery(self, d_cls, d_mode0):
        x = torch.cat([d_cls, d_mode0], dim=-1)
        return F.normalize(d_cls + 0.5 * self.g_mlp(x), dim=-1)


@torch.inference_mode()
def encode_texts(clip_tower, captions, device, batch_size=256):
    outs = []
    for s in range(0, len(captions), batch_size):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, _, eos = clip_tower.encode_text(captions[s:s + batch_size], device)
        outs.append(eos.float().cpu())
    return torch.cat(outs, dim=0)


def load_mode0(store):
    """Load energy-weighted mean of DINOv3 spatial modes [N, 1024] into CPU RAM (~70 MB)."""
    um = np.array(assets.open_rows(store.derived_dir, "umode_d", store.count), dtype=np.float32)
    t = torch.from_numpy(um)  # [N, 12, 1024]
    w = torch.softmax(t.norm(dim=-1).clamp_min(1e-6).log(), dim=-1)  # [N, 12]
    u = F.normalize(t, dim=-1)
    return F.normalize(torch.einsum("nk,nkd->nd", w, u), dim=-1)


def main():
    t0 = time.perf_counter()
    torch.manual_seed(42)
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = args.runs_root / args.dataset / args.run / "train" / "best.pt"

    train_bench = load_split(args.data_root, args.dataset, "train", 0, False, combiner_training=True)
    val_bench = load_split(args.data_root, args.dataset, "val", 0, False, combiner_training=True)
    model, _ = load_v2_checkpoint(ckpt, args.clip_path, device)

    tr_store = V2SplitStore(args.assets_root, args.dataset, "train", need_dino_cls=True, need_dino_modes=True)
    va_store = V2SplitStore(
        args.assets_root, args.dataset, "val",
        need_dino_cls=True, need_dino_modes=True, need_clip_modes=model.flags.get("dino_comp", False),
        need_hub=True, basis="static",
    )

    print("1/3 Precomputing CLIP text embeddings & Space-1 val embeddings ...", flush=True)
    tr_text = encode_texts(model.clip, [q.caption for q in train_bench.queries], device).to(device)
    va_text = encode_texts(model.clip, [q.caption for q in val_bench.queries], device).to(device)

    tr_d_cls = tr_store.dino_cls.to(device)
    tr_d_m0 = load_mode0(tr_store).to(device)
    va_d_cls = va_store.dino_cls.to(device)
    va_d_m0 = load_mode0(va_store).to(device)

    tr_ref = torch.tensor([tr_store.row_of[q.reference] for q in train_bench.queries], device=device)
    tr_tgt = torch.tensor([tr_store.row_of[q.target] for q in train_bench.queries], device=device)

    print("2/3 Training lightweight DINOv3-space CIR head (15 epochs in GPU RAM) ...", flush=True)
    head = DinoSpaceHead(dim=1024, dropout=0.4).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    n_tr = len(train_bench.queries)

    for ep in range(1, args.epochs + 1):
        head.train()
        perm = torch.randperm(n_tr, device=device)
        tot_loss, steps = 0.0, 0
        for s in range(0, n_tr - args.batch_size + 1, args.batch_size):
            idx = perm[s:s + args.batch_size]
            r_idx, t_idx = tr_ref[idx], tr_tgt[idx]
            # Mild spherical jitter (L2 norm 0.15) to regularize cached DINOv3 features.
            def jit(x):
                return F.normalize(x + torch.randn_like(x) * (0.15 / 32.0), dim=-1)

            q_d = head.encode_query(jit(tr_d_cls[r_idx]), jit(tr_d_m0[r_idx]), jit(tr_text[idx]))
            v_t = head.encode_gallery(jit(tr_d_cls[t_idx]), jit(tr_d_m0[t_idx]))
            v_r = head.encode_gallery(jit(tr_d_cls[r_idx]), jit(tr_d_m0[r_idx]))

            b = idx.shape[0]
            eye = torch.eye(b, dtype=torch.bool, device=device)
            dup_t = (t_idx.unsqueeze(1) == t_idx.unsqueeze(0)) & (~eye)
            dup_r = (t_idx.unsqueeze(1) == r_idx.unsqueeze(0))
            valid_q = torch.cat([~dup_t, ~dup_r], dim=1)

            scale = head.logit_scale.exp().clamp(5.0, 25.0)
            cand = torch.cat([v_t, v_r], dim=0)
            logits_q = (q_d @ cand.t() * scale).masked_fill(~valid_q, float("-inf"))
            logits_t = (v_t @ q_d.t() * scale).masked_fill(dup_t, float("-inf"))
            labels = torch.arange(b, device=device)
            loss = 0.5 * (F.cross_entropy(logits_q, labels) + F.cross_entropy(logits_t, labels))

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            steps += 1
        sched.step()
        if ep in (1, 5, 10, args.epochs):
            print(f"  DinoHead Ep {ep:02d}/{args.epochs} | loss={tot_loss/steps:.3f} | "
                  f"scale={head.logit_scale.exp().item():.1f}", flush=True)

    print("3/3 Evaluating Space 1 (CLIP), Space 2 (DINOv3), and Factorized Dual-Space Fusion ...", flush=True)
    head.eval()
    with torch.inference_mode():
        q_clip, _, ref_rows = encode_all_queries(model, va_store, val_bench.queries, device, 256, 4)
        union_gal = (
            val_bench.index_galleries
            if (val_bench.dataset == "fashioniq" and val_bench.index_galleries)
            else val_bench.galleries
        )
        gal_union = encode_unique_gallery(model, va_store, union_gal, device, 256, 4)

        va_ref_t = torch.tensor(ref_rows, device=device)
        q_dino = head.encode_query(va_d_cls[va_ref_t], va_d_m0[va_ref_t], va_text)
        v_dino_all = head.encode_gallery(va_d_cls, va_d_m0)

        results = {}
        for pname, mask_ref in active_protocols(val_bench.dataset, "both"):
            g_dict = (
                val_bench.index_galleries
                if (val_bench.dataset == "fashioniq" and pname == "standard")
                else val_bench.galleries
            )
            cat_mats = {}
            for cat, names in g_dict.items():
                q_idx = [i for i, q in enumerate(val_bench.queries) if q.category == cat]
                u_pos = gal_union[cat]["pos"]
                take = torch.tensor([u_pos[n] for n in names], dtype=torch.long)
                g_rows = [va_store.row_of[n] for n in names]
                r_rows = [ref_rows[i] for i in q_idx]

                s_clip = q_clip[q_idx].to(device) @ gal_union[cat]["vec"][take.to(device)].t()
                s_dino = q_dino[q_idx] @ v_dino_all[g_rows].t()
                p_perp = orthogonal_complement_cosine(
                    va_store.hub_slice(r_rows, device), va_store.hub_slice(g_rows, device)
                )
                g_pos = {n: i for i, n in enumerate(names)}
                for li, qi in enumerate(q_idx):
                    r_pos = g_pos.get(val_bench.queries[qi].reference)
                    if r_pos is not None:
                        p_perp[li, r_pos] = 0.0
                cat_mats[cat] = (q_idx, names, g_pos, s_clip, s_dino, p_perp)

            results[pname] = {}
            configs = [
                ("clip_only", 1.0, 0.0, 0.0),
                ("dino_only", 0.0, 1.0, 0.0),
                ("clip+0.15_dino", 1.0, 0.15, 0.0),
                ("clip+0.25_dino", 1.0, 0.25, 0.0),
                ("clip+0.35_dino", 1.0, 0.35, 0.0),
                ("clip+0.50_dino", 1.0, 0.50, 0.0),
                ("clip+0.35_dino+0.08_pperp", 1.0, 0.35, 0.08),
                ("clip+0.50_dino+0.08_pperp", 1.0, 0.50, 0.08),
            ]
            for label, w_c, w_d, w_p in configs:
                recs = []
                for cat, (q_idx, names, g_pos, s_clip, s_dino, p_perp) in cat_mats.items():
                    s_tot = (w_c * s_clip + w_d * s_dino + w_p * p_perp).cpu()
                    for li, qi in enumerate(q_idx):
                        recs.append(rank_query(val_bench.queries[qi], names, s_tot[li], g_pos, mask_reference=mask_ref))
                m = summarize(val_bench.dataset, recs)["metrics"]
                results[pname][label] = {k: round(v, 2) for k, v in m.items()}

    out_dir = args.output_root / "probe_dualspace_headroom" / args.dataset / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "summary.json", {"elapsed_sec": round(time.perf_counter() - t0, 1), "results": results})

    print(f"\n=== Decoupled Dual-Space DINOv3 Probe | {args.dataset}/{args.run} ({time.perf_counter()-t0:.1f}s) ===")
    for pname, mdict in results.items():
        print(f"\nProtocol: {pname}")
        for label, met in mdict.items():
            print(f"  {label:28s} | {json.dumps(met)}")


if __name__ == "__main__":
    main()
