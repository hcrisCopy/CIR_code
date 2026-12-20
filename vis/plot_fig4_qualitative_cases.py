"""Fig. 4: Real Qualitative Retrieval Cases with Quantitative Dual-Channel Score Telemetry.

Loads trained V4.1 PPDS-CIR checkpoints on CIRR, FashionIQ (--no-dict), and Shoes to mine
genuine cases where Pure CLIP (`ab_clip`) fails (Rank > 1) and PPDS-CIR rescues the true
target to Rank #1, specifically illustrating:
  - Row 1 (CIRR): Near-regime unedited twin suppression via pi * S_E^{B(T)}.
  - Row 2 (FashionIQ): Far-regime fine-grained visual identity anchoring via (1-pi) * S_P^{ZCA}.
  - Row 3 (Shoes): Fine-grained dual-channel synergy rescue.

Run from CIR_code/ (requires GPU & dataset images):
  python vis/plot_fig4_qualitative_cases.py --clean
"""

import argparse
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "probes"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import assets
from data import load_split
from data_v2 import V2SplitStore
from eval_v2 import compute_train_qb_biases, encode_unique_gallery, load_v2_checkpoint
from probe_dual_regime_unified import encode_queries_pack
from probe_pi1_causal_audit import compute_decomposed_subspace_terms
from style import PALETTE, add_ribbon_header, apply_style, save_figure


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=Path("../CIR_data/datasets"))
    p.add_argument("--assets-root", type=Path, default=assets.DEFAULT_ASSETS)
    p.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    p.add_argument("--output-dir", type=Path, default=Path("../CIR_data/analysis/vis_v41"))
    p.add_argument("--clip-path", type=Path,
                   default=Path("../CIR_data/pretrained/CLIP-ViT-H-14-laion2B-s32B-b79K"))
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--from-meta", action="store_true",
                   help="Fast re-render directly from saved fig4_cases_meta.json without re-running GPU mining.")
    p.add_argument("--clean", action="store_true")
    return p.parse_args()


def square_thumb(img_path, size=280):
    """Load an image and pad cleanly onto a square white canvas preserving aspect ratio."""
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        im = ImageOps.contain(im, (size, size), method=Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (size, size), (255, 255, 255))
        canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
        return np.asarray(canvas)


def mine_best_case(ds, run, mode, args, device):
    """Find the cleanest representative rescue case for the target geometric mechanism."""
    ckpt = args.runs_root / ds / run / "train" / "best.pt"
    model, meta = load_v2_checkpoint(ckpt, args.clip_path, device)
    use_dict = bool(meta.get("use_dict", True))
    zca_eps = float(meta.get("zca_eps", 0.05))
    ssl_field = str(meta.get("ssl_field", "cls"))
    edit_alpha = float(meta.get("edit_alpha", 0.25))
    max_rank = int(meta.get("edit_rank", 8))

    bench = load_split(args.data_root, ds, "val", 0, show_progress=False, combiner_text=use_dict)
    store = V2SplitStore(
        args.assets_root, ds, "val",
        need_clip_cache=False, need_dino_cls=True, need_zca=True,
        zca_dataset=ds, zca_eps=zca_eps, ssl_field=ssl_field,
    )
    gal_dict = bench.index_galleries if (ds == "fashioniq" and bench.index_galleries) else bench.galleries
    gal = encode_unique_gallery(
        model, store, gal_dict, device, args.batch_size, args.num_workers,
        show_progress=False, image_paths=bench.image_paths,
    )
    compute_train_qb_biases(
        model, args.data_root, args.assets_root, ds, gal, device,
        batch_size=args.batch_size, num_workers=args.num_workers,
        qb_size=4096, qb_tau=14.0, qb_mode="lse", show_progress=False,
        use_dict=use_dict, ssl_field=ssl_field, zca_eps=zca_eps,
    )
    qp = encode_queries_pack(model, store, bench.queries, device, args.batch_size, args.num_workers, bench.image_paths, max_rank)

    best_score = -1e9
    best_case = None

    for cat in dict.fromkeys(q.category for q in bench.queries):
        q_idx = [i for i, q in enumerate(bench.queries) if q.category == cat]
        names = gal_dict[cat]
        g_pos = {n: i for i, n in enumerate(names)}
        u_pos = gal[cat]["pos"]
        take = torch.tensor([u_pos[n] for n in names], dtype=torch.long, device=device)
        g_rows = [store.row_of[n] for n in names]
        gv = gal[cat]["vec"][take].float()
        qb = gal[cat]["qb_bias"][take].float()
        gz = store.zca_slice(g_rows, device).float()

        qv = qp["q_c"][q_idx].to(device).float()
        vr = qp["v_ref"][q_idx].to(device).float()
        gm = qp["gamma"][q_idx].to(device).float()
        r_rows = [qp["ref_rows"][i] for i in q_idx]
        rz = store.zca_slice(r_rows, device).float()
        self_m = torch.as_tensor(r_rows, device=device).unsqueeze(1) == torch.as_tensor(g_rows, device=device).unsqueeze(0)

        c_mat = qv @ gv.t() - 0.50 * qb.unsqueeze(0)
        prox = (vr @ gv.t()).clamp(0.0, 1.0)
        raw_zca = (rz @ gz.t()).masked_fill(self_m, 0.0)
        zca_term = gm * (1.0 - prox) * raw_zca
        edot = compute_decomposed_subspace_terms(qv, vr, gv, qp["b_ft"][q_idx], self_m)["exec_dot"]
        edit_term = edit_alpha * prox * edot
        full_mat = c_mat + zca_term + edit_term

        mask_ref = (ds != "fashioniq")
        if mask_ref:
            c_eval = c_mat.masked_fill(self_m, -1e9)
            f_eval = full_mat.masked_fill(self_m, -1e9)
        else:
            c_eval = c_mat
            f_eval = full_mat

        top_c = torch.argmax(c_eval, dim=-1).cpu().numpy()
        top_f = torch.argmax(f_eval, dim=-1).cpu().numpy()

        c_cpu = c_eval.cpu().numpy()
        f_cpu = f_eval.cpu().numpy()
        prox_cpu = prox.cpu().numpy()
        zca_cpu = zca_term.cpu().numpy()
        edit_cpu = edit_term.cpu().numpy()
        rawz_cpu = raw_zca.cpu().numpy()
        edot_cpu = edot.cpu().numpy()
        gm_cpu = gm.squeeze(-1).cpu().numpy()

        for loc_i, qi in enumerate(q_idx):
            q = bench.queries[qi]
            if q.target not in g_pos:
                continue
            tgt_j = g_pos[q.target]
            fp_j = int(top_c[loc_i])
            if int(top_f[loc_i]) != tgt_j or fp_j == tgt_j:
                continue
            # Prefer concise, readable modification text
            cap_text = q.caption.strip()
            if len(cap_text) > 95 or len(cap_text) < 12:
                continue
            # Compute CLIP rank of target
            clip_rank = int((c_cpu[loc_i] > c_cpu[loc_i, tgt_j]).sum()) + 1
            if clip_rank < 2 or clip_rank > 15:
                continue

            d_zca = float(zca_cpu[loc_i, tgt_j] - zca_cpu[loc_i, fp_j])
            d_edit = float(edit_cpu[loc_i, tgt_j] - edit_cpu[loc_i, fp_j])
            pi_fp = float(prox_cpu[loc_i, fp_j])
            pi_tgt = float(prox_cpu[loc_i, tgt_j])

            if mode == "cirr_twin":
                # Want a CIRR subset twin or high-proximity FP suppressed by near-regime B(T)
                in_sub = (names[fp_j] in q.group)
                if not in_sub or pi_fp < 0.45 or d_edit <= 0.015:
                    continue
                score = d_edit * 12.0 + pi_fp * 1.5 + (0.3 if clip_rank >= 3 else 0.0)
            elif mode == "fiq_identity":
                # Want far/mid-regime FP rescued strongly by ZCA-SSL identity anchoring
                if d_zca <= 0.012 or pi_fp > 0.65:
                    continue
                score = d_zca * 15.0 + (1.0 - pi_tgt) * 1.2 + (0.4 if clip_rank >= 3 else 0.0)
            else:
                # Shoes: strong combined dual-channel rescue
                if (d_zca + d_edit) <= 0.015 or d_zca <= 0.005:
                    continue
                score = (d_zca + d_edit) * 12.0 + d_zca * 6.0 + (0.4 if clip_rank >= 3 else 0.0)

            if score > best_score:
                best_score = score
                best_case = {
                    "dataset": ds,
                    "category": cat,
                    "caption": cap_text,
                    "ref_name": q.reference,
                    "fp_name": names[fp_j],
                    "tgt_name": q.target,
                    "ref_path": str(bench.image_paths[q.reference]),
                    "fp_path": str(bench.image_paths[names[fp_j]]),
                    "tgt_path": str(bench.image_paths[q.target]),
                    "clip_rank": clip_rank,
                    "gamma": round(float(gm_cpu[loc_i]), 4),
                    "fp": {
                        "C": round(float(c_cpu[loc_i, fp_j]), 3),
                        "pi": round(pi_fp, 3),
                        "1m_pi": round(1.0 - pi_fp, 3),
                        "S_P_raw": round(float(rawz_cpu[loc_i, fp_j]), 3),
                        "term_P": round(float(zca_cpu[loc_i, fp_j]), 4),
                        "S_E_raw": round(float(edot_cpu[loc_i, fp_j]), 3),
                        "term_E": round(float(edit_cpu[loc_i, fp_j]), 4),
                        "total": round(float(f_cpu[loc_i, fp_j]), 3),
                    },
                    "tgt": {
                        "C": round(float(c_cpu[loc_i, tgt_j]), 3),
                        "pi": round(pi_tgt, 3),
                        "1m_pi": round(1.0 - pi_tgt, 3),
                        "S_P_raw": round(float(rawz_cpu[loc_i, tgt_j]), 3),
                        "term_P": round(float(zca_cpu[loc_i, tgt_j]), 4),
                        "S_E_raw": round(float(edot_cpu[loc_i, tgt_j]), 3),
                        "term_E": round(float(edit_cpu[loc_i, tgt_j]), 4),
                        "total": round(float(f_cpu[loc_i, tgt_j]), 3),
                    },
                }

    if best_case is None:
        raise RuntimeError(f"Could not find representative qualitative case for {ds}/{mode}.")
    return best_case


def draw_img_card(ax, img_arr, title, border_color, subtitle):
    ax.imshow(img_arr)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(border_color)
        sp.set_linewidth(2.6)
    ax.set_title(title, fontsize=9.2, fontweight="bold", color=border_color, pad=4)
    ax.set_xlabel(subtitle, fontsize=8.0, color=PALETTE["ink"], labelpad=4)


def draw_delta_bars(ax, case, role_label):
    """Draw clean horizontal score comparison bars between CLIP FP and Rescued Target."""
    metrics = [
        r"CLIP $C(q,j)$",
        r"Far $(1-\pi)\gamma S_P$",
        r"Near $\pi\alpha_E S_E$",
        r"Net $\Delta_{\mathrm{PPDS}}$",
    ]
    fp, tg = case["fp"], case["tgt"]
    diffs = [
        tg["C"] - fp["C"],
        tg["term_P"] - fp["term_P"],
        tg["term_E"] - fp["term_E"],
        (tg["term_P"] + tg["term_E"]) - (fp["term_P"] + fp["term_E"]),
    ]
    y = np.arange(len(metrics))[::-1]
    colors = [
        PALETTE["coral_main"] if diffs[0] < 0 else PALETTE["slate"],
        PALETTE["blue_main"],
        PALETTE["amber_main"],
        PALETTE["green_main"],
    ]
    ax.axvline(0.0, color=PALETTE["ink"], lw=1.1)
    ax.barh(y, diffs, height=0.56, color=colors, alpha=0.88, edgecolor=PALETTE["ink"], lw=0.8)
    lim = max(abs(d) for d in diffs) * 1.48 + 0.005
    ax.set_xlim(-lim, lim)
    ax.set_yticks(y)
    ax.set_yticklabels(metrics, fontsize=8.0, fontweight="bold")
    ax.set_title(role_label, fontsize=8.8, fontweight="bold", color=PALETTE["ink"], pad=4)
    ax.grid(axis="x", color=PALETTE["grid"], lw=0.6, alpha=0.6)
    for yi, dv in zip(y, diffs):
        ha = "left" if dv >= 0 else "right"
        off = lim * 0.04 if dv >= 0 else -lim * 0.04
        ax.text(dv + off, yi, f"{dv:+.3f}", va="center", ha=ha, fontsize=7.8, fontweight="bold", color=PALETTE["ink"])
    ax.set_xlabel(r"Target $-$ CLIP-FP Score Margin", fontsize=7.8)


def main():
    args = parse_args()
    apply_style(base_font=9.5)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    specs = [
        ("cirr", "cirr-v41-ours", "cirr_twin",
         "CIRR · Near-Regime Twin Suppression",
         r"$\pi\alpha_E S_E^{B(T)}$ penalizes unedited twin"),
        ("fashioniq", "fiq-v41-ours-nodict", "fiq_identity",
         "FashionIQ · Far-Regime Identity Anchoring",
         r"$(1-\pi)\gamma(T) S_P^{\mathrm{ZCA}}$ prevents visual drift"),
        ("shoes", "shoes-v41-ours", "shoes_synergy",
         "Shoes · Dual-Channel Fine-Grained Synergy",
         r"Joint identity anchoring + edit verification"),
    ]

    meta_path = args.output_dir / "fig4_cases_meta.json"
    if args.from_meta and meta_path.is_file():
        cases = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"[FROM-META] Loaded {len(cases)} cached cases from {meta_path}", flush=True)
    else:
        cases = []
        for ds, run, mode, row_tag, role_lbl in specs:
            c = mine_best_case(ds, run, mode, args, device)
            c["row_tag"] = row_tag
            c["role_lbl"] = role_lbl
            cases.append(c)
            print(f"[MINED] {ds}: clip_rank={c['clip_rank']} -> 1 | cap={c['caption']!r} | "
                  f"dP={c['tgt']['term_P']-c['fp']['term_P']:+.4f} dE={c['tgt']['term_E']-c['fp']['term_E']:+.4f}", flush=True)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(
            json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8",
        )

    fig = plt.figure(figsize=(16.0, 10.6))
    # Explicit spacer column between Col 3 (Target image) and Col 4 (Margin bars) so y-tick labels never touch images
    gs = gridspec.GridSpec(3, 6, width_ratios=[1.0, 0.90, 1.0, 1.0, 0.28, 1.26],
                           hspace=0.44, wspace=0.16,
                           left=0.025, right=0.985, top=0.90, bottom=0.05)

    for r_idx, c in enumerate(cases):
        # Col 0: Reference image
        ax_ref = fig.add_subplot(gs[r_idx, 0])
        draw_img_card(
            ax_ref, square_thumb(c["ref_path"]),
            f"Reference ({c['dataset'].upper()})",
            PALETTE["slate"],
            rf"$\gamma(T) = {c['gamma']:.3f}$",
        )

        # Col 1: Modification instruction card
        ax_txt = fig.add_subplot(gs[r_idx, 1])
        ax_txt.axis("off")
        wrapped = "\n".join(textwrap.wrap(f'"{c["caption"]}"', width=20))
        box = FancyBboxPatch(
            (0.03, 0.14), 0.94, 0.72,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            transform=ax_txt.transAxes,
            facecolor=PALETTE["amber_soft"] if r_idx == 0 else (PALETTE["blue_soft"] if r_idx == 1 else PALETTE["teal_soft"]),
            edgecolor=PALETTE["amber_main"] if r_idx == 0 else (PALETTE["blue_mid"] if r_idx == 1 else PALETTE["teal_main"]),
            linewidth=1.3,
        )
        ax_txt.add_patch(box)
        ax_txt.text(0.5, 0.79, c["row_tag"].split(" · ")[1], transform=ax_txt.transAxes,
                    ha="center", va="top", fontsize=8.3, fontweight="bold", color=PALETTE["ink"])
        ax_txt.text(0.5, 0.48, wrapped, transform=ax_txt.transAxes,
                    ha="center", va="center", fontsize=8.8, style="italic", color=PALETTE["ink"])
        ax_txt.text(0.5, 0.21, f"CLIP Rank #{c['clip_rank']}  →  PPDS #1",
                    transform=ax_txt.transAxes, ha="center", va="bottom",
                    fontsize=8.3, fontweight="bold", color=PALETTE["green_main"])

        # Col 2: Pure CLIP Top-1 (False Positive)
        ax_fp = fig.add_subplot(gs[r_idx, 2])
        fp = c["fp"]
        draw_img_card(
            ax_fp, square_thumb(c["fp_path"]),
            "Pure CLIP Top-1 (Wrong)",
            PALETTE["coral_main"],
            rf"$\pi={fp['pi']:.2f},\; S_P={fp['S_P_raw']:.2f},\; S_E={fp['S_E_raw']:+.2f}$",
        )

        # Col 3: PPDS-CIR Top-1 (True Target)
        ax_tg = fig.add_subplot(gs[r_idx, 3])
        tg = c["tgt"]
        draw_img_card(
            ax_tg, square_thumb(c["tgt_path"]),
            "PPDS-CIR Top-1 (True Target)",
            PALETTE["green_main"],
            rf"$\pi={tg['pi']:.2f},\; S_P={tg['S_P_raw']:.2f},\; S_E={tg['S_E_raw']:+.2f}$",
        )

        # Col 5: Quantitative margin bar chart (after spacer col 4)
        ax_bar = fig.add_subplot(gs[r_idx, 5])
        draw_delta_bars(ax_bar, c, c["role_lbl"])

    add_ribbon_header(
        fig, 0.03, 0.985, 0.94, 0.042,
        "Real Qualitative Rescue Cases with Exact Dual-Channel Score Decomposition (V4.1 PPDS-CIR vs. Pure CLIP)",
        PALETTE["blue_soft"], PALETTE["ink"], PALETTE["blue_main"], fontsize=11.0,
    )

    out_paths = save_figure(fig, args.output_dir / "fig4_qualitative_cases", dpi=300)
    print("Saved:", [str(p) for p in out_paths], flush=True)


if __name__ == "__main__":
    main()
