"""Fig. 4: Real Qualitative Retrieval Cases with Algebraic Delta(alpha*p*E) Decomposition & Honest Failure Case.

Upgrades qualitative analysis to directly decompose the edit margin into its exact two algebraic sources:
    Delta(alpha * p * E) = alpha * p_bar * Delta E  (direction alignment)
                         + alpha * E_bar * Delta p  (reference proximity weighting)
alongside DAE base margin Delta C, WVER visual margin Delta P, and final net margin Delta S.
Includes 3 real rescues (CIRR sled dogs, FIQ black strapless dress, Shoes ASICS running shoe) PLUS
1 honest regression case where C originally hit Rank #1 and auxiliary scoring demoted it.

Run from CIR_code/:
  python vis/plot_fig4_qualitative_cases.py --clean
  python vis/plot_fig4_qualitative_cases.py --from-meta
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
from matplotlib.patches import FancyBboxPatch, Rectangle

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
from style import PALETTE, add_ribbon_header, add_section_card, apply_style, save_figure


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


def square_thumb(img_path, size=300):
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        im = ImageOps.contain(im, (size, size), method=Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (size, size), (255, 255, 255))
        canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
        return np.asarray(canvas)


def mine_case(ds, run, mode, args, device):
    """Mine a clean representative rescue case or honest regression case (`cirr_regression`)."""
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
        c_eval = c_mat.masked_fill(self_m, -1e9) if mask_ref else c_mat
        f_eval = full_mat.masked_fill(self_m, -1e9) if mask_ref else full_mat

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
            cap_text = q.caption.strip()
            if len(cap_text) > 95 or len(cap_text) < 12:
                continue

            if mode == "cirr_regression":
                # Honest failure case: C hit Rank #1, Full demoted target below a wrong competitor
                if int(top_c[loc_i]) != tgt_j or int(top_f[loc_i]) == tgt_j:
                    continue
                fp_j = int(top_f[loc_i])
                full_rank = int((f_cpu[loc_i] > f_cpu[loc_i, tgt_j]).sum()) + 1
                if full_rank < 2 or full_rank > 6:
                    continue
                d_aux = float((zca_cpu[loc_i, tgt_j] + edit_cpu[loc_i, tgt_j]) - (zca_cpu[loc_i, fp_j] + edit_cpu[loc_i, fp_j]))
                if d_aux >= -0.010:
                    continue
                score = (-d_aux) * 10.0 + (0.5 if names[fp_j] in q.group else 0.0)
                clip_rank = 1
                ppds_rank = full_rank
            else:
                fp_j = int(top_c[loc_i])
                if int(top_f[loc_i]) != tgt_j or fp_j == tgt_j:
                    continue
                clip_rank = int((c_cpu[loc_i] > c_cpu[loc_i, tgt_j]).sum()) + 1
                if clip_rank < 2 or clip_rank > 15:
                    continue
                ppds_rank = 1
                d_zca = float(zca_cpu[loc_i, tgt_j] - zca_cpu[loc_i, fp_j])
                d_edit = float(edit_cpu[loc_i, tgt_j] - edit_cpu[loc_i, fp_j])
                pi_fp = float(prox_cpu[loc_i, fp_j])
                pi_tgt = float(prox_cpu[loc_i, tgt_j])

                if mode == "cirr_twin":
                    if (names[fp_j] not in q.group) or pi_fp < 0.45 or d_edit <= 0.015:
                        continue
                    score = d_edit * 12.0 + pi_fp * 1.5 + (0.3 if clip_rank >= 3 else 0.0)
                elif mode == "fiq_identity":
                    if d_zca <= 0.012 or pi_fp > 0.65:
                        continue
                    score = d_zca * 15.0 + (1.0 - pi_tgt) * 1.2 + (0.4 if clip_rank >= 3 else 0.0)
                else:
                    if (d_zca + d_edit) <= 0.015 or d_zca <= 0.005:
                        continue
                    score = (d_zca + d_edit) * 12.0 + d_zca * 6.0 + (0.4 if clip_rank >= 3 else 0.0)

            if score > best_score:
                best_score = score
                best_case = {
                    "dataset": ds,
                    "category": cat,
                    "is_failure": (mode == "cirr_regression"),
                    "caption": cap_text,
                    "ref_name": q.reference,
                    "fp_name": names[fp_j],
                    "tgt_name": q.target,
                    "ref_path": str(bench.image_paths[q.reference]),
                    "fp_path": str(bench.image_paths[names[fp_j]]),
                    "tgt_path": str(bench.image_paths[q.target]),
                    "clip_rank": clip_rank,
                    "ppds_rank": ppds_rank,
                    "gamma": round(float(gm_cpu[loc_i]), 4),
                    "alpha_e": edit_alpha,
                    "fp": {
                        "C": round(float(c_cpu[loc_i, fp_j]), 4),
                        "pi": round(float(prox_cpu[loc_i, fp_j]), 4),
                        "1m_pi": round(1.0 - float(prox_cpu[loc_i, fp_j]), 4),
                        "S_P_raw": round(float(rawz_cpu[loc_i, fp_j]), 4),
                        "term_P": round(float(zca_cpu[loc_i, fp_j]), 4),
                        "S_E_raw": round(float(edot_cpu[loc_i, fp_j]), 4),
                        "term_E": round(float(edit_cpu[loc_i, fp_j]), 4),
                        "total": round(float(f_cpu[loc_i, fp_j]), 4),
                    },
                    "tgt": {
                        "C": round(float(c_cpu[loc_i, tgt_j]), 4),
                        "pi": round(float(prox_cpu[loc_i, tgt_j]), 4),
                        "1m_pi": round(1.0 - float(prox_cpu[loc_i, tgt_j]), 4),
                        "S_P_raw": round(float(rawz_cpu[loc_i, tgt_j]), 4),
                        "term_P": round(float(zca_cpu[loc_i, tgt_j]), 4),
                        "S_E_raw": round(float(edot_cpu[loc_i, tgt_j]), 4),
                        "term_E": round(float(edit_cpu[loc_i, tgt_j]), 4),
                        "total": round(float(f_cpu[loc_i, tgt_j]), 4),
                    },
                }

    if best_case is None:
        raise RuntimeError(f"Could not find qualitative case for {ds}/{mode}.")
    return best_case


def draw_img_card(ax, img_arr, title, border_color, subtitle):
    ax.imshow(img_arr)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(border_color)
        sp.set_linewidth(1.85)
    ax.set_title(title, fontsize=9.2, fontweight="bold", color=border_color, pad=4)
    ax.set_xlabel(subtitle, fontsize=8.1, color=PALETTE["slate"], labelpad=4)


def draw_decomposed_margin_bars(ax, case, role_label):
    """Draw exact 5-bar algebraic score margin decomposition:
       Delta C | Delta P | alpha*p_bar*Delta E (dir) | alpha*E_bar*Delta p (prox) | Final Delta S."""
    ax.set_facecolor("white")
    fp, tg = case["fp"], case["tgt"]
    alpha_e = float(case.get("alpha_e", 0.25))
    d_c = tg["C"] - fp["C"]
    d_p = tg["term_P"] - fp["term_P"]
    p_bar = 0.5 * (tg["pi"] + fp["pi"])
    e_bar = 0.5 * (tg["S_E_raw"] + fp["S_E_raw"])
    d_edir = alpha_e * p_bar * (tg["S_E_raw"] - fp["S_E_raw"])
    d_eprx = alpha_e * e_bar * (tg["pi"] - fp["pi"])
    d_tot = tg["total"] - fp["total"]

    metrics = [
        r"Base $\Delta C$",
        r"Visual $\Delta P$",
        r"Dir $\alpha\bar{p}\Delta E$",
        r"Prox $\alpha\bar{E}\Delta p$",
        r"Final $\Delta S$",
    ]
    diffs = [d_c, d_p, d_edir, d_eprx, d_tot]
    y = np.arange(len(metrics))[::-1]
    fills = [
        PALETTE["rose_soft"], PALETTE["blue_soft"], PALETTE["amber_soft"],
        PALETTE["plum_soft"], PALETTE["sage_soft"] if d_tot >= 0 else PALETTE["coral_soft"],
    ]
    edges = [
        PALETTE["rose_main"], PALETTE["blue_main"], PALETTE["amber_main"],
        PALETTE["plum_main"], PALETTE["sage_main"] if d_tot >= 0 else PALETTE["coral_main"],
    ]

    ax.axvline(0.0, color="#64748B", lw=1.05, zorder=2)
    ax.barh(y, diffs, height=0.56, color=fills, edgecolor=edges, lw=1.35, zorder=3)
    lim = max(abs(d) for d in diffs) * 1.56 + 0.005
    ax.set_xlim(-lim, lim)
    ax.set_yticks(y)
    ax.set_yticklabels(metrics, fontsize=8.0, fontweight="bold")
    ax.set_title(role_label, fontsize=8.8, fontweight="bold", color=PALETTE["ink"], pad=4)
    ax.grid(axis="x", color=PALETTE["grid"], lw=0.7)
    for yi, dv, col in zip(y, diffs, edges):
        ha = "left" if dv >= 0 else "right"
        off = lim * 0.042 if dv >= 0 else -lim * 0.042
        ax.text(dv + off, yi, f"{dv:+.3f}", va="center", ha=ha, fontsize=7.8, fontweight="bold", color=col)
    ax.set_xlabel(r"Target $-$ Competitor Score Margin", fontsize=7.9)


def main():
    args = parse_args()
    apply_style(base_font=9.5)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    specs = [
        ("cirr", "cirr-v41-ours", "cirr_twin",
         "CIRR Rescue · Direction-Driven Win",
         r"$\alpha\bar{p}\Delta E = +0.017$ (Direction dominates)"),
        ("fashioniq", "fiq-v41-ours-nodict", "fiq_identity",
         "FashionIQ Rescue · Visual Anchor Win (Limitation: R@10/50 unchanged)",
         r"Visual $\Delta P = +0.045$ anchors silhouette"),
        ("shoes", "shoes-v41-ours", "shoes_synergy",
         "Shoes Rescue · Proximity-Bias-Dominated Flip",
         r"$\alpha\bar{E}\Delta p = +0.022$ overcomes $\alpha\bar{p}\Delta E < 0$"),
        ("cirr", "cirr-v41-ours", "cirr_regression",
         "CIRR Failure Case · Honest Regression Boundary",
         r"Auxiliary terms demote a base Rank-#1 target"),
    ]

    meta_path = args.output_dir / "fig4_cases_meta.json"
    existing = json.loads(meta_path.read_text(encoding="utf-8")) if (meta_path.is_file() and not args.clean) else []
    if args.from_meta and len(existing) == len(specs):
        cases = existing
        for c, (_, _, _, row_tag, role_lbl) in zip(cases, specs):
            c["row_tag"] = row_tag
            c["role_lbl"] = role_lbl
        print(f"[FROM-META] Loaded {len(cases)} cached cases from {meta_path}", flush=True)
    else:
        cases = []
        for idx, (ds, run, mode, row_tag, role_lbl) in enumerate(specs):
            if idx < len(existing) and existing[idx].get("dataset") == ds and bool(existing[idx].get("is_failure", False)) == (mode == "cirr_regression"):
                c = dict(existing[idx])
                c.setdefault("ppds_rank", 1)
                c.setdefault("alpha_e", 0.25)
                print(f"[REUSE] Kept existing case {idx + 1}: {ds}/{mode}", flush=True)
            else:
                print(f"[MINE] Mining case {idx + 1}: {ds}/{mode} ...", flush=True)
                c = mine_case(ds, run, mode, args, device)
            c["row_tag"] = row_tag
            c["role_lbl"] = role_lbl
            cases.append(c)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")

    fig = plt.figure(figsize=(16.2, 13.0))
    row_cards = [
        (0.015, 0.720, 0.970, 0.215, "#FFFDFA", "#ECD9BC"),
        (0.015, 0.488, 0.970, 0.215, "#FAFCFF", "#C9DDF2"),
        (0.015, 0.256, 0.970, 0.215, "#F9FDFC", "#C2E2E0"),
        (0.015, 0.024, 0.970, 0.215, "#FFF9FA", "#EBC4CE"),
    ]
    for x0, y0, rw, rh, fc, ec in row_cards:
        add_section_card(fig, x0, y0, rw, rh, fc, ec, lw=0.85, radius=0.010)

    gs = gridspec.GridSpec(4, 6, width_ratios=[1.0, 0.94, 1.0, 1.0, 0.30, 1.32],
                           hspace=0.46, wspace=0.14,
                           left=0.030, right=0.974, top=0.916, bottom=0.048)

    accents = [
        (PALETTE["amber_main"], PALETTE["amber_soft"]),
        (PALETTE["blue_main"], PALETTE["blue_soft"]),
        (PALETTE["teal_main"], PALETTE["teal_soft"]),
        (PALETTE["rose_main"], PALETTE["rose_soft"]),
    ]

    for r_idx, c in enumerate(cases):
        ac_col, _ = accents[r_idx]
        is_fail = bool(c.get("is_failure", False))

        ax_ref = fig.add_subplot(gs[r_idx, 0])
        draw_img_card(
            ax_ref, square_thumb(c["ref_path"]),
            f"Reference  ({c['dataset'].upper()})",
            PALETTE["slate"],
            rf"$\gamma(T) = {c['gamma']:.3f}$",
        )

        ax_txt = fig.add_subplot(gs[r_idx, 1])
        ax_txt.axis("off")
        wrapped = "\n".join(textwrap.wrap(f'“{c["caption"]}”', width=20))
        ax_txt.add_patch(FancyBboxPatch(
            (0.04, 0.10), 0.92, 0.80,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            transform=ax_txt.transAxes,
            facecolor="white", edgecolor="#E2E8F0", linewidth=0.9,
        ))
        ax_txt.add_patch(Rectangle(
            (0.04, 0.10), 0.035, 0.80, transform=ax_txt.transAxes,
            facecolor=ac_col, edgecolor="none", zorder=3,
        ))
        ax_txt.text(0.53, 0.82, c["row_tag"].split(" · ")[0], transform=ax_txt.transAxes,
                    ha="center", va="top", fontsize=8.3, fontweight="bold", color=ac_col)
        ax_txt.text(0.53, 0.50, wrapped, transform=ax_txt.transAxes,
                    ha="center", va="center", fontsize=8.8, style="italic", color=PALETTE["ink"])
        badge_txt = f"Base #{c['clip_rank']} → Full #{c.get('ppds_rank', 1)}"
        b_col = PALETTE["rose_main"] if is_fail else PALETTE["sage_main"]
        b_bg = PALETTE["rose_soft"] if is_fail else PALETTE["sage_soft"]
        ax_txt.text(0.53, 0.19, badge_txt, transform=ax_txt.transAxes,
                    ha="center", va="center", fontsize=8.1, fontweight="bold", color=b_col,
                    bbox=dict(boxstyle="round,pad=0.22", fc=b_bg, ec="none"))

        ax_fp = fig.add_subplot(gs[r_idx, 2])
        fp = c["fp"]
        fp_title = "Full Top-1 (Wrong)" if is_fail else "Base C Top-1 (Wrong)"
        draw_img_card(
            ax_fp, square_thumb(c["fp_path"]),
            fp_title, PALETTE["rose_main"],
            rf"$p={fp['pi']:.2f},\; P={fp['S_P_raw']:.2f},\; E={fp['S_E_raw']:+.2f}$",
        )

        ax_tg = fig.add_subplot(gs[r_idx, 3])
        tg = c["tgt"]
        tg_title = f"Target (Demoted #{c.get('ppds_rank', 2)})" if is_fail else "True Target (Rescued #1)"
        draw_img_card(
            ax_tg, square_thumb(c["tgt_path"]),
            tg_title, PALETTE["sage_main"] if not is_fail else PALETTE["amber_main"],
            rf"$p={tg['pi']:.2f},\; P={tg['S_P_raw']:.2f},\; E={tg['S_E_raw']:+.2f}$",
        )

        ax_bar = fig.add_subplot(gs[r_idx, 5])
        draw_decomposed_margin_bars(ax_bar, c, c["role_lbl"])

    add_ribbon_header(
        fig, 0.025, 0.975, 0.950, 0.036,
        r"Qualitative Cases with Exact Score Decomposition $\Delta(\alpha p E) = \alpha\bar{p}\Delta E + \alpha\bar{E}\Delta p$ (3 Rescues + 1 Failure)",
        PALETTE["blue_soft"], PALETTE["ink"], "#B6D2EC", fontsize=11.0,
    )

    out_paths = save_figure(fig, args.output_dir / "fig4_qualitative_cases", dpi=300)
    print("Saved:", [str(p) for p in out_paths], flush=True)


if __name__ == "__main__":
    main()
