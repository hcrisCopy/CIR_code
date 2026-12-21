r"""Fig. 4: Qualitative Cases with Exact U/V/S Shared-Weight Interval & Symmetric Counterexamples.

Uses the exact two-endpoint convex-combination identity:
    U_j = C_j + gamma * P_j,    V_j = C_j + alpha * E_j,    S_j = (1 - p_j) * U_j + p_j * V_j
    Delta S = [(1 - p_bar) * Delta U + p_bar * Delta V]  +  Delta p * (V_bar - U_bar)
              \____________ shared weight at p_bar ____/    \_ weight-difference shift _/

Renders 4 real verified cases from saved metadata (`fig4_cases_meta.json` + `round2_addon.json`):
  Row 1 (CIRR):  Direction rescue at equal p (sled dogs: shared interval crosses 0; V & Full win).
  Row 2 (CIRR):  Endpoint-infeasible POSITIVE (U #2, V #2 -> Full #1: BOTH Delta U < 0 and Delta V < 0,
                 so the entire shared-weight interval [Delta V, Delta U] lies < 0, yet Full jumps > 0).
  Row 3 (Shoes): Proximity-weighted flip (ASICS: weight-diff +0.020 flips negative shared(p_bar) > 0).
  Row 4 (CIRR):  Endpoint-infeasible NEGATIVE (U #1, V #1 -> Full #2: BOTH Delta U > 0 and Delta V > 0,
                 so the entire shared-weight interval lies > 0, yet Full drops < 0 on subject replacement).

Run from CIR_code/:
  python vis/plot_fig4_qualitative_cases.py
"""

import argparse
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import PALETTE, add_ribbon_header, add_section_card, apply_style, save_figure


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vis-dir", type=Path, default=Path("../CIR_data/analysis/vis_v41"))
    p.add_argument("--addon-root", type=Path, default=Path("../CIR_data/analysis/v41_round2_addon"))
    p.add_argument("--output-dir", type=Path, default=Path("../CIR_data/analysis/vis_v41"))
    p.add_argument("--from-meta", action="store_true", help="Kept for CLI parity with generate_all.py.")
    p.add_argument("--clean", action="store_true", help="Kept for CLI parity with generate_all.py.")
    return p.parse_args()


def fmt_signed2(v):
    return "0.00" if abs(v) < 0.005 else f"{v:+.2f}"


def square_thumb(img_path, size=300):
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        im = ImageOps.contain(im, (size, size), method=Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (size, size), (255, 255, 255))
        canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
        return np.asarray(canvas)


def from_legacy_case(c, row_tag, role_lbl, fp_title, tg_title):
    """Convert cached fig4_cases_meta entry to canonical U/V/S structure."""
    gm = float(c["gamma"])
    ae = float(c.get("alpha_e", 0.25))

    def pack_side(s):
        u = float(s["C"]) + gm * float(s["S_P_raw"])
        v = float(s["C"]) + ae * float(s["S_E_raw"])
        p = float(s["pi"])
        sc = (1.0 - p) * u + p * v
        return {"C": float(s["C"]), "p": p, "P": float(s["S_P_raw"]), "E": float(s["S_E_raw"]),
                "U": u, "V": v, "S": sc}

    comp = pack_side(c["fp"])
    tgt = pack_side(c["tgt"])
    du = tgt["U"] - comp["U"]
    dv = tgt["V"] - comp["V"]
    pbar = 0.5 * (tgt["p"] + comp["p"])
    shared = (1.0 - pbar) * du + pbar * dv
    wdiff = (tgt["p"] - comp["p"]) * (0.5 * (tgt["V"] + comp["V"]) - 0.5 * (tgt["U"] + comp["U"]))
    ds = tgt["S"] - comp["S"]
    return {
        "dataset": c["dataset"],
        "is_failure": bool(c.get("is_failure", False)),
        "caption": c["caption"],
        "ref_path": c["ref_path"],
        "comp_path": c["fp_path"],
        "tgt_path": c["tgt_path"],
        "gamma": gm,
        "badge": f"Base #{c['clip_rank']} → Full #{c.get('ppds_rank', 1)}",
        "row_tag": row_tag,
        "role_lbl": role_lbl,
        "fp_title": fp_title,
        "tg_title": tg_title,
        "comp": comp,
        "tgt": tgt,
        "decomp": {"dU": du, "dV": dv, "shared_at_pbar": shared, "weight_diff": wdiff, "dS": ds},
    }


def from_addon_case(c, is_failure, row_tag, role_lbl, fp_title, tg_title):
    """Convert round2_addon top symmetric case entry to canonical U/V/S structure."""
    badge = f"U #{c['U_rank']}, V #{c['V_rank']} → Full #{c['Full_rank']}"
    return {
        "dataset": c["dataset"],
        "is_failure": is_failure,
        "caption": c["caption"],
        "ref_path": c["ref_path"],
        "comp_path": c["comp_path"],
        "tgt_path": c["tgt_path"],
        "gamma": float(c["gamma"]),
        "badge": badge,
        "row_tag": row_tag,
        "role_lbl": role_lbl,
        "fp_title": fp_title,
        "tg_title": tg_title,
        "comp": c["comp"],
        "tgt": c["tgt"],
        "decomp": c["decomp"],
    }


def draw_img_card(ax, img_arr, title, border_color, subtitle):
    ax.imshow(img_arr)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(border_color)
        sp.set_linewidth(1.85)
    ax.set_title(title, fontsize=9.0, fontweight="bold", color=border_color, pad=4)
    ax.set_xlabel(subtitle, fontsize=8.0, color=PALETTE["slate"], labelpad=4)


def draw_uvs_interval_panel(ax, case, role_label):
    """Draw 2-tier U/V/S diagnostic:
       Top row:    Shared-weight reachable interval [Delta U, Delta V] vs Full Delta S marker.
       Bottom 3:   Shared(p_bar) | Weight Diff Delta p*(V_bar - U_bar) | Final Delta S bars.
    """
    ax.set_facecolor("white")
    dc = case["decomp"]
    du, dv = float(dc["dU"]), float(dc["dV"])
    sh, wd, ds = float(dc["shared_at_pbar"]), float(dc["weight_diff"]), float(dc["dS"])

    vals_all = [du, dv, sh, wd, ds, 0.0]
    lim = max(abs(x) for x in vals_all) * 1.52 + 0.0045
    ax.set_xlim(-lim, lim)
    ax.axvline(0.0, color="#475569", lw=1.15, ls="--", zorder=2)

    # Divider between top interval row (y=3.2) and bottom 3 bars (y=2, 1, 0)
    ax.axhline(2.58, color="#E2E8F0", lw=0.9, zorder=1)

    # --- Top row (y = 3.25): Shared-weight interval [Delta U, Delta V] and Full Delta S ---
    y_int = 3.25
    lo_uv, hi_uv = min(du, dv), max(du, dv)
    int_col = PALETTE["rose_main"] if hi_uv < 0 else (PALETTE["sage_main"] if lo_uv > 0 else PALETTE["slate"])
    ax.plot([du, dv], [y_int, y_int], color=int_col, lw=4.5, alpha=0.45, solid_capstyle="round", zorder=3)
    ax.scatter([du], [y_int], s=62, marker="D", facecolor=PALETTE["blue_soft"],
               edgecolor=PALETTE["blue_main"], lw=1.4, zorder=5)
    ax.scatter([dv], [y_int], s=64, marker="s", facecolor=PALETTE["amber_soft"],
               edgecolor=PALETTE["amber_main"], lw=1.4, zorder=5)
    ds_edge = PALETTE["sage_main"] if ds >= 0 else PALETTE["rose_main"]
    ds_fill = PALETTE["sage_soft"] if ds >= 0 else PALETTE["rose_soft"]
    ax.scatter([ds], [y_int], s=115, marker="o", facecolor=ds_fill,
               edgecolor=ds_edge, lw=2.0, zorder=6)

    # Clean non-overlapping micro-annotations for U, V, and S on the top interval strip
    ax.text(du, y_int + 0.34, rf"$\Delta U$", ha="center", va="bottom",
            fontsize=7.3, fontweight="bold", color=PALETTE["blue_main"])
    ax.text(dv, y_int + 0.34, rf"$\Delta V$", ha="center", va="bottom",
            fontsize=7.3, fontweight="bold", color=PALETTE["amber_main"])
    ax.text(ds, y_int - 0.32, rf"$\Delta S$", ha="center", va="top",
            fontsize=7.5, fontweight="bold", color=ds_edge)

    # --- Bottom 3 bars (y = 2, 1, 0): Shared(p_bar), Weight Diff, Final Delta S ---
    y_bars = [1.95, 1.00, 0.05]
    b_vals = [sh, wd, ds]
    b_fills = [PALETTE["blue_soft"], PALETTE["plum_soft"],
               PALETTE["sage_soft"] if ds >= 0 else PALETTE["rose_soft"]]
    b_edges = [PALETTE["blue_main"], PALETTE["plum_main"], ds_edge]

    ax.barh(y_bars, b_vals, height=0.56, color=b_fills, edgecolor=b_edges, lw=1.3, zorder=3)
    for yi, v, col in zip(y_bars, b_vals, b_edges):
        ha = "left" if v >= 0 else "right"
        off = lim * 0.04 if v >= 0 else -lim * 0.04
        ax.text(v + off, yi, f"{v:+.3f}", va="center", ha=ha, fontsize=7.6, fontweight="bold", color=col)

    ax.set_ylim(-0.55, 4.10)
    ax.set_yticks([y_int, 1.95, 1.00, 0.05])
    ax.set_yticklabels([
        r"Shared $[\Delta U,\Delta V]$",
        r"Shared $(\bar{p})$",
        r"Wt Diff $\Delta p(\bar{V}{-}\bar{U})$",
        r"Final $\Delta S$",
    ], fontsize=7.7, fontweight="bold")
    ax.set_title(role_label, fontsize=8.6, fontweight="bold", color=PALETTE["ink"], pad=4)
    ax.grid(axis="x", color=PALETTE["grid"], lw=0.7)
    ax.set_xlabel(r"Target $-$ Competitor Score Margin", fontsize=7.8)


def main():
    args = parse_args()
    apply_style(base_font=9.5)

    legacy = json.loads((args.vis_dir / "fig4_cases_meta.json").read_text(encoding="utf-8"))
    addon_cirr = json.loads((args.addon_root / "cirr" / "cirr-v41-ours" / "round2_addon.json").read_text(encoding="utf-8"))
    cirr_pos_list = addon_cirr["results"]["cirr"]["uvs_boundary_vs_C"]["top_symmetric_pos_cases"]
    cirr_neg_list = addon_cirr["results"]["cirr"]["uvs_boundary_vs_C"]["top_symmetric_neg_cases"]

    # Pick key 29618 ("dog eating something and not sleeping", crisp 6-word caption, both endpoints < 0)
    pos_case_raw = next((x for x in cirr_pos_list if x["query_key"] == "29618"), cirr_pos_list[0])
    # Pick key 38418 ("There is a deer, a lady and shrubs instead of a single dog.", both endpoints > 0)
    neg_case_raw = next((x for x in cirr_neg_list if x["query_key"] == "38418"), cirr_neg_list[0])

    cases = [
        from_legacy_case(
            legacy[0],
            row_tag="CIRR · Direction Win (Equal p)",
            role_lbl=r"Equal $p$: $\Delta V=+0.023$ drives $\Delta S=+0.009$",
            fp_title="Base C Top-1 (Wrong)",
            tg_title="True Target (Rescued #1)",
        ),
        from_addon_case(
            pos_case_raw,
            is_failure=False,
            row_tag="CIRR · Unreachable by Shared λ",
            role_lbl=r"Both $\Delta U,\Delta V < 0$; Wt Diff $+0.021$ flips $\Delta S > 0$",
            fp_title="Shared-λ Winner (Wrong)",
            tg_title="True Target (Full #1)",
        ),
        from_legacy_case(
            legacy[2],
            row_tag="Shoes · Proximity-Weighted Flip",
            role_lbl=r"Wt Diff $+0.020$ flips negative Shared($\bar{p}$) $> 0$",
            fp_title="Base C Top-1 (Wrong)",
            tg_title="True Target (Rescued #1)",
        ),
        from_addon_case(
            neg_case_raw,
            is_failure=True,
            row_tag="CIRR · Symmetric Failure Case",
            role_lbl=r"Both $\Delta U,\Delta V > 0$; Wt Diff $-0.021$ drops $\Delta S < 0$",
            fp_title="Full Top-1 (Wrong)",
            tg_title="Target (Demoted #2)",
        ),
    ]

    # Persist upgraded metadata cleanly for reproducibility
    (args.output_dir / "fig4_uvs_cases_meta.json").write_text(
        json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fig = plt.figure(figsize=(16.4, 13.4))
    row_cards = [
        (0.015, 0.706, 0.970, 0.210, "#FFFDFA", "#ECD9BC"),
        (0.015, 0.478, 0.970, 0.210, "#F5FBF8", "#B3DEC8"),
        (0.015, 0.250, 0.970, 0.210, "#F9FDFC", "#C2E2E0"),
        (0.015, 0.022, 0.970, 0.210, "#FFF9FA", "#EBC4CE"),
    ]
    for x0, y0, rw, rh, fc, ec in row_cards:
        add_section_card(fig, x0, y0, rw, rh, fc, ec, lw=0.85, radius=0.010)

    gs = gridspec.GridSpec(4, 6, width_ratios=[0.98, 0.92, 0.98, 0.98, 0.34, 1.40],
                           hspace=0.47, wspace=0.14,
                           left=0.028, right=0.976, top=0.900, bottom=0.046)

    accents = [
        (PALETTE["amber_main"], PALETTE["amber_soft"]),
        (PALETTE["sage_main"], PALETTE["sage_soft"]),
        (PALETTE["teal_main"], PALETTE["teal_soft"]),
        (PALETTE["rose_main"], PALETTE["rose_soft"]),
    ]

    for r_idx, c in enumerate(cases):
        ac_col, _ = accents[r_idx]
        is_fail = bool(c["is_failure"])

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
        ax_txt.text(0.53, 0.83, c["row_tag"].split(" · ")[1], transform=ax_txt.transAxes,
                    ha="center", va="top", fontsize=7.9, fontweight="bold", color=ac_col)
        ax_txt.text(0.53, 0.50, wrapped, transform=ax_txt.transAxes,
                    ha="center", va="center", fontsize=8.6, style="italic", color=PALETTE["ink"])
        b_col = PALETTE["rose_main"] if is_fail else PALETTE["sage_main"]
        b_bg = PALETTE["rose_soft"] if is_fail else PALETTE["sage_soft"]
        ax_txt.text(0.53, 0.18, c["badge"], transform=ax_txt.transAxes,
                    ha="center", va="center", fontsize=7.7, fontweight="bold", color=b_col,
                    bbox=dict(boxstyle="round,pad=0.22", fc=b_bg, ec="none"))

        ax_fp = fig.add_subplot(gs[r_idx, 2])
        fp = c["comp"]
        draw_img_card(
            ax_fp, square_thumb(c["comp_path"]),
            c["fp_title"], PALETTE["rose_main"],
            rf"$p={fp['p']:.2f},\; P={fmt_signed2(fp['P'])},\; E={fmt_signed2(fp['E'])}$",
        )

        ax_tg = fig.add_subplot(gs[r_idx, 3])
        tg = c["tgt"]
        draw_img_card(
            ax_tg, square_thumb(c["tgt_path"]),
            c["tg_title"], PALETTE["sage_main"] if not is_fail else PALETTE["amber_main"],
            rf"$p={tg['p']:.2f},\; P={fmt_signed2(tg['P'])},\; E={fmt_signed2(tg['E'])}$",
        )

        ax_bar = fig.add_subplot(gs[r_idx, 5])
        draw_uvs_interval_panel(ax_bar, c, c["role_lbl"])

    handles = [
        Line2D([0], [0], color="none", marker="D", markersize=6.5, markerfacecolor=PALETTE["blue_soft"],
               markeredgecolor=PALETTE["blue_main"], markeredgewidth=1.4, label=r"Visual Endpoint $\Delta U$ ($\lambda=0$)"),
        Line2D([0], [0], color="none", marker="s", markersize=6.5, markerfacecolor=PALETTE["amber_soft"],
               markeredgecolor=PALETTE["amber_main"], markeredgewidth=1.4, label=r"Edit Endpoint $\Delta V$ ($\lambda=1$)"),
        Line2D([0], [0], color=PALETTE["slate"], lw=4.0, alpha=0.45, label=r"All Shared-$\lambda\in[0,1]$ Range"),
        Line2D([0], [0], color="none", marker="o", markersize=8.0, markerfacecolor=PALETTE["sage_soft"],
               markeredgecolor=PALETTE["sage_main"], markeredgewidth=1.8, label=r"Candidate-Weighted Full $\Delta S$"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.946),
               ncol=4, fontsize=8.4, frameon=False, columnspacing=1.3)

    add_ribbon_header(
        fig, 0.025, 0.975, 0.955, 0.033,
        r"Qualitative Cases with Shared-Weight Range $[\Delta U, \Delta V]$ vs. Candidate-Weighted $\Delta S$ (Incl. Symmetric Endpoint-Infeasible Pair)",
        PALETTE["blue_soft"], PALETTE["ink"], "#B6D2EC", fontsize=10.4,
    )

    out_paths = save_figure(fig, args.output_dir / "fig4_qualitative_cases", dpi=300)
    print("Saved:", [str(p) for p in out_paths], flush=True)


if __name__ == "__main__":
    main()
