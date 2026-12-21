"""Fig. 2: 8-Control Counterfactual Causal Audit (SAVERA Fig. 5 Glass-Dot Lollipop Style).

Minimalist, airy, zero-clutter publication figure:
  - Pure white axes (zero noisy background color slabs, zero sticky-note callout boxes).
  - Translucent pastel-filled circles with crisp saturated outlines (matching SAVERA Fig. 5).
  - Subtle dashed horizontal divider + dedicated top frameless legend separating Near-Regime
    SPUV controls (dusty rose) from Far-Regime WVER & Partition controls (slate blue).

Run from CIR_code/:
  python vis/plot_fig2_causal_interventions.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import PALETTE, add_ribbon_header, add_section_card, apply_style, save_figure


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audit-root", type=Path, default=Path("../CIR_data/analysis/v4_formal_audit"))
    p.add_argument("--output-dir", type=Path, default=Path("../CIR_data/analysis/vis_v41"))
    return p.parse_args()


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing audit file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    args = parse_args()
    apply_style(base_font=10.4)

    cirr_a = load_json(args.audit_root / "cirr" / "cirr-v41-ours" / "audit.json")
    fiq_a = load_json(args.audit_root / "fashioniq" / "fiq-v41-ours-nodict" / "audit.json")
    shoes_a = load_json(args.audit_root / "shoes" / "shoes-v41-ours" / "audit.json")

    controls = [
        ("CONST_prox",    r"$\mathrm{CONST\_prox}$  (Remove $1-\pi$)",    "near"),
        ("B_SHUF",        r"$\mathrm{B\_SHUF}$  (Shuffle $B(T)$)",        "near"),
        ("B_RAND",        r"$\mathrm{B\_RAND}$  (Random Basis)",           "near"),
        ("CONST_pi",      r"$\mathrm{CONST\_pi}$  (Remove $\pi$)",         "near"),
        ("ONLY_ref_bias", r"$\mathrm{ONLY\_ref}$  (Drop $v_j$ disp.)",     "near"),
        ("DINO_SHUF",     r"$\mathrm{DINO\_SHUF}$  (Shuffle SSL)",         "far"),
        ("DINO_CONST1",   r"$\mathrm{DINO\_CONST1}$  (SSL $\equiv 1$)",    "far"),
        ("INVERT_1m_pi",  r"$\mathrm{INVERT}$  (Swap $1-\pi \leftrightarrow \pi$)", "far"),
    ]

    panels = [
        ("A.  CIRR val  (Avg = 83.83)", cirr_a["results"]["cirr"]["controls"], "Avg"),
        ("B.  FashionIQ 15.4k  (Mean = 69.54 · 8/8 Sweep)", fiq_a["results"]["standard"]["controls"], "Avg"),
        ("C.  FashionIQ 8.6k  (Mean = 75.49)", fiq_a["results"]["combiner"]["controls"], "Avg"),
        ("D.  Shoes val  (Mean = 65.70)", shoes_a["results"]["shoes"]["controls"], "Avg"),
    ]

    fig = plt.figure(figsize=(14.4, 7.6))
    add_section_card(fig, 0.015, 0.025, 0.970, 0.945, "#FCFCFE", "#DDD6EC", lw=0.9)

    gs = gridspec.GridSpec(2, 2, hspace=0.34, wspace=0.22,
                           left=0.225, right=0.965, top=0.815, bottom=0.095)

    y_pos = np.arange(len(controls))[::-1]
    labels = [c[1] for c in controls]

    for p_idx, (title, ctrl_dict, metric_key) in enumerate(panels):
        ax = fig.add_subplot(gs[p_idx // 2, p_idx % 2])
        ax.set_facecolor("white")
        base_val = float(ctrl_dict["REAL_ppds"][metric_key])
        deltas = [float(ctrl_dict[k][metric_key]) - base_val for k, _, _ in controls]

        # Minimalist divider between Near-SPUV (top 5) and Far-WVER/Partition (bottom 3)
        ax.axhline(2.5, color="#CBD5E1", lw=0.9, ls="--", zorder=1)
        ax.axvline(0.0, color="#64748B", lw=1.05, alpha=0.85, zorder=2)

        xmin = min(min(deltas) - 0.56, -1.08)
        xmax = max(max(deltas) + 0.44, 0.36)
        if p_idx == 0:
            xmin = -1.42
        span = xmax - xmin

        for y, d, (ck, _, grp) in zip(y_pos, deltas, controls):
            if d < -0.005:
                edge = PALETTE["rose_main"] if grp == "near" else PALETTE["blue_main"]
                fill = PALETTE["rose_soft"] if grp == "near" else PALETTE["blue_soft"]
            else:
                edge = "#94A3B8"
                fill = "#F1F5F9"

            # SAVERA-style smooth stem + translucent glass circle
            ax.plot([0.0, d], [y, y], color=edge, lw=2.2, alpha=0.82, solid_capstyle="round", zorder=3)
            ax.scatter([d], [y], s=115, facecolor=fill, edgecolor=edge, lw=1.75, zorder=4)

            ha = "right" if d < 0 else "left"
            pad = -0.032 * span if d < 0 else 0.032 * span
            txt = f"{d:+.2f}"
            if p_idx == 0 and ck == "INVERT_1m_pi":
                txt = f"{d:+.2f}  (R@1 −1.46)"
            ax.text(d + pad, y, txt, va="center", ha=ha, fontsize=8.8,
                    fontweight="bold" if d <= -0.14 else "normal",
                    color=edge if d < -0.005 else PALETTE["slate"])

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(-0.65, 7.65)
        ax.set_yticks(y_pos)
        if p_idx % 2 == 0:
            ax.set_yticklabels(labels, fontsize=9.1)
        else:
            ax.set_yticklabels([])
        ax.set_title(title, fontsize=10.4, loc="left", pad=7, color=PALETTE["ink"])
        ax.grid(axis="x", color=PALETTE["grid"], lw=0.7)
        if p_idx >= 2:
            ax.set_xlabel(r"Performance Change $\Delta$ vs. Full PPDS-CIR  (Negative = Causal Drop)", fontsize=9.5)

    # Frameless top legend bar
    handles = [
        Line2D([0], [0], color=PALETTE["rose_main"], lw=2.2, marker="o", markersize=8.5,
               markerfacecolor=PALETTE["rose_soft"], markeredgecolor=PALETTE["rose_main"], markeredgewidth=1.6,
               label=r"Near-Regime SPUV Controls ($B(T)$ & $\pi$)"),
        Line2D([0], [0], color=PALETTE["blue_main"], lw=2.2, marker="o", markersize=8.5,
               markerfacecolor=PALETTE["blue_soft"], markeredgecolor=PALETTE["blue_main"], markeredgewidth=1.6,
               label=r"Far-Regime WVER & Partition Controls (ZCA-SSL & $1-\pi \leftrightarrow \pi$)"),
        Line2D([0], [0], color="#94A3B8", lw=2.0, marker="o", markersize=8.0,
               markerfacecolor="#F1F5F9", markeredgecolor="#94A3B8", markeredgewidth=1.5,
               label=r"Non-Dominant Regime Shift ($\geq 0$)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 0.885),
               ncol=3, fontsize=8.8, frameon=False, columnspacing=1.5)

    add_ribbon_header(
        fig, 0.028, 0.972, 0.902, 0.054,
        "Counterfactual Causal Verification: Controlled Interventions on Near-Regime SPUV vs. Far-Regime WVER & Partition",
        PALETTE["plum_soft"], PALETTE["ink"], "#C9BCE4", fontsize=10.8,
    )

    out_paths = save_figure(fig, args.output_dir / "fig2_causal_interventions", dpi=300)
    print("Saved:", [str(p) for p in out_paths], flush=True)


if __name__ == "__main__":
    main()
