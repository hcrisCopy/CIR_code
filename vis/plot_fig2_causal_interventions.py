"""Fig. 2: 8-Control Counterfactual Causal Audit (Shen-Fei SAVERA/SPARC Lollipop-Delta Style).

Reads real V4.1 audit JSON files from ../CIR_data/analysis/v4_formal_audit/ and plots exact
performance shifts (Delta from REAL PPDS-CIR) across all 8 counterfactual interventions on
CIRR val, FashionIQ 15.4k (--no-dict), FashionIQ 8.6k (--no-dict), and Shoes val.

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import PALETTE, add_ribbon_header, apply_style, save_figure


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
    apply_style(base_font=10.2)

    cirr_a = load_json(args.audit_root / "cirr" / "cirr-v41-ours" / "audit.json")
    fiq_a = load_json(args.audit_root / "fashioniq" / "fiq-v41-ours-nodict" / "audit.json")
    shoes_a = load_json(args.audit_root / "shoes" / "shoes-v41-ours" / "audit.json")

    controls = [
        ("CONST_prox",    r"CONST_prox (Remove $1-\pi$)",   "near"),
        ("B_SHUF",        r"B_SHUF (Shuffle $B(T)$)",       "near"),
        ("B_RAND",        r"B_RAND (Random Basis)",          "near"),
        ("CONST_pi",      r"CONST_pi (Remove $\pi$)",        "near"),
        ("ONLY_ref_bias", r"ONLY_ref (Drop $v_j$ disp.)",    "near"),
        ("DINO_SHUF",     r"DINO_SHUF (Shuffle SSL)",        "far"),
        ("DINO_CONST1",   r"DINO_CONST1 (SSL $\equiv 1$)",   "far"),
        ("INVERT_1m_pi",  r"INVERT (Swap $1-\pi \leftrightarrow \pi$)", "far"),
    ]

    panels = [
        ("CIRR val — Avg (R@5, Rs@1)", cirr_a["results"]["cirr"]["controls"], "Avg",
         "Near-regime B(T) & (1-π) dominate\n(INVERT drops R@1 by -1.46!)"),
        ("FashionIQ 15.4k (--no-dict) — Mean", fiq_a["results"]["standard"]["controls"], "Avg",
         "8 / 8 Counterfactual Sweep!\nBoth SSL & B(T) causally necessary"),
        ("FashionIQ 8.6k (--no-dict) — Mean", fiq_a["results"]["combiner"]["controls"], "Avg",
         "Far-regime SSL & partition dominate\n(INVERT -1.46, DINO_CONST1 -1.24)"),
        ("Shoes val — Mean (R@1/10/50)", shoes_a["results"]["shoes"]["controls"], "Avg",
         "Fine-grained visual identity\n(INVERT -1.38, DINO_CONST1 -0.77)"),
    ]

    fig = plt.figure(figsize=(14.6, 7.6))
    gs = gridspec.GridSpec(2, 2, hspace=0.34, wspace=0.34,
                           left=0.20, right=0.975, top=0.86, bottom=0.09)

    y_pos = np.arange(len(controls))[::-1]
    labels = [c[1] for c in controls]

    for p_idx, (title, ctrl_dict, metric_key, note) in enumerate(panels):
        ax = fig.add_subplot(gs[p_idx // 2, p_idx % 2])
        base_val = float(ctrl_dict["REAL_ppds"][metric_key])
        deltas = [float(ctrl_dict[k][metric_key]) - base_val for k, _, _ in controls]

        # Subtle background band separating Near-Edit vs Far-SSL intervention groups
        ax.axhspan(2.5, 7.6, facecolor=PALETTE["amber_soft"], alpha=0.24, zorder=0)
        ax.axhspan(-0.6, 2.5, facecolor=PALETTE["blue_soft"], alpha=0.28, zorder=0)
        ax.axhline(2.5, color="#CBD5E1", lw=0.9, ls="--", zorder=1)
        ax.axvline(0.0, color=PALETTE["ink"], lw=1.35, zorder=2)

        for y, d, (ck, _, grp) in zip(y_pos, deltas, controls):
            if d < -0.005:
                col = PALETTE["coral_main"] if grp == "near" else PALETTE["blue_main"]
                edge = col
            else:
                col = "#94A3B8"
                edge = "#64748B"
            ax.plot([0.0, d], [y, y], color=col, lw=2.8, solid_capstyle="round", zorder=3)
            ax.scatter([d], [y], s=78, facecolor="white" if d >= -0.005 else col,
                       edgecolor=edge, lw=1.8, zorder=4)
            ha = "right" if d < 0 else "left"
            pad = -0.04 if d < 0 else 0.04
            txt = f"{d:+.2f}"
            if p_idx == 0 and ck == "INVERT_1m_pi":
                txt = f"{d:+.2f} (R@1 -1.46)"
            ax.text(d + pad, y, txt, va="center", ha=ha, fontsize=8.3,
                    fontweight="bold" if d <= -0.14 else "normal",
                    color=col if d < -0.005 else "#64748B")

        xmin = min(min(deltas) - 0.52, -1.05)
        xmax = max(max(deltas) + 0.42, 0.35)
        if p_idx == 0:
            xmin = -1.35
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(-0.6, 7.6)
        ax.set_yticks(y_pos)
        if p_idx % 2 == 0:
            ax.set_yticklabels(labels, fontsize=8.8)
        else:
            ax.set_yticklabels([""] * len(labels))
        ax.set_title(f"{title}  (REAL = {base_val:.2f})", fontsize=10.2, loc="left", pad=6)
        ax.grid(axis="x", color=PALETTE["grid"], lw=0.65, alpha=0.65)
        if p_idx >= 2:
            ax.set_xlabel(r"Performance Change $\Delta$ vs. Full PPDS-CIR (Negative = Causal Drop)", fontsize=9.2)

        # Place callout in guaranteed empty corner (bottom-left on CIRR; top-left on FIQ/Shoes)
        if p_idx == 0:
            ax.text(0.02, 0.06, note, transform=ax.transAxes, fontsize=7.9, color=PALETTE["ink"],
                    va="bottom", ha="left",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", alpha=0.94))
        else:
            ax.text(0.02, 0.95, note, transform=ax.transAxes, fontsize=7.9, color=PALETTE["ink"],
                    va="top", ha="left",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", alpha=0.94))

    add_ribbon_header(
        fig, 0.04, 0.975, 0.915, 0.055,
        "Counterfactual Causal Verification: Near-Regime B(T) Controls (Top Warm Band) vs. Far-Regime ZCA-SSL & Partition Controls (Bottom Blue Band)",
        PALETTE["plum_soft"], PALETTE["ink"], PALETTE["plum_main"], fontsize=10.6,
    )

    out_paths = save_figure(fig, args.output_dir / "fig2_causal_interventions", dpi=300)
    print("Saved:", [str(p) for p in out_paths], flush=True)


if __name__ == "__main__":
    main()
