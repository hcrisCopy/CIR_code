"""Fig. 1: Empirical Evidence Trade-Off, Cauchy-Schwarz Magnitude Envelope, and Mirror-Image Protection.

100% backed by official metrics.py 3-seed rigorous audit JSONs (zero hardcoded estimates):
  (A) CIRR Same-Weight Net Hit Conflict (+9/-16, +2/+18, +4/+8) under C+P, C+E, and Full.
  (B) Empirical |p_j E_j| 90th/99th percentiles across CIRR, FashionIQ 15.4k, and Shoes vs.
      exact Cauchy-Schwarz theoretical upper envelope p * sqrt(2 * (1 - p)) (peaks at p=2/3).
  (C) Cross-Domain Mirror-Image Necessity (3-seed mean +- std): CIRR requires (1-p) damping
      on P, whereas FashionIQ 15.4k & Shoes require p gating on E.

Run from CIR_code/:
  python vis/plot_fig1_spherical_regimes.py --clean
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import PALETTE, add_ribbon_header, add_section_card, apply_style, save_figure


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rigorous-root", type=Path, default=Path("../CIR_data/analysis/v41_rigorous_audit"))
    p.add_argument("--output-dir", type=Path, default=Path("../CIR_data/analysis/vis_v41"))
    p.add_argument("--clean", action="store_true")
    return p.parse_args()


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required rigorous audit file missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def draw_panel_a_conflict(ax, cirr_s42):
    """Zero-centered grouped bar chart of exact CIRR net hit changes vs bare C (4,181 queries)."""
    paired = cirr_s42["results"]["cirr"]["paired_hits_and_clustered_ci95"]
    groups = ["C + Visual P\n(only P)", "C + Edit E\n(only E)", "Full PPDS\n(P + E)"]
    keys = ["CP_vs_C", "CE_vs_C", "Full_vs_C"]

    r5_nets = [int(paired[k]["hits"]["R@5"]["net"]) for k in keys]
    rs1_nets = [int(paired[k]["hits"]["Rs@1"]["net"]) for k in keys]

    x = np.arange(len(groups))
    w = 0.30

    ax.axhline(0.0, color="#475569", lw=1.15, zorder=2)
    b1 = ax.bar(x - w / 2, r5_nets, width=w, color=PALETTE["blue_soft"],
                edgecolor=PALETTE["blue_main"], lw=1.4, label="Global R@5 Net Hits", zorder=3)
    b2 = ax.bar(x + w / 2, rs1_nets, width=w, color=PALETTE["rose_soft"],
                edgecolor=PALETTE["rose_main"], lw=1.4, label="Subset Rs@1 Net Hits", zorder=3)

    for bar, v in zip(b1, r5_nets):
        va = "bottom" if v >= 0 else "top"
        off = 0.7 if v >= 0 else -0.7
        ax.text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:+d}",
                ha="center", va=va, fontsize=9.2, fontweight="bold", color=PALETTE["blue_main"])
    for bar, v in zip(b2, rs1_nets):
        va = "bottom" if v >= 0 else "top"
        off = 0.7 if v >= 0 else -0.7
        col = PALETTE["sage_main"] if v > 0 else PALETTE["rose_main"]
        ax.text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:+d}",
                ha="center", va=va, fontsize=9.2, fontweight="bold", color=col)

    # Annotate total hit balance above each group
    for i, (v5, vs1) in enumerate(zip(r5_nets, rs1_nets)):
        tot = v5 + vs1
        col = PALETTE["sage_main"] if tot > 0 else PALETTE["rose_main"]
        ax.text(x[i], 21.8, f"Sum: {tot:+d}", ha="center", va="center", fontsize=8.4,
                fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec=col, lw=0.85))

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9.2, fontweight="bold")
    ax.set_ylim(-21.5, 25.5)
    ax.set_ylabel("Net Query Hits vs. Bare C (N = 4,181)", fontsize=9.4)
    ax.grid(axis="y", color=PALETTE["grid"], lw=0.75)
    ax.legend(loc="lower right", fontsize=8.3, frameon=False)


def draw_panel_b_envelope(ax, cirr_s42, fiq_s42, shoes_s42):
    """Plot exact Cauchy-Schwarz envelope p*sqrt(2(1-p)) against empirical |p*E| quantiles."""
    xs = np.linspace(0.0, 1.0, 300)
    cs_curve = xs * np.sqrt(np.maximum(0.0, 2.0 * (1.0 - xs)))

    ax.plot(xs, cs_curve, color=PALETTE["ink"], lw=2.0, ls="--",
            label=r"CS Bound $p\sqrt{2(1-p)}$ (peak $p=2/3$)", zorder=4)
    ax.axvline(2.0 / 3.0, color=PALETTE["muted"], lw=0.95, ls=":", alpha=0.8, zorder=1)
    ax.text(0.692, 0.556, r"$p = \frac{2}{3}$", fontsize=8.6, color=PALETTE["slate"], fontweight="bold")

    specs = [
        ("CIRR (q99 / q90)", cirr_s42["results"]["cirr"]["cauchy_schwarz_and_regime_bins"]["cauchy_schwarz_bins"], PALETTE["blue_main"], "o"),
        ("FIQ 15.4k (q99 / q90)", fiq_s42["results"]["standard"]["cauchy_schwarz_and_regime_bins"]["cauchy_schwarz_bins"], PALETTE["teal_main"], "s"),
        ("Shoes (q99 / q90)", shoes_s42["results"]["shoes"]["cauchy_schwarz_and_regime_bins"]["cauchy_schwarz_bins"], PALETTE["amber_main"], "^"),
    ]
    for lbl, bins, col, mk in specs:
        pm = [b["p_mid"] for b in bins]
        q99 = [b["emp_q99"] for b in bins]
        q90 = [b["emp_q90"] for b in bins]
        ax.plot(pm, q99, color=col, lw=1.8, marker=mk, markersize=4.8,
                markerfacecolor="white", markeredgewidth=1.4, label=lbl, zorder=5)
        ax.plot(pm, q90, color=col, lw=1.15, ls=":", alpha=0.75, zorder=3)
        ax.fill_between(pm, q90, q99, color=col, alpha=0.10, zorder=2)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.015, 0.60)
    ax.set_xlabel(r"Candidate Proximity  $p_j = \mathrm{clip}(v_r^\top v_j,\, 0,\, 1)$", fontsize=9.4)
    ax.set_ylabel(r"Edit Magnitude  $|p_j E_j|$", fontsize=9.4)
    ax.grid(True, color=PALETTE["grid"], lw=0.7)
    ax.legend(loc="upper left", fontsize=8.0, frameon=False)


def draw_panel_c_mirror(ax, sum_cirr, sum_fiq, sum_shoes):
    """3-seed mean +- std comparison exposing exact mirror-image cross-domain protection."""
    bmarks = ["CIRR val", "FIQ 15.4k", "FIQ 8.6k", "Shoes val"]
    protos = [
        sum_cirr["protocols"]["cirr"],
        sum_fiq["protocols"]["standard"],
        sum_fiq["protocols"]["combiner"],
        sum_shoes["protocols"]["shoes"],
    ]

    # Compare 3-seed mean delta vs Full when removing (1-p) on P vs removing p on E vs swapping both
    d_raw_p, e_raw_p = [], []
    d_raw_e, e_raw_e = [], []
    d_swap, e_swap = [], []
    for pr in protos:
        f_vals = np.array(pr["decomp_Avg"]["Full"]["values"])
        p_vals = np.array(pr["decomp_Avg"]["C_plus_P_raw"]["values"]) - f_vals
        e_vals = np.array(pr["decomp_Avg"]["C_plus_E_raw"]["values"]) - f_vals
        s_vals = np.array(pr["counterfactuals_rms_Avg"]["TRUE_INVERT_BOTH"]["values"]) - f_vals
        d_raw_p.append(float(p_vals.mean()))
        e_raw_p.append(float(p_vals.std(ddof=1)))
        d_raw_e.append(float(e_vals.mean()))
        e_raw_e.append(float(e_vals.std(ddof=1)))
        d_swap.append(float(s_vals.mean()))
        e_swap.append(float(s_vals.std(ddof=1)))

    y = np.arange(len(bmarks))[::-1]
    h = 0.25
    ax.axvline(0.0, color="#475569", lw=1.1, zorder=2)

    b1 = ax.barh(y + h, d_raw_p, height=h, xerr=e_raw_p, capsize=2.5,
                 color=PALETTE["blue_soft"], edgecolor=PALETTE["blue_main"], lw=1.2,
                 error_kw=dict(ecolor=PALETTE["blue_main"], lw=1.0),
                 label=r"Raw $C+\gamma P$ (no $1-p$)", zorder=3)
    b2 = ax.barh(y, d_raw_e, height=h, xerr=e_raw_e, capsize=2.5,
                 color=PALETTE["amber_soft"], edgecolor=PALETTE["amber_main"], lw=1.2,
                 error_kw=dict(ecolor=PALETTE["amber_main"], lw=1.0),
                 label=r"Raw $C+\alpha E$ (no $p$)", zorder=3)
    b3 = ax.barh(y - h, d_swap, height=h, xerr=e_swap, capsize=2.5,
                 color=PALETTE["rose_soft"], edgecolor=PALETTE["rose_main"], lw=1.2,
                 error_kw=dict(ecolor=PALETTE["rose_main"], lw=1.0),
                 label=r"True Swap (RMS-matched)", zorder=3)

    for bars, vals, errs, col in [(b1, d_raw_p, e_raw_p, PALETTE["blue_main"]),
                                  (b2, d_raw_e, e_raw_e, PALETTE["amber_main"]),
                                  (b3, d_swap, e_swap, PALETTE["rose_main"])]:
        for bar, v, e in zip(bars, vals, errs):
            if v < 0:
                ha = "right"
                x_pos = min(v - e, 0.0) - 0.045
            else:
                ha = "left"
                x_pos = max(v + e, 0.0) + 0.045
            ax.text(x_pos, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}",
                    va="center", ha=ha, fontsize=7.6, fontweight="bold", color=col)

    ax.set_yticks(y)
    ax.set_yticklabels(bmarks, fontsize=9.4, fontweight="bold")
    ax.set_xlim(-2.05, 0.72)
    ax.set_ylim(-0.55, len(bmarks) - 0.45)
    ax.set_xlabel(r"3-Seed $\Delta$ Avg vs. Full PPDS-CIR (pp)", fontsize=9.4)
    ax.grid(axis="x", color=PALETTE["grid"], lw=0.7)
    ax.legend(loc="lower center", bbox_to_anchor=(0.46, 1.015), ncol=2,
              fontsize=7.3, frameon=False, columnspacing=0.9, handlelength=1.4)


def main():
    args = parse_args()
    apply_style(base_font=10.2)

    cirr_s42 = load_json(args.rigorous_root / "cirr" / "cirr-v41-ours" / "rigorous_audit.json")
    fiq_s42 = load_json(args.rigorous_root / "fashioniq" / "fiq-v41-ours-nodict" / "rigorous_audit.json")
    shoes_s42 = load_json(args.rigorous_root / "shoes" / "shoes-v41-ours" / "rigorous_audit.json")

    sum_cirr = load_json(args.rigorous_root / "cirr" / "summary_3seed.json")
    sum_fiq = load_json(args.rigorous_root / "fashioniq" / "summary_3seed.json")
    sum_shoes = load_json(args.rigorous_root / "shoes" / "summary_3seed.json")

    fig = plt.figure(figsize=(16.8, 5.5))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.0, 1.08, 1.15], wspace=0.33,
                           left=0.048, right=0.978, top=0.785, bottom=0.135)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    for ax in (ax_a, ax_b, ax_c):
        ax.set_facecolor("white")

    draw_panel_a_conflict(ax_a, cirr_s42)
    draw_panel_b_envelope(ax_b, cirr_s42, fiq_s42, shoes_s42)
    draw_panel_c_mirror(ax_c, sum_cirr, sum_fiq, sum_shoes)

    pa, pb, pc = ax_a.get_position(), ax_b.get_position(), ax_c.get_position()
    c_a = (0.010, pa.x1 + 0.012)
    c_b = (pb.x0 - 0.048, pb.x1 + 0.012)
    c_c = (pc.x0 - 0.062, 0.990)

    add_section_card(fig, c_a[0], 0.022, c_a[1] - c_a[0], 0.950, "#FFFDFA", "#ECD9BC", lw=0.9)
    add_section_card(fig, c_b[0], 0.022, c_b[1] - c_b[0], 0.950, "#FAFCFF", "#C9DDF2", lw=0.9)
    add_section_card(fig, c_c[0], 0.022, c_c[1] - c_c[0], 0.950, "#F9FDFC", "#C2E2E0", lw=0.9)

    add_ribbon_header(fig, c_a[0] + 0.008, c_a[1] - 0.008, 0.892, 0.064,
                      "(A) CIRR Same-Weight Hit Conflict (s42, R@5 vs. Rs@1)",
                      PALETTE["amber_soft"], PALETTE["ink"], "#E4C598", fontsize=10.0)
    add_ribbon_header(fig, c_b[0] + 0.008, c_b[1] - 0.008, 0.892, 0.064,
                      r"(B) Cauchy-Schwarz Bound $|p_j E_j| \leq p_j\sqrt{2(1-p_j)}$ (s42)",
                      PALETTE["blue_soft"], PALETTE["ink"], "#B6D2EC", fontsize=9.8)
    add_ribbon_header(fig, c_c[0] + 0.008, c_c[1] - 0.008, 0.892, 0.064,
                      "(C) Mirror-Image Cross-Domain Protection (3-Seed)",
                      PALETTE["teal_soft"], PALETTE["ink"], "#A8D5D5", fontsize=10.3)

    out_paths = save_figure(fig, args.output_dir / "fig1_spherical_regimes", dpi=300)
    print("Saved:", [str(p) for p in out_paths], flush=True)


if __name__ == "__main__":
    main()
