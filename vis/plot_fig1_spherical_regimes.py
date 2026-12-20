"""Fig. 1: Hyperspherical Regime Complementarity, Empirical Proximity Telemetry, and Self-Calibrated Gate.

Reads real V4.1 formal audit JSON files from ../CIR_data/analysis/v4_formal_audit/
and real DINOv2/DINOv3 training histories from ../CIR_data/runs_v2/ to generate a
3-stage Shen-Fei-styled narrative figure:
  (A) Spherical Geometry on S^{D-1}: Far Identity Regime (1-pi) vs Near Tangent Regime (pi) & Clone Zero-Point.
  (B) Empirical Proximity Distributions across CIRR, FashionIQ 15.4k, and Shoes vs Partition of Unity Envelopes.
  (C) Cross-Domain Self-Calibrated Gate gamma(T) across DINOv3 and DINOv2 (CIRR < Shoes < FashionIQ).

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
from matplotlib.patches import Arc, Circle, FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import PALETTE, add_ribbon_header, apply_style, save_figure


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audit-root", type=Path, default=Path("../CIR_data/analysis/v4_formal_audit"))
    p.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    p.add_argument("--output-dir", type=Path, default=Path("../CIR_data/analysis/vis_v41"))
    p.add_argument("--clean", action="store_true")
    return p.parse_args()


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required data file missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def draw_panel_a_geometry(ax):
    """Draw a crisp 2D hyperspherical cross-section illustrating PPDS-CIR geometry."""
    ax.set_aspect("equal")
    ax.set_xlim(-1.38, 1.38)
    ax.set_ylim(-1.26, 1.38)
    ax.axis("off")

    # Shaded unit disk (hypersphere cross-section)
    disk = Circle((0.0, 0.0), 1.0, facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=1.6, zorder=1)
    ax.add_patch(disk)

    # Near-regime arc (pi > 0.5 => angle in [-60 deg, +60 deg] around top north pole 90 deg)
    near_arc = Arc((0, 0), 2.0, 2.0, angle=0, theta1=32, theta2=148,
                   color=PALETTE["coral_main"], linewidth=4.8, zorder=3)
    far_arc_l = Arc((0, 0), 2.0, 2.0, angle=0, theta1=148, theta2=270,
                    color=PALETTE["blue_main"], linewidth=4.2, linestyle="-", zorder=2)
    far_arc_r = Arc((0, 0), 2.0, 2.0, angle=0, theta1=270, theta2=392,
                    color=PALETTE["blue_main"], linewidth=4.2, linestyle="-", zorder=2)
    ax.add_patch(near_arc)
    ax.add_patch(far_arc_l)
    ax.add_patch(far_arc_r)

    # Tangent plane at reference v_r = (0, 1)
    ax.plot([-1.08, 1.08], [1.0, 1.0], color=PALETTE["coral_main"], linestyle="--", linewidth=1.3, alpha=0.8, zorder=3)
    ax.text(0.68, 1.07, r"Local Tangent $T_{v_r}\mathbb{S}^{D-1}$", fontsize=8.8,
            color=PALETTE["coral_main"], fontweight="bold", ha="center")

    # Key points on unit circle
    vr = np.array([0.0, 1.0])
    theta_t = np.deg2rad(54)    # True edited target (near regime, aligned with edit dir)
    theta_tw = np.deg2rad(103)  # Unedited twin (near vr, almost zero displacement along B(T))
    theta_fp = np.deg2rad(-25)  # Far visual drift candidate (far from vr)

    vt = np.array([np.cos(theta_t), np.sin(theta_t)])
    vtw = np.array([np.cos(theta_tw), np.sin(theta_tw)])
    vfp = np.array([np.cos(theta_fp), np.sin(theta_fp)])

    # Origin + subtle radii
    ax.scatter([0], [0], s=18, color="#94A3B8", zorder=4)
    ax.text(-0.07, -0.10, r"$O$", fontsize=8.5, color="#64748B")
    for pt in (vr, vt, vfp):
        ax.plot([0, pt[0]], [0, pt[1]], color="#CBD5E1", linewidth=0.9, linestyle=":", zorder=2)

    # Chord vector v_t - v_r (valid local edit)
    arr_edit = FancyArrowPatch(
        tuple(vr), tuple(vt),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=PALETTE["green_main"], linewidth=2.2, zorder=6,
    )
    ax.add_patch(arr_edit)
    ax.text(0.42, 0.90, r"$P_{B(T)}(v_t - v_r) > 0$", fontsize=8.2, color=PALETTE["green_main"], fontweight="bold")

    # Long chord v_fp - v_r (cross-scene chord, invalid edit!)
    ax.plot([vr[0], vfp[0]], [vr[1], vfp[1]], color=PALETTE["blue_main"], linewidth=1.5, linestyle="-.", alpha=0.85, zorder=4)
    ax.text(0.06, 0.16, r"$1-\pi = \frac{1}{2}\|v_j-v_r\|_2^2$", fontsize=8.3,
            color=PALETTE["blue_main"], fontweight="bold", rotation=-48, ha="left",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.85))

    # Plot points
    ax.scatter([vr[0]], [vr[1]], s=95, color=PALETTE["ink"], edgecolor="white", linewidth=1.4, zorder=8)
    ax.scatter([vt[0]], [vt[1]], s=110, marker="*", color=PALETTE["green_main"], edgecolor="white", linewidth=0.7, zorder=8)
    ax.scatter([vtw[0]], [vtw[1]], s=65, marker="s", color=PALETTE["amber_main"], edgecolor="white", linewidth=1.0, zorder=8)
    ax.scatter([vfp[0]], [vfp[1]], s=72, marker="X", color=PALETTE["coral_main"], edgecolor="white", linewidth=0.8, zorder=8)

    # Labels
    ax.text(0.0, 1.15, r"Reference $v_r$" + "\n" + r"Clone Zero: $1-\pi=0,\; S_E\equiv 0$",
            fontsize=8.3, fontweight="bold", color=PALETTE["ink"], ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.22", fc=PALETTE["amber_soft"], ec=PALETTE["amber_main"], lw=0.8))

    ax.annotate("Unedited Twin\n" + r"($S_E \approx 0$)", xy=(vtw[0], vtw[1]), xytext=(-1.32, 0.80),
                fontsize=8.0, color=PALETTE["amber_main"], fontweight="bold", ha="left",
                arrowprops=dict(arrowstyle="->", color=PALETTE["amber_main"], lw=1.1))

    ax.annotate("True Target $v_t$\n(Near + Edit OK)", xy=(vt[0], vt[1]), xytext=(0.76, 0.56),
                fontsize=8.0, color=PALETTE["green_main"], fontweight="bold", ha="left",
                arrowprops=dict(arrowstyle="->", color=PALETTE["green_main"], lw=1.1))

    ax.annotate("Visual Drift FP\n(Far: ZCA-SSL\nanchors identity)", xy=(vfp[0], vfp[1]), xytext=(0.15, -0.82),
                fontsize=8.0, color=PALETTE["blue_main"], fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.2", fc=PALETTE["blue_soft"], ec=PALETTE["blue_main"], lw=0.8),
                arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.1))

    # Regime legend badges at bottom
    ax.text(-0.98, -0.52, "Far Regime\n" + r"$(1-\pi)\cdot S_P^{\mathrm{ZCA}}$",
            fontsize=8.2, color=PALETTE["blue_main"], fontweight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PALETTE["blue_main"], lw=0.9))
    ax.text(0.0, -1.16, r"Partition of Unity:  $(1-\pi) + \pi \equiv 1$  (Zero Extra Hyperparams)",
            fontsize=8.6, color=PALETTE["ink"], fontweight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F1F5F9", ec="#94A3B8", lw=0.8))


def draw_panel_b_telemetry(axes, audits):
    """Plot real 20-bin empirical proximity distributions with Partition of Unity envelopes."""
    centers = np.linspace(0.025, 0.975, 20)
    xs = np.linspace(0.0, 1.0, 200)

    specs = [
        ("CIRR (Open Scene + 6-Image Subsets)", audits["cirr"]["proximity_telemetry"]["cirr"], True),
        ("FashionIQ 15.4k (Fine-Grained Apparel)", audits["fashioniq"]["proximity_telemetry"]["standard"], False),
        ("Shoes (Fine-Grained Footwear)", audits["shoes"]["proximity_telemetry"]["shoes"], False),
    ]
    for idx, (title, tel, has_sub) in enumerate(specs):
        ax = axes[idx]
        pos = np.array(tel["pos_targets"]["bins"], dtype=float)
        hfp = np.array(tel["hard_fp_top10"]["bins"], dtype=float)
        rnd = np.array(tel["rand_neg"]["bins"], dtype=float)

        ax.fill_between(centers, 0, pos, color=PALETTE["green_main"], alpha=0.22, label="True Targets")
        ax.plot(centers, pos, color=PALETTE["green_main"], lw=1.8)

        ax.plot(centers, hfp, color=PALETTE["coral_main"], lw=1.7, ls="-", label="Top-10 Hard CLIP FPs")
        if has_sub:
            sub = np.array(tel["subset_neg"]["bins"], dtype=float)
            ax.plot(centers, sub, color=PALETTE["amber_main"], lw=1.9, ls="--", label="CIRR Subset Twins")
            ax.axvline(0.458, color=PALETTE["amber_main"], ls=":", lw=1.2, alpha=0.85)
            ax.annotate(
                r"Twins $\bar{\pi}=0.46$:" + "\n" + r"$1-\pi^4$ leaks 95%",
                xy=(0.458, 0.088), xytext=(0.03, 0.095),
                fontsize=7.3, color=PALETTE["amber_main"], fontweight="bold", ha="left", va="top",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE["amber_main"], lw=0.7, alpha=0.92),
                arrowprops=dict(arrowstyle="->", color=PALETTE["amber_main"], lw=1.0),
            )
        else:
            ax.plot(centers, rnd * 0.35, color=PALETTE["slate"], lw=1.1, ls=":", alpha=0.75, label="Gallery Negs (×0.35)")

        ax.set_title(title, fontsize=9.6, pad=3, loc="left", color=PALETTE["ink"])
        ax.set_xlim(0.0, 1.0)
        ymax = max(pos.max(), hfp.max()) * 1.18
        ax.set_ylim(0.0, ymax)
        ax.set_ylabel("Density", fontsize=8.8)
        ax.grid(axis="y", color=PALETTE["grid"], lw=0.6, alpha=0.6)

        # Twin axis for Partition of Unity envelopes
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_color("#94A3B8")
        ax2.spines["right"].set_linewidth(1.0)
        ax2.plot(xs, 1.0 - xs, color=PALETTE["blue_main"], lw=1.6, ls="-", alpha=0.85, label=r"Far: $1-\pi$")
        ax2.plot(xs, xs, color=PALETTE["plum_main"], lw=1.6, ls="-", alpha=0.85, label=r"Near: $\pi$")
        ax2.plot(xs, 1.0 - xs**4, color="#94A3B8", lw=1.2, ls=":", alpha=0.9, label=r"Old: $1-\pi^4$")
        ax2.set_ylim(-0.04, 1.08)
        ax2.set_yticks([0.0, 0.5, 1.0])
        ax2.tick_params(axis="y", labelsize=7.8, colors="#64748B")
        if idx == 1:
            ax2.set_ylabel("Envelope Weight", fontsize=8.5, color="#64748B")
        if idx < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel(r"Reference Proximity $\pi(r, j) = \mathrm{clip}(v_r^\top v_j,\, 0,\, 1)$", fontsize=9.5)

        if idx == 0:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, fontsize=6.9,
                      handlelength=1.3, columnspacing=0.7, frameon=True,
                      facecolor="white", edgecolor="#E2E8F0", framealpha=0.94)


def draw_panel_c_gate(ax, audits, runs_root):
    """Plot cross-domain self-calibrated gate gamma(T) for DINOv3 (q10-q90 + mean) and DINOv2 (mean)."""
    datasets = ["CIRR", "Shoes", "FashionIQ"]
    keys = ["cirr", "shoes", "fashioniq"]
    dinov2_runs = [
        runs_root / "cirr" / "cirr-v41-dinov2" / "train" / "history.json",
        runs_root / "shoes" / "shoes-v41-dinov2" / "train" / "history.json",
        runs_root / "fashioniq" / "fiq-v41-dinov2-nodict" / "train" / "history.json",
    ]
    dinov2_eps = [2, 3, 3]  # best val epochs

    y_pos = np.arange(len(datasets))
    d3_means, d3_q10, d3_q50, d3_q90 = [], [], [], []
    d2_means = []
    for k, hist_p, ep in zip(keys, dinov2_runs, dinov2_eps):
        gs = audits[k]["gamma_stats"]
        d3_means.append(gs["mean"])
        d3_q10.append(gs["q10"])
        d3_q50.append(gs["q50"])
        d3_q90.append(gs["q90"])
        hist = load_json(hist_p)
        d2_val = next(r["train"]["hub_gamma"] for r in hist if r["epoch"] == ep)
        d2_means.append(float(d2_val))

    # Draw q10-q90 horizontal range bars + mean markers (SAVERA-style dumbbell/range plot)
    for i in range(len(datasets)):
        # DINOv3 q10-q90 band
        ax.plot([d3_q10[i], d3_q90[i]], [y_pos[i] + 0.12, y_pos[i] + 0.12],
                color=PALETTE["blue_mid"], lw=6.0, solid_capstyle="round", alpha=0.35, zorder=2)
        ax.scatter([d3_means[i]], [y_pos[i] + 0.12], s=95, color=PALETTE["blue_main"],
                   edgecolor="white", lw=1.2, zorder=4, label="DINOv3-L/16 (mean & q10–q90)" if i == 0 else None)
        ax.text(d3_q90[i] + 0.004, y_pos[i] + 0.12, f"{d3_means[i]:.3f}",
                va="center", ha="left", fontsize=9.2, fontweight="bold", color=PALETTE["blue_main"])

        # DINOv2 mean marker
        ax.scatter([d2_means[i]], [y_pos[i] - 0.14], s=85, marker="D", color=PALETTE["teal_main"],
                   edgecolor="white", lw=1.1, zorder=4, label="DINOv2-L/14 (best-ep mean)" if i == 0 else None)
        ax.text(d2_means[i] + 0.005, y_pos[i] - 0.14, f"{d2_means[i]:.3f}",
                va="center", ha="left", fontsize=8.8, fontweight="bold", color=PALETTE["teal_main"])

    # Upper bound gamma_max reference line
    ax.axvline(0.18, color=PALETTE["coral_main"], ls="--", lw=1.2, alpha=0.8)
    ax.text(0.176, 2.38, r"$\gamma_{\max}=0.18$", ha="right", va="top",
            fontsize=8.3, color=PALETTE["coral_main"], fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(datasets, fontsize=10.0, fontweight="bold")
    ax.set_xlim(0.0, 0.195)
    ax.set_ylim(-0.62, 2.75)
    ax.set_xlabel(r"Stop-Grad Gate $\gamma(T)$", fontsize=9.6)
    ax.grid(axis="x", color=PALETTE["grid"], lw=0.7, alpha=0.7)
    ax.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.95)

    # Add causal interpretation callout box cleanly at bottom
    ax.text(0.095, -0.54,
            "Zero domain tuning: CIRR < Shoes < FIQ\nreproduced across 9 seeds & 2 SSL backbones",
            ha="center", va="bottom", fontsize=7.7, color=PALETTE["ink"],
            bbox=dict(boxstyle="round,pad=0.25", fc=PALETTE["teal_soft"], ec=PALETTE["teal_main"], lw=0.8))


def main():
    args = parse_args()
    apply_style(base_font=10.5)

    audits = {
        "cirr": load_json(args.audit_root / "cirr" / "cirr-v41-ours" / "audit.json"),
        "fashioniq": load_json(args.audit_root / "fashioniq" / "fiq-v41-ours-nodict" / "audit.json"),
        "shoes": load_json(args.audit_root / "shoes" / "shoes-v41-ours" / "audit.json"),
    }

    fig = plt.figure(figsize=(16.2, 5.9))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.02, 1.32, 0.96], wspace=0.35,
                           left=0.025, right=0.985, top=0.84, bottom=0.11)

    ax_a = fig.add_subplot(gs[0, 0])
    gs_b = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=gs[0, 1], hspace=0.34)
    axes_b = [fig.add_subplot(gs_b[i, 0]) for i in range(3)]
    ax_c = fig.add_subplot(gs[0, 2])

    draw_panel_a_geometry(ax_a)
    draw_panel_b_telemetry(axes_b, audits)
    draw_panel_c_gate(ax_c, audits, args.runs_root)

    # Shen-Fei-style pastel narrative ribbons at top
    add_ribbon_header(fig, 0.025, 0.312, 0.895, 0.068,
                      "(A) Hyperspherical Regime Geometry",
                      PALETTE["amber_soft"], PALETTE["ink"], PALETTE["amber_main"], fontsize=10.8)
    add_ribbon_header(fig, 0.340, 0.695, 0.895, 0.068,
                      "(B) Empirical Proximity Telemetry & Partition of Unity",
                      PALETTE["blue_soft"], PALETTE["ink"], PALETTE["blue_mid"], fontsize=10.8)
    add_ribbon_header(fig, 0.740, 0.985, 0.895, 0.068,
                      "(C) Self-Calibrated Gate γ(T)",
                      PALETTE["teal_soft"], PALETTE["ink"], PALETTE["teal_main"], fontsize=10.8)

    out_paths = save_figure(fig, args.output_dir / "fig1_spherical_regimes", dpi=300)
    print("Saved:", [str(p) for p in out_paths], flush=True)


if __name__ == "__main__":
    main()
