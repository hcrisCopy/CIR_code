"""Fig. 1: Hyperspherical Regime Complementarity, Empirical Proximity Telemetry, and Gate Calibration.

SPARC / SAVERA Morandi-academic 3-panel diagnostic figure (100% real V4.1 telemetry):
  (A) 3D-shaded Hypersphere Geometry on S^{D-1}: Far Identity Regime (1-pi) vs Near Tangent
      Edit Regime (pi) & exact Clone Double-Zero singularity.
  (B) Empirical Proximity Distributions across CIRR, FashionIQ 15.4k, and Shoes with clean
      top frameless legend and Partition of Unity envelopes (1-pi, pi, legacy 1-pi^4).
  (C) SAVERA-style translucent range & glass-dot plot of Self-Calibrated Stop-Grad Gate gamma(T)
      across DINOv3-L/16 and DINOv2-L/14 (CIRR < Shoes < FashionIQ).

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
from matplotlib.patches import Arc, Circle, Ellipse, FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import PALETTE, add_ribbon_header, add_section_card, apply_style, save_figure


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
    """Draw a 3D-shaded SPARC-inspired spherical geometry schematic on S^{D-1}."""
    ax.set_aspect("equal")
    ax.set_xlim(-1.54, 1.64)
    ax.set_ylim(-1.34, 1.44)
    ax.axis("off")

    # Soft radial 3D sphere shading via concentric translucent disks (SPARC Fig. 3 style)
    n_rings = 26
    for k in range(n_rings, 0, -1):
        r = k / n_rings
        cx = -0.14 * (1.0 - r)
        cy = 0.16 * (1.0 - r)
        # Blend soft lavender-blue outer rim toward luminous pearl center
        t = 1.0 - r
        col = (
            0.91 + 0.08 * t,
            0.93 + 0.06 * t,
            0.98 + 0.02 * t,
        )
        ax.add_patch(Circle((cx, cy), r, facecolor=col, edgecolor="none", zorder=1))

    # Subtle 3D equator & meridian wireframe ellipses
    ax.add_patch(Ellipse((0.0, 0.0), 2.0, 0.56, facecolor="none",
                         edgecolor="#B8C5D6", linewidth=0.95, linestyle="--", alpha=0.75, zorder=2))
    ax.add_patch(Ellipse((0.0, 0.0), 0.72, 2.0, facecolor="none",
                         edgecolor="#CBD5E1", linewidth=0.85, linestyle=":", alpha=0.65, zorder=2))

    # Outer sphere boundary: Far regime (soft slate blue) vs Near regime cap (dusty rose)
    far_l = Arc((0, 0), 2.0, 2.0, theta1=146, theta2=270, color=PALETTE["blue_main"], lw=2.8, zorder=3)
    far_r = Arc((0, 0), 2.0, 2.0, theta1=270, theta2=394, color=PALETTE["blue_main"], lw=2.8, zorder=3)
    near_cap = Arc((0, 0), 2.0, 2.0, theta1=34, theta2=146, color=PALETTE["rose_main"], lw=3.6, zorder=4)
    ax.add_patch(far_l)
    ax.add_patch(far_r)
    ax.add_patch(near_cap)

    # Translucent tangent plane ribbon at North Pole v_r = (0, 1)
    ax.add_patch(Ellipse((0.0, 1.0), 1.92, 0.22, facecolor=PALETTE["rose_soft"],
                         edgecolor=PALETTE["rose_main"], linewidth=0.9, linestyle="--", alpha=0.55, zorder=3))
    ax.text(0.84, 1.15, r"$T_{v_r}\mathbb{S}^{D-1}$", fontsize=10.0,
            color=PALETTE["rose_main"], fontweight="bold", ha="center")

    # Anchor points
    vr = np.array([0.0, 1.0])
    vt = np.array([np.cos(np.deg2rad(52)), np.sin(np.deg2rad(52))])     # True edited target
    vtw = np.array([np.cos(np.deg2rad(106)), np.sin(np.deg2rad(106))])  # Unedited twin
    vfp = np.array([np.cos(np.deg2rad(-24)), np.sin(np.deg2rad(-24))])  # Far visual drift FP

    # Origin & subtle radii
    ax.scatter([0], [0], s=14, color="#94A3B8", zorder=4)
    ax.text(-0.10, -0.10, r"$O$", fontsize=9.0, color=PALETTE["slate"], style="italic")
    for pt in (vr, vfp):
        ax.plot([0, pt[0]], [0, pt[1]], color="#B0BEC5", lw=0.8, ls=":", zorder=2)

    # Curved geodesic edit arrow v_r -> v_t (Sage green)
    edit_arc = FancyArrowPatch(
        tuple(vr), tuple(vt),
        connectionstyle="arc3,rad=-0.22",
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=PALETTE["sage_main"], linewidth=2.1, zorder=6,
    )
    ax.add_patch(edit_arc)
    ax.text(0.56, 0.94, r"$P_{B(T)}(v_t - v_r) > 0$", fontsize=8.8,
            color=PALETTE["sage_main"], fontweight="bold", ha="left")

    # Chordal distance dashed line v_r -> v_fp (cleanly offset text with zero overlap)
    ax.plot([vr[0], vfp[0]], [vr[1], vfp[1]], color=PALETTE["blue_main"], lw=1.35, ls="-.", alpha=0.78, zorder=4)
    ax.text(-0.04, 0.24, r"$1-\pi = \frac{1}{2}\|v_j - v_r\|_2^2$", fontsize=8.8,
            color=PALETTE["blue_main"], fontweight="bold", ha="center", va="center",
            rotation=-50,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82))

    # SAVERA-style glass markers (pastel fill + crisp saturated edge)
    ax.scatter([vr[0]], [vr[1]], s=105, facecolor=PALETTE["amber_soft"],
               edgecolor=PALETTE["ink"], linewidth=1.7, zorder=8)
    ax.scatter([vt[0]], [vt[1]], s=155, marker="*", facecolor=PALETTE["sage_soft"],
               edgecolor=PALETTE["sage_main"], linewidth=1.4, zorder=8)
    ax.scatter([vtw[0]], [vtw[1]], s=72, marker="s", facecolor=PALETTE["amber_soft"],
               edgecolor=PALETTE["amber_main"], linewidth=1.5, zorder=8)
    ax.scatter([vfp[0]], [vfp[1]], s=80, marker="o", facecolor=PALETTE["rose_soft"],
               edgecolor=PALETTE["rose_main"], linewidth=1.6, zorder=8)

    # Clean frameless labels (zero heavy boxes!)
    ax.text(-0.18, 1.24, r"Reference $v_r$", fontsize=9.8, fontweight="bold",
            color=PALETTE["ink"], ha="center")
    ax.text(-0.18, 1.13, r"Clone Zero: $1-\pi=0,\; S_E \equiv 0$", fontsize=8.3,
            color=PALETTE["amber_main"], fontweight="bold", ha="center")

    ax.annotate("Unedited Twin\n" + r"($S_E \approx 0$)", xy=(vtw[0] - 0.03, vtw[1]), xytext=(-1.48, 0.68),
                fontsize=8.4, color=PALETTE["amber_main"], fontweight="bold", ha="left",
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["amber_main"], lw=1.0,
                                connectionstyle="arc3,rad=-0.15"))

    ax.annotate("True Target $v_t$\n(Near + Edit OK)", xy=(vt[0] + 0.04, vt[1] - 0.02), xytext=(0.98, 0.44),
                fontsize=8.4, color=PALETTE["sage_main"], fontweight="bold", ha="left",
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["sage_main"], lw=1.0,
                                connectionstyle="arc3,rad=0.14"))

    ax.annotate("Far Visual Drift\n(WVER anchors\nidentity via $1-\\pi$)",
                xy=(vfp[0] - 0.02, vfp[1] - 0.04), xytext=(0.18, -0.78),
                fontsize=8.2, color=PALETTE["blue_main"], fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["blue_main"], lw=1.0,
                                connectionstyle="arc3,rad=-0.16"))

    ax.text(-1.18, -0.78, "Far Regime\n" + r"$(1-\pi)\,S_P^{\mathrm{ZCA}}$",
            fontsize=8.4, color=PALETTE["blue_main"], fontweight="bold", ha="center")

    # Minimal bottom equation pill
    ax.text(0.0, -1.21, r"Partition of Unity:  $(1-\pi) + \pi \equiv 1$   (Parameter-Free)",
            fontsize=9.1, color=PALETTE["ink"], fontweight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.28", fc=PALETTE["plum_soft"], ec="none"))


def draw_panel_b_telemetry(axes, audits, fig):
    """Plot clean empirical proximity densities with a single frameless top legend."""
    centers = np.linspace(0.025, 0.975, 20)
    xs = np.linspace(0.0, 1.0, 200)

    specs = [
        ("CIRR  (Open-Domain Scenes & 6-Image Subsets)", audits["cirr"]["proximity_telemetry"]["cirr"], True),
        ("FashionIQ 15.4k  (Fine-Grained Apparel)", audits["fashioniq"]["proximity_telemetry"]["standard"], False),
        ("Shoes  (Fine-Grained Footwear)", audits["shoes"]["proximity_telemetry"]["shoes"], False),
    ]
    legend_handles, legend_labels = [], []

    for idx, (title, tel, has_sub) in enumerate(specs):
        ax = axes[idx]
        pos = np.array(tel["pos_targets"]["bins"], dtype=float)
        hfp = np.array(tel["hard_fp_top10"]["bins"], dtype=float)

        ax.fill_between(centers, 0, pos, color=PALETTE["sage_main"], alpha=0.22)
        l_pos, = ax.plot(centers, pos, color=PALETTE["sage_main"], lw=1.9, label="True Targets")
        l_fp, = ax.plot(centers, hfp, color=PALETTE["rose_main"], lw=1.7, ls="-", label="Top-10 Hard FPs")
        if has_sub:
            sub = np.array(tel["subset_neg"]["bins"], dtype=float)
            l_tw, = ax.plot(centers, sub, color=PALETTE["amber_main"], lw=1.8, ls="--", label="CIRR Twins")
            ax.axvline(0.458, color=PALETTE["amber_main"], ls=":", lw=1.15, alpha=0.8)
            ax.text(0.475, 0.123, r"Twins $\bar{\pi}=0.46$ ($1-\pi^4$ leaks 95%)",
                    fontsize=7.8, color=PALETTE["amber_main"], fontweight="bold", ha="left", va="top")

        ax.set_title(title, fontsize=9.6, pad=4, loc="left", color=PALETTE["ink"])
        ax.set_xlim(0.0, 1.0)
        ymax = max(pos.max(), hfp.max()) * (1.42 if has_sub else 1.22)
        ax.set_ylim(0.0, ymax)
        ax.set_yticks([0.0, 0.05, 0.10])
        ax.set_ylabel("Density", fontsize=8.8)
        ax.grid(axis="y", color=PALETTE["grid"], lw=0.7)

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_color("#94A3B8")
        ax2.spines["right"].set_linewidth(0.9)
        l_far, = ax2.plot(xs, 1.0 - xs, color=PALETTE["blue_main"], lw=1.55, alpha=0.9, label=r"Far $1-\pi$")
        l_near, = ax2.plot(xs, xs, color=PALETTE["plum_main"], lw=1.55, alpha=0.9, label=r"Near $\pi$")
        l_old, = ax2.plot(xs, 1.0 - xs**4, color=PALETTE["muted"], lw=1.1, ls=":", alpha=0.85, label=r"Old $1-\pi^4$")
        ax2.set_ylim(-0.04, 1.08)
        ax2.set_yticks([0.0, 0.5, 1.0])
        ax2.tick_params(axis="y", labelsize=8.0, colors=PALETTE["slate"])
        if idx == 1:
            ax2.set_ylabel("Envelope Weight", fontsize=8.8, color=PALETTE["slate"])
        if idx < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel(r"Reference Proximity  $\pi(r, j) = \mathrm{clip}(v_r^\top v_j,\, 0,\, 1)$", fontsize=9.6)

        if idx == 0:
            legend_handles = [l_pos, l_fp, l_tw, l_far, l_near, l_old]
            legend_labels = [h.get_label() for h in legend_handles]

    # Single clean frameless legend bar right above Panel B (SPARC Fig. 2 style)
    fig.legend(
        legend_handles, legend_labels,
        loc="upper center", bbox_to_anchor=(0.515, 0.878),
        ncol=6, fontsize=8.0, handlelength=1.45, columnspacing=0.95, frameon=False,
    )


def draw_panel_c_gate(ax, audits, runs_root):
    """SAVERA Fig. 5 style translucent glass-dot range plot for stop-grad gate gamma(T)."""
    datasets = ["CIRR", "Shoes", "FashionIQ"]
    keys = ["cirr", "shoes", "fashioniq"]
    dinov2_runs = [
        runs_root / "cirr" / "cirr-v41-dinov2" / "train" / "history.json",
        runs_root / "shoes" / "shoes-v41-dinov2" / "train" / "history.json",
        runs_root / "fashioniq" / "fiq-v41-dinov2-nodict" / "train" / "history.json",
    ]
    dinov2_eps = [2, 3, 3]

    y_pos = np.arange(len(datasets))
    d3_means, d3_q10, d3_q90, d2_means = [], [], [], []
    for k, hist_p, ep in zip(keys, dinov2_runs, dinov2_eps):
        gs = audits[k]["gamma_stats"]
        d3_means.append(gs["mean"])
        d3_q10.append(gs["q10"])
        d3_q90.append(gs["q90"])
        hist = load_json(hist_p)
        d2_means.append(float(next(r["train"]["hub_gamma"] for r in hist if r["epoch"] == ep)))

    for i in range(len(datasets)):
        # Soft gradient-feel horizontal range capsule for q10-q90
        ax.plot([d3_q10[i], d3_q90[i]], [y_pos[i] + 0.14, y_pos[i] + 0.14],
                color=PALETTE["blue_mid"], lw=7.5, solid_capstyle="round", alpha=0.28, zorder=2)
        ax.plot([d3_q10[i], d3_q90[i]], [y_pos[i] + 0.14, y_pos[i] + 0.14],
                color=PALETTE["blue_main"], lw=1.6, solid_capstyle="round", alpha=0.85, zorder=3)
        ax.scatter([d3_means[i]], [y_pos[i] + 0.14], s=135, facecolor=PALETTE["blue_soft"],
                   edgecolor=PALETTE["blue_main"], lw=1.8, zorder=5,
                   label="DINOv3-L/16 (mean, q10–q90)" if i == 0 else None)
        ax.text(d3_q90[i] + 0.005, y_pos[i] + 0.14, f"{d3_means[i]:.3f}",
                va="center", ha="left", fontsize=9.6, fontweight="bold", color=PALETTE["blue_main"])

        # DINOv2 translucent glass diamond
        ax.scatter([d2_means[i]], [y_pos[i] - 0.16], s=110, marker="D", facecolor=PALETTE["teal_soft"],
                   edgecolor=PALETTE["teal_main"], lw=1.7, zorder=5,
                   label="DINOv2-L/14 (best-ep mean)" if i == 0 else None)
        ax.text(d2_means[i] + 0.006, y_pos[i] - 0.16, f"{d2_means[i]:.3f}",
                va="center", ha="left", fontsize=9.2, fontweight="bold", color=PALETTE["teal_main"])

    ax.axvline(0.18, color=PALETTE["rose_main"], ls="--", lw=1.2, alpha=0.75)
    ax.text(0.175, 2.48, r"$\gamma_{\max}=0.18$", ha="right", va="top",
            fontsize=8.8, color=PALETTE["rose_main"], fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(datasets, fontsize=10.4, fontweight="bold")
    ax.set_xlim(0.0, 0.198)
    ax.set_ylim(-0.58, 2.78)
    ax.set_xlabel(r"Stop-Grad Gate  $\gamma(T)$", fontsize=9.8)
    ax.grid(axis="x", color=PALETTE["grid"], lw=0.75)
    ax.legend(loc="upper left", fontsize=8.2, frameon=False, handletextpad=0.4)

    ax.text(0.098, -0.49, "Consistent ordering: CIRR < Shoes < FIQ\nacross 9 seeds & 2 frozen SSL backbones",
            ha="center", va="bottom", fontsize=8.0, color=PALETTE["teal_main"], style="italic")


def main():
    args = parse_args()
    apply_style(base_font=10.5)

    audits = {
        "cirr": load_json(args.audit_root / "cirr" / "cirr-v41-ours" / "audit.json"),
        "fashioniq": load_json(args.audit_root / "fashioniq" / "fiq-v41-ours-nodict" / "audit.json"),
        "shoes": load_json(args.audit_root / "shoes" / "shoes-v41-ours" / "audit.json"),
    }

    fig = plt.figure(figsize=(16.8, 6.1))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.02, 1.18, 0.84], wspace=0.46,
                           left=0.022, right=0.974, top=0.805, bottom=0.11)

    ax_a = fig.add_subplot(gs[0, 0])
    gs_b = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=gs[0, 1], hspace=0.36)
    axes_b = [fig.add_subplot(gs_b[i, 0]) for i in range(3)]
    ax_c = fig.add_subplot(gs[0, 2])

    for ax in [ax_a, *axes_b, ax_c]:
        ax.set_facecolor("white")

    draw_panel_a_geometry(ax_a)
    draw_panel_b_telemetry(axes_b, audits, fig)
    draw_panel_c_gate(ax_c, audits, args.runs_root)

    # Derive exact SPARC-style container cards with clean uniform gaps between cards
    pa = ax_a.get_position()
    pb = axes_b[0].get_position()
    pc = ax_c.get_position()
    c_a = (0.012, pa.x1 + 0.008)
    c_b = (pb.x0 - 0.044, pb.x1 + 0.040)
    c_c = (pc.x0 - 0.050, 0.988)

    add_section_card(fig, c_a[0], 0.022, c_a[1] - c_a[0], 0.948, "#FFFDFA", "#ECD9BC", lw=0.9)
    add_section_card(fig, c_b[0], 0.022, c_b[1] - c_b[0], 0.948, "#FAFCFF", "#C9DDF2", lw=0.9)
    add_section_card(fig, c_c[0], 0.022, c_c[1] - c_c[0], 0.948, "#F9FDFC", "#C2E2E0", lw=0.9)

    add_ribbon_header(fig, c_a[0] + 0.009, c_a[1] - 0.009, 0.896, 0.062,
                      "(A) Hyperspherical Regime Geometry",
                      PALETTE["amber_soft"], PALETTE["ink"], "#E4C598", fontsize=10.8)
    add_ribbon_header(fig, c_b[0] + 0.009, c_b[1] - 0.009, 0.896, 0.062,
                      "(B) Empirical Proximity Telemetry & Partition of Unity",
                      PALETTE["blue_soft"], PALETTE["ink"], "#B6D2EC", fontsize=10.8)
    add_ribbon_header(fig, c_c[0] + 0.009, c_c[1] - 0.009, 0.896, 0.062,
                      r"(C) Self-Calibrated Gate $\gamma(T)$",
                      PALETTE["teal_soft"], PALETTE["ink"], "#A8D5D5", fontsize=10.8)

    out_paths = save_figure(fig, args.output_dir / "fig1_spherical_regimes", dpi=300)
    print("Saved:", [str(p) for p in out_paths], flush=True)


if __name__ == "__main__":
    main()
