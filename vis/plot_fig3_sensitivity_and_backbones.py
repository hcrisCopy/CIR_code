"""Fig. 3: Unified alpha_E Sensitivity Plateau, SSL Backbone Agnosticity, and Component Synergy.

Reads real V4.1 audit JSONs, DINOv2 swap metrics, and 3-seed metrics from ../CIR_data/ to generate
a 3-panel publication figure inspired by SAVERA Fig. 6 (hatched paired bars + red delta brackets)
and SPARC Fig. 2 (clean multi-series trend lines).

Run from CIR_code/:
  python vis/plot_fig3_sensitivity_and_backbones.py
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
    p.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    p.add_argument("--output-dir", type=Path, default=Path("../CIR_data/analysis/vis_v41"))
    return p.parse_args()


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing required JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    args = parse_args()
    apply_style(base_font=10.2)

    cirr_a = load_json(args.audit_root / "cirr" / "cirr-v41-ours" / "audit.json")
    fiq_a = load_json(args.audit_root / "fashioniq" / "fiq-v41-ours-nodict" / "audit.json")
    shoes_a = load_json(args.audit_root / "shoes" / "shoes-v41-ours" / "audit.json")

    # Official eval_v2 metrics for backbone swap & 3-seed std
    def get_m(ds, run, proto, key):
        d = load_json(args.runs_root / ds / run / "eval" / "best_qb" / "val" / "all" / "metrics.json")
        return float(d["results"][proto]["metrics"][key])

    v4_base = {
        "CIRR": get_m("cirr", "cirr-v4-base", "cirr", "mean(R@5,Rs@1)"),
        "FIQ 15.4k": get_m("fashioniq", "fiq-v4-base-nodict", "standard", "mean(R@10,R@50)"),
        "FIQ 8.6k": get_m("fashioniq", "fiq-v4-base-nodict", "combiner", "mean(R@10,R@50)"),
        "Shoes": get_m("shoes", "shoes-v4-base", "shoes", "mean(R@1,R@10,R@50)"),
    }
    dinov2 = {
        "CIRR": get_m("cirr", "cirr-v41-dinov2", "cirr", "mean(R@5,Rs@1)"),
        "FIQ 15.4k": get_m("fashioniq", "fiq-v41-dinov2-nodict", "standard", "mean(R@10,R@50)"),
        "FIQ 8.6k": get_m("fashioniq", "fiq-v41-dinov2-nodict", "combiner", "mean(R@10,R@50)"),
        "Shoes": get_m("shoes", "shoes-v41-dinov2", "shoes", "mean(R@1,R@10,R@50)"),
    }
    dinov3 = {
        "CIRR": get_m("cirr", "cirr-v41-ours", "cirr", "mean(R@5,Rs@1)"),
        "FIQ 15.4k": get_m("fashioniq", "fiq-v41-ours-nodict", "standard", "mean(R@10,R@50)"),
        "FIQ 8.6k": get_m("fashioniq", "fiq-v41-ours-nodict", "combiner", "mean(R@10,R@50)"),
        "Shoes": get_m("shoes", "shoes-v41-ours", "shoes", "mean(R@1,R@10,R@50)"),
    }

    fig = plt.figure(figsize=(15.4, 5.2))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.12, 1.20, 1.08], wspace=0.28,
                           left=0.05, right=0.985, top=0.82, bottom=0.14)

    # ---------------- Panel A: Sensitivity over alpha_E ----------------
    ax_a = fig.add_subplot(gs[0, 0])
    alphas = [0.00, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
    a_keys = [f"{a:.2f}" for a in alphas]

    series_a = [
        ("CIRR val", cirr_a["results"]["cirr"], PALETTE["blue_main"], "o", "-"),
        ("FIQ 15.4k", fiq_a["results"]["standard"], PALETTE["amber_main"], "s", "-"),
        ("FIQ 8.6k", fiq_a["results"]["combiner"], PALETTE["teal_main"], "^", "--"),
        ("Shoes val", shoes_a["results"]["shoes"], PALETTE["coral_main"], "D", "-."),
    ]
    ax_a.axvspan(0.20, 0.30, facecolor=PALETTE["amber_soft"], alpha=0.45, zorder=0)
    ax_a.axvline(0.25, color=PALETTE["amber_main"], ls="--", lw=1.4, zorder=1)
    ax_a.axhline(0.0, color="#64748B", ls=":", lw=1.1, zorder=1)

    for name, res_d, col, mk, ls in series_a:
        ref_clip = float(res_d["decomp"]["ab_clip"]["Avg"])
        ys = [float(res_d["alpha_sweep"][ak]["Avg"]) - ref_clip for ak in a_keys]
        ax_a.plot(alphas, ys, color=col, lw=2.0, ls=ls, marker=mk, markersize=5.2,
                  markerfacecolor="white", markeredgewidth=1.6, label=name, zorder=3)

    ax_a.text(0.254, 0.51, r"Unified $\alpha_E=0.25$", fontsize=8.4,
              fontweight="bold", color=PALETTE["amber_main"], va="top")
    ax_a.set_xlim(-0.02, 0.47)
    ax_a.set_ylim(-0.46, 0.56)
    ax_a.set_xlabel(r"Near-Regime Edit Weight $\alpha_E$")
    ax_a.set_ylabel(r"$\Delta$ Score vs. Pure CLIP (`ab_clip`)")
    ax_a.grid(True, color=PALETTE["grid"], lw=0.6, alpha=0.6)
    ax_a.legend(loc="lower left", ncol=2, fontsize=8.0, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # ---------------- Panel B: SSL Backbone Swap (SAVERA Fig. 6 Hatched Paired Bars) ----------------
    ax_b = fig.add_subplot(gs[0, 1])
    bmarks = ["CIRR", "FIQ 15.4k", "FIQ 8.6k", "Shoes"]
    x = np.arange(len(bmarks))
    w = 0.28

    d2_gain = [dinov2[b] - v4_base[b] for b in bmarks]
    d3_gain = [dinov3[b] - v4_base[b] for b in bmarks]

    bars_d2 = ax_b.bar(x - w / 2, d2_gain, width=w, color=PALETTE["teal_soft"],
                       edgecolor=PALETTE["teal_main"], linewidth=1.5, hatch="///",
                       label="PPDS-CIR + DINOv2-ViT-L/14", zorder=3)
    bars_d3 = ax_b.bar(x + w / 2, d3_gain, width=w, color=PALETTE["blue_soft"],
                       edgecolor=PALETTE["blue_main"], linewidth=1.5, hatch="\\\\\\",
                       label="PPDS-CIR + DINOv3-ViT-L/16", zorder=3)

    ax_b.axhline(0.0, color=PALETTE["ink"], lw=1.2, zorder=2)
    for bar, val in zip(bars_d2, d2_gain):
        ax_b.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"+{val:.2f}",
                  ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=PALETTE["teal_main"])
    for bar, val in zip(bars_d3, d3_gain):
        ax_b.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"+{val:.2f}",
                  ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=PALETTE["blue_main"])

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(bmarks, fontweight="bold")
    ax_b.set_ylim(0.0, 0.62)
    ax_b.set_ylabel(r"Net Gain $\Delta$ over Pure CLIP (`v4_base`)")
    ax_b.grid(axis="y", color=PALETTE["grid"], lw=0.65, alpha=0.65)
    ax_b.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", edgecolor="#E2E8F0")
    ax_b.text(0.5, 0.80, "4/4 positive gains on BOTH\nDINOv2 & DINOv3 (backbone-agnostic)",
              transform=ax_b.transAxes, ha="center", va="top", fontsize=8.0, color=PALETTE["ink"],
              bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1"))

    # ---------------- Panel C: Component Synergy (Same-weight Decomposition) ----------------
    ax_c = fig.add_subplot(gs[0, 2])
    c_bmarks = ["CIRR val", "FIQ 15.4k", "FIQ 8.6k"]
    c_srcs = [cirr_a["results"]["cirr"]["decomp"], fiq_a["results"]["standard"]["decomp"], fiq_a["results"]["combiner"]["decomp"]]
    xc = np.arange(len(c_bmarks))
    wc = 0.24

    g_zca = [s["ab_zca"]["Avg"] - s["ab_clip"]["Avg"] for s in c_srcs]
    g_edit = [s["ab_edit"]["Avg"] - s["ab_clip"]["Avg"] for s in c_srcs]
    g_full = [s["ppds_full"]["Avg"] - s["ab_clip"]["Avg"] for s in c_srcs]

    b1 = ax_c.bar(xc - wc, g_zca, width=wc, color=PALETTE["teal_soft"], edgecolor=PALETTE["teal_main"],
                  lw=1.3, hatch="///", label=r"+ ZCA-SSL $(1-\pi)$", zorder=3)
    b2 = ax_c.bar(xc, g_edit, width=wc, color=PALETTE["amber_soft"], edgecolor=PALETTE["amber_main"],
                  lw=1.3, hatch="...", label=r"+ $B(T)$ $(\pi \cdot S_E)$", zorder=3)
    b3 = ax_c.bar(xc + wc, g_full, width=wc, color=PALETTE["blue_main"], edgecolor=PALETTE["ink"],
                  lw=1.3, label="Full PPDS-CIR", zorder=3)
    ax_c.axhline(0.0, color=PALETTE["ink"], lw=1.2, zorder=2)

    for bars, col in [(b1, PALETTE["teal_main"]), (b2, PALETTE["amber_main"]), (b3, PALETTE["blue_main"])]:
        for bar in bars:
            v = bar.get_height()
            va = "bottom" if v >= 0 else "top"
            off = 0.015 if v >= 0 else -0.018
            ax_c.text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:+.2f}",
                      ha="center", va=va, fontsize=7.8, fontweight="bold", color=col)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(c_bmarks, fontweight="bold")
    ax_c.set_ylim(-0.18, 0.58)
    ax_c.set_ylabel(r"$\Delta$ over Same-Weight `ab_clip`")
    ax_c.grid(axis="y", color=PALETTE["grid"], lw=0.65, alpha=0.65)
    ax_c.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    add_ribbon_header(fig, 0.05, 0.345, 0.885, 0.068,
                      r"(A) Single-Parameter $\alpha_E$ Plateau",
                      PALETTE["amber_soft"], PALETTE["ink"], PALETTE["amber_main"], fontsize=10.5)
    add_ribbon_header(fig, 0.375, 0.680, 0.885, 0.068,
                      "(B) SSL Backbone Agnosticity (DINOv2 vs. DINOv3)",
                      PALETTE["teal_soft"], PALETTE["ink"], PALETTE["teal_main"], fontsize=10.5)
    add_ribbon_header(fig, 0.710, 0.985, 0.885, 0.068,
                      "(C) Dual-Channel Component Synergy",
                      PALETTE["blue_soft"], PALETTE["ink"], PALETTE["blue_mid"], fontsize=10.5)

    out_paths = save_figure(fig, args.output_dir / "fig3_sensitivity_and_backbones", dpi=300)
    print("Saved:", [str(p) for p in out_paths], flush=True)


if __name__ == "__main__":
    main()
