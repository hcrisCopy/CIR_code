"""Fig. 3: Full-System Module Lift, Official Competitor-Proximity Tertiles, and Frozen Anchor ZCA Whitening.

100% data-driven from official eval_v2.py metrics.json and 3-seed rigorous audit JSONs (zero hardcoding):
  (A) Full-System Lift over Plain CLIP-H Baseline (v4_plain -> w/o DAE-Comp -> v4_base -> Full).
  (B) Official All-Tertile (Far / Mid / Near) Gains stratified by top-1 competitor proximity p_f
      alongside exact official same-weight global delta (zero cherry-picking, all tertiles shown).
  (C) Visual Evidence Source Swap (3-seed mean on FIQ 15.4k & FIQ 8.6k): Raw vs. Centered vs.
      Train-ZCA across Frozen CLIP, DINOv3, and DINOv2 (plus fine-tuned CLIP prox baseline).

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
from style import PALETTE, add_ribbon_header, add_section_card, apply_style, save_figure


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rigorous-root", type=Path, default=Path("../CIR_data/analysis/v41_rigorous_audit"))
    p.add_argument("--runs-root", type=Path, default=Path("../CIR_data/runs_v2"))
    p.add_argument("--output-dir", type=Path, default=Path("../CIR_data/analysis/vis_v41"))
    return p.parse_args()


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing required JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    args = parse_args()
    apply_style(base_font=10.0)

    def get_m(ds, run, tag, proto, key):
        d = load_json(args.runs_root / ds / run / "eval" / tag / "val" / "all" / "metrics.json")
        return float(d["results"][proto]["metrics"][key])

    bmarks = ["CIRR", "FIQ 15.4k", "FIQ 8.6k", "Shoes"]
    plain = [
        get_m("cirr", "cirr-v41-plain", "best", "cirr", "mean(R@5,Rs@1)"),
        get_m("fashioniq", "fiq-v41-plain-nodict", "best", "standard", "mean(R@10,R@50)"),
        get_m("fashioniq", "fiq-v41-plain-nodict", "best", "combiner", "mean(R@10,R@50)"),
        get_m("shoes", "shoes-v41-plain", "best", "shoes", "mean(R@1,R@10,R@50)"),
    ]
    no_comp = [
        get_m("cirr", "cirr-v41-no-dae-comp", "best_qb", "cirr", "mean(R@5,Rs@1)"),
        get_m("fashioniq", "fiq-v41-no-dae-comp-nodict", "best_qb", "standard", "mean(R@10,R@50)"),
        get_m("fashioniq", "fiq-v41-no-dae-comp-nodict", "best_qb", "combiner", "mean(R@10,R@50)"),
        get_m("shoes", "shoes-v41-no-dae-comp", "best_qb", "shoes", "mean(R@1,R@10,R@50)"),
    ]
    v4_base = [
        get_m("cirr", "cirr-v4-base", "best_qb", "cirr", "mean(R@5,Rs@1)"),
        get_m("fashioniq", "fiq-v4-base-nodict", "best_qb", "standard", "mean(R@10,R@50)"),
        get_m("fashioniq", "fiq-v4-base-nodict", "best_qb", "combiner", "mean(R@10,R@50)"),
        get_m("shoes", "shoes-v4-base", "best_qb", "shoes", "mean(R@1,R@10,R@50)"),
    ]
    full = [
        get_m("cirr", "cirr-v41-ours", "best_qb", "cirr", "mean(R@5,Rs@1)"),
        get_m("fashioniq", "fiq-v41-ours-nodict", "best_qb", "standard", "mean(R@10,R@50)"),
        get_m("fashioniq", "fiq-v41-ours-nodict", "best_qb", "combiner", "mean(R@10,R@50)"),
        get_m("shoes", "shoes-v41-ours", "best_qb", "shoes", "mean(R@1,R@10,R@50)"),
    ]

    # Official rigorous audit files (seed 42 for exact tertile counts; 3-seed summary for visual sources)
    r_cirr = load_json(args.rigorous_root / "cirr" / "cirr-v41-ours" / "rigorous_audit.json")["results"]["cirr"]
    r_fiq_s = load_json(args.rigorous_root / "fashioniq" / "fiq-v41-ours-nodict" / "rigorous_audit.json")["results"]["standard"]
    r_fiq_c = load_json(args.rigorous_root / "fashioniq" / "fiq-v41-ours-nodict" / "rigorous_audit.json")["results"]["combiner"]
    r_shoes = load_json(args.rigorous_root / "shoes" / "shoes-v41-ours" / "rigorous_audit.json")["results"]["shoes"]
    sum_fiq = load_json(args.rigorous_root / "fashioniq" / "summary_3seed.json")["protocols"]["standard"]

    fig = plt.figure(figsize=(16.8, 5.55))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.12, 1.15, 1.08], wspace=0.33,
                           left=0.052, right=0.980, top=0.775, bottom=0.145)

    # ---------------- Panel A: Full-System Lift over Plain CLIP-H ----------------
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_facecolor("white")
    x = np.arange(len(bmarks))
    w = 0.25

    gain_nocomp = [nc - p for nc, p in zip(no_comp, plain)]
    gain_dae = [b - p for b, p in zip(v4_base, plain)]
    gain_full = [f - p for f, p in zip(full, plain)]

    b_nc = ax_a.bar(x - w, gain_nocomp, width=w, color="#C9DDF0", edgecolor=PALETTE["blue_main"],
                    lw=1.1, label="w/o DAE-Comp", zorder=3)
    b_da = ax_a.bar(x, gain_dae, width=w, color="#89B3D9", edgecolor=PALETTE["blue_main"],
                    lw=1.1, label="Pure DAE (v4_base)", zorder=3)
    b_fu = ax_a.bar(x + w, gain_full, width=w, color=PALETTE["blue_main"], edgecolor="#1E3A5F",
                    lw=1.15, label="PPDS-CIR (Full)", zorder=3)

    for bars, col, bold in [(b_nc, PALETTE["slate"], False),
                            (b_da, PALETTE["blue_main"], False),
                            (b_fu, "#1E3A5F", True)]:
        for bar in bars:
            v = bar.get_height()
            ax_a.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"+{v:.2f}",
                      ha="center", va="bottom", fontsize=7.4 if not bold else 7.9,
                      fontweight="bold" if bold else "normal", color=col)

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(bmarks, fontweight="bold")
    ax_a.set_ylim(0.0, 5.15)
    ax_a.set_ylabel(r"Gain $\Delta$ over Plain CLIP-H Baseline (pp)")
    ax_a.grid(axis="y", color=PALETTE["grid"], lw=0.7)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.50, 1.15), ncol=3,
                fontsize=7.6, handlelength=1.1, columnspacing=0.6, frameon=False)

    # ---------------- Panel B: Official All-Tertile Competitor-p_f Gains (Zero Hardcoding!) ----------------
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_facecolor("white")
    r_list = [r_cirr, r_fiq_s, r_fiq_c, r_shoes]
    xb = np.arange(len(bmarks))
    wb = 0.23

    far_v = [r["cauchy_schwarz_and_regime_bins"]["by_top1_competitor_p"]["bins"]["Far"]["dAvg"] for r in r_list]
    mid_v = [r["cauchy_schwarz_and_regime_bins"]["by_top1_competitor_p"]["bins"]["Mid"]["dAvg"] for r in r_list]
    near_v = [r["cauchy_schwarz_and_regime_bins"]["by_top1_competitor_p"]["bins"]["Near"]["dAvg"] for r in r_list]
    glob_v = [r["decomp"]["Full"]["Avg"] - r["decomp"]["C"]["Avg"] for r in r_list]

    ax_b.axhline(0.0, color="#475569", lw=1.05, zorder=2)
    bf = ax_b.bar(xb - wb, far_v, width=wb, color=PALETTE["blue_soft"], edgecolor=PALETTE["blue_main"],
                  lw=1.15, label="Far Comp. (low $p_f$)", zorder=3)
    bm = ax_b.bar(xb, mid_v, width=wb, color=PALETTE["amber_soft"], edgecolor=PALETTE["amber_main"],
                  lw=1.15, label="Mid Comp.", zorder=3)
    bn = ax_b.bar(xb + wb, near_v, width=wb, color=PALETTE["coral_soft"], edgecolor=PALETTE["coral_main"],
                  lw=1.15, label="Near Comp. (high $p_f$)", zorder=3)
    ax_b.scatter(xb, glob_v, s=62, marker="D", facecolor="white", edgecolor=PALETTE["ink"],
                 lw=1.5, label="Official Global Δ", zorder=6)

    for bars, vals, col in [(bf, far_v, PALETTE["blue_main"]),
                            (bm, mid_v, PALETTE["amber_main"]),
                            (bn, near_v, PALETTE["coral_main"])]:
        for bar, v in zip(bars, vals):
            va = "bottom" if v >= 0 else "top"
            off = 0.03 if v >= 0 else -0.03
            ax_b.text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:+.2f}",
                      ha="center", va=va, fontsize=7.3, fontweight="bold", color=col)

    tick_lbls = [
        f"CIRR\n(n={r_cirr['cauchy_schwarz_and_regime_bins']['by_top1_competitor_p']['bins']['Near']['n']}/bin)",
        f"FIQ 15.4k\n(n={r_fiq_s['cauchy_schwarz_and_regime_bins']['by_top1_competitor_p']['bins']['Near']['n']}/bin)",
        f"FIQ 8.6k\n(n={r_fiq_c['cauchy_schwarz_and_regime_bins']['by_top1_competitor_p']['bins']['Near']['n']}/bin)",
        f"Shoes\n(n={r_shoes['cauchy_schwarz_and_regime_bins']['by_top1_competitor_p']['bins']['Near']['n']}/bin)",
    ]
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(tick_lbls, fontsize=8.0, fontweight="bold")
    ax_b.set_ylim(-0.68, 0.85)
    ax_b.set_ylabel(r"Same-Weight $\Delta$ Avg (Full $-$ C, pp)")
    ax_b.grid(axis="y", color=PALETTE["grid"], lw=0.7)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.50, 1.15), ncol=2,
                fontsize=7.3, handlelength=1.05, columnspacing=0.65, frameon=False)

    # ---------------- Panel C: Frozen Visual Anchor Whitening (Raw / Centered / ZCA, 3-Seed FIQ 15.4k) ----------------
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.set_facecolor("white")
    vis = sum_fiq["visual_sources_Avg"]
    base_ce = float(sum_fiq["decomp_Avg"]["C_plus_E_gated"]["mean"])
    ft_prox = float(vis["ft_clip_prox"]["fixed_gate"]["mean"])

    backbones = ["Frozen CLIP-H\n(Zero Extra Model)", "DINOv3-L/16\n(Main V4.1)", "DINOv2-L/14\n(SSL Swap)"]
    prefixes = ["clip", "dino", "dinov2"]
    xc = np.arange(len(backbones))
    wc = 0.24

    raw_v = [float(vis[f"{p}_raw"]["fixed_gate"]["mean"]) for p in prefixes]
    cen_v = [float(vis[f"{p}_centered"]["fixed_gate"]["mean"]) for p in prefixes]
    zca_v = [float(vis[f"{p}_zca"]["fixed_gate"]["mean"]) for p in prefixes]

    c1 = ax_c.bar(xc - wc, raw_v, width=wc, color="#E2E8F0", edgecolor="#64748B", lw=1.1, label="Raw [CLS]", zorder=3)
    c2 = ax_c.bar(xc, cen_v, width=wc, color=PALETTE["teal_soft"], edgecolor=PALETTE["teal_main"], lw=1.15, label="Centered", zorder=3)
    c3 = ax_c.bar(xc + wc, zca_v, width=wc, color=PALETTE["teal_main"], edgecolor="#225054", lw=1.2, label="Train-ZCA", zorder=3)

    ax_c.axhline(base_ce, color=PALETTE["rose_main"], lw=1.15, ls="--", label=f"No Visual P ({base_ce:.2f})", zorder=4)
    ax_c.axhline(ft_prox, color=PALETTE["amber_main"], lw=1.05, ls=":", label=f"Fine-Tuned CLIP ({ft_prox:.2f})", zorder=4)

    for bars, col, bold in [(c1, PALETTE["slate"], False), (c2, PALETTE["teal_main"], False), (c3, "#1D464A", True)]:
        for bar in bars:
            v = bar.get_height()
            ax_c.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.2f}",
                      ha="center", va="bottom", fontsize=7.3 if not bold else 7.8,
                      fontweight="bold" if bold else "normal", color=col)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(backbones, fontsize=8.0, fontweight="bold")
    ax_c.set_ylim(68.25, 69.85)
    ax_c.set_ylabel("FIQ 15.4k 3-Seed Mean Avg (%)")
    ax_c.grid(axis="y", color=PALETTE["grid"], lw=0.7)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.50, 1.15), ncol=3,
                fontsize=7.0, handlelength=1.0, columnspacing=0.5, frameon=False)

    pa, pb, pc = ax_a.get_position(), ax_b.get_position(), ax_c.get_position()
    c_a = (0.010, pa.x1 + 0.012)
    c_b = (pb.x0 - 0.048, pb.x1 + 0.012)
    c_c = (pc.x0 - 0.048, 0.990)

    add_section_card(fig, c_a[0], 0.024, c_a[1] - c_a[0], 0.946, "#FAFCFF", "#C9DDF2", lw=0.9)
    add_section_card(fig, c_b[0], 0.024, c_b[1] - c_b[0], 0.946, "#FFFDFA", "#ECD9BC", lw=0.9)
    add_section_card(fig, c_c[0], 0.024, c_c[1] - c_c[0], 0.946, "#F9FDFC", "#C2E2E0", lw=0.9)

    add_ribbon_header(fig, c_a[0] + 0.008, c_a[1] - 0.008, 0.892, 0.062,
                      "(A) Full-System Module Lift (vs. Plain CLIP-H)",
                      PALETTE["blue_soft"], PALETTE["ink"], "#B6D2EC", fontsize=10.1)
    add_ribbon_header(fig, c_b[0] + 0.008, c_b[1] - 0.008, 0.892, 0.062,
                      r"(B) Official Competitor-$p_f$ Tertile Gains (All Bins)",
                      PALETTE["amber_soft"], PALETTE["ink"], "#E4C598", fontsize=10.1)
    add_ribbon_header(fig, c_c[0] + 0.008, c_c[1] - 0.008, 0.892, 0.062,
                      "(C) Frozen Visual Anchor ZCA Effect (3-Seed FIQ)",
                      PALETTE["teal_soft"], PALETTE["ink"], "#A8D5D5", fontsize=10.1)

    out_paths = save_figure(fig, args.output_dir / "fig3_sensitivity_and_backbones", dpi=300)
    print("Saved:", [str(p) for p in out_paths], flush=True)


if __name__ == "__main__":
    main()
