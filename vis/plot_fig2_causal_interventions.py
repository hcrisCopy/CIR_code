"""Fig. 2: Rigorous 3-Seed Counterfactual & Constant-Fusion Audit (Official metrics.py Parity).

Reads strictly from `../CIR_data/analysis/v41_rigorous_audit/<dataset>/summary_3seed.json`
(seeds 42/43/44, bit-exact official `metrics.rank_query` ranking across all 4 protocols):
  - True two-sided swap (train-RMS matched), within-query p permutation (5 repeats),
    equal-RMS constant fusion, zero-leakage train-selected constant fusion, single-factor
    P/E inversions (train-RMS matched), same-reference shuffled caption B(T'), and shuffled SSL.
  - Displays both negative and positive shifts neutrally with 3-seed standard deviation bars.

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
    p.add_argument("--rigorous-root", type=Path, default=Path("../CIR_data/analysis/v41_rigorous_audit"))
    p.add_argument("--output-dir", type=Path, default=Path("../CIR_data/analysis/vis_v41"))
    return p.parse_args()


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing rigorous summary file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def get_delta_3seed(proto_sum, src_group, key, subkey=None):
    """Compute paired 3-seed mean and std of (intervention - Full) in percentage points."""
    full_v = np.array(proto_sum["decomp_Avg"]["Full"]["values"], dtype=np.float64)
    if src_group == "cf_rms":
        int_v = np.array(proto_sum["counterfactuals_rms_Avg"][key]["values"], dtype=np.float64)
    elif src_group == "cf_raw":
        int_v = np.array(proto_sum["counterfactuals_raw_Avg"][key]["values"], dtype=np.float64)
    elif src_group == "const":
        int_v = np.array(proto_sum["constant_fusion_vs_Full"][key]["Avg"]["values"], dtype=np.float64)
    elif src_group == "dir":
        int_v = np.array(proto_sum["direction_and_pact_Avg"][key][subkey]["values"], dtype=np.float64)
    else:
        raise ValueError(f"Unknown src_group {src_group!r}")
    diff = int_v - full_v
    return float(diff.mean()), float(diff.std(ddof=1)) if len(diff) > 1 else 0.0


def main():
    args = parse_args()
    apply_style(base_font=10.2)

    s_cirr = load_json(args.rigorous_root / "cirr" / "summary_3seed.json")["protocols"]["cirr"]
    s_fiq_std = load_json(args.rigorous_root / "fashioniq" / "summary_3seed.json")["protocols"]["standard"]
    s_fiq_cmb = load_json(args.rigorous_root / "fashioniq" / "summary_3seed.json")["protocols"]["combiner"]
    s_shoes = load_json(args.rigorous_root / "shoes" / "summary_3seed.json")["protocols"]["shoes"]

    controls = [
        ("cf_rms", "TRUE_INVERT_BOTH", None,
         r"True Swap (RMS): $\gamma p P + \alpha(1-p)E$", "partition"),
        ("cf_raw", "PERM_p_IN_QUERY_5rep", None,
         r"Permute $p_j$ in Query (5$\times$, Raw)", "partition"),
        ("const", "equal_rms_qgate_agammaP_bE", None,
         r"Equal-RMS Const: $a\gamma P + bE$", "const"),
        ("const", "train_selected_qgate_agammaP_bE", None,
         r"Train-Selected Const: $a\gamma P + bE$", "const"),
        ("cf_rms", "INVERT_P_ONLY", None,
         r"Invert $P$ Only (RMS): $\gamma p P + \alpha p E$", "factor"),
        ("cf_rms", "INVERT_E_ONLY", None,
         r"Invert $E$ Only (RMS): $\gamma(1-p)P + \alpha(1-p)E$", "factor"),
        ("dir", "SameRef_DiffCap_B", "with_P",
         r"Same-Ref Diff-Cap $B(T')$ (mixed)", "signal"),
        ("cf_rms", "DINO_SHUF", None,
         r"Shuffle Gallery ZCA-SSL ($P_{\mathrm{shuf}}$)", "signal"),
    ]

    panels = [
        (f"A. CIRR val  (Full = {s_cirr['decomp_Avg']['Full']['mean']:.2f} ± {s_cirr['decomp_Avg']['Full']['std']:.2f})", s_cirr),
        (f"B. FashionIQ 15.4k  (Full = {s_fiq_std['decomp_Avg']['Full']['mean']:.2f} ± {s_fiq_std['decomp_Avg']['Full']['std']:.2f})", s_fiq_std),
        (f"C. FashionIQ 8.6k  (Full = {s_fiq_cmb['decomp_Avg']['Full']['mean']:.2f} ± {s_fiq_cmb['decomp_Avg']['Full']['std']:.2f})", s_fiq_cmb),
        (f"D. Shoes val  (Full = {s_shoes['decomp_Avg']['Full']['mean']:.2f} ± {s_shoes['decomp_Avg']['Full']['std']:.2f})", s_shoes),
    ]

    fig = plt.figure(figsize=(15.0, 7.8))
    add_section_card(fig, 0.015, 0.024, 0.970, 0.948, "#FCFCFE", "#DDD6EC", lw=0.9)

    gs = gridspec.GridSpec(2, 2, hspace=0.34, wspace=0.20,
                           left=0.275, right=0.968, top=0.818, bottom=0.095)

    y_pos = np.arange(len(controls))[::-1]
    labels = [c[3] for c in controls]

    for p_idx, (title, proto_sum) in enumerate(panels):
        ax = fig.add_subplot(gs[p_idx // 2, p_idx % 2])
        ax.set_facecolor("white")

        means, stds = [], []
        for grp, k, subk, _, _ in controls:
            m, s = get_delta_3seed(proto_sum, grp, k, subk)
            means.append(m)
            stds.append(s)

        # Clean dividers separating (1) partition/const vs (2) single-factor vs (3) signal content
        ax.axhline(3.5, color="#CBD5E1", lw=0.85, ls="--", zorder=1)
        ax.axhline(1.5, color="#CBD5E1", lw=0.85, ls="--", zorder=1)
        ax.axvline(0.0, color="#64748B", lw=1.05, alpha=0.85, zorder=2)

        lo_x = min(m - s for m, s in zip(means, stds))
        hi_x = max(m + s for m, s in zip(means, stds))
        xmin = min(lo_x - 0.34, -0.75)
        xmax = max(hi_x + 0.28, 0.32)
        span = xmax - xmin

        for y, m, s, (_, _, _, _, ctype) in zip(y_pos, means, stds, controls):
            if m < -0.02:
                if ctype in ("partition", "const"):
                    edge, fill = PALETTE["rose_main"], PALETTE["rose_soft"]
                else:
                    edge, fill = PALETTE["blue_main"], PALETTE["blue_soft"]
            elif m > 0.02:
                edge, fill = PALETTE["teal_main"], PALETTE["teal_soft"]
            else:
                edge, fill = "#94A3B8", "#F1F5F9"

            ax.plot([0.0, m], [y, y], color=edge, lw=2.1, alpha=0.82, solid_capstyle="round", zorder=3)
            ax.errorbar([m], [y], xerr=[s], fmt="none", ecolor=edge, elinewidth=1.1, capsize=2.8, alpha=0.85, zorder=4)
            ax.scatter([m], [y], s=105, facecolor=fill, edgecolor=edge, lw=1.7, zorder=5)

            ha = "right" if m < 0 else "left"
            pad = -(s + 0.028 * span) if m < 0 else (s + 0.028 * span)
            ax.text(m + pad, y, f"{m:+.2f}", va="center", ha=ha, fontsize=8.5,
                    fontweight="bold" if abs(m) >= 0.15 else "normal",
                    color=edge if abs(m) > 0.02 else PALETTE["slate"])

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(-0.65, 7.65)
        ax.set_yticks(y_pos)
        if p_idx % 2 == 0:
            ax.set_yticklabels(labels, fontsize=8.8)
        else:
            ax.set_yticklabels([])
        ax.set_title(title, fontsize=10.2, loc="left", pad=7, color=PALETTE["ink"])
        ax.grid(axis="x", color=PALETTE["grid"], lw=0.7)
        if p_idx >= 2:
            ax.set_xlabel(r"3-Seed Paired $\Delta$ Avg vs. Full PPDS-CIR (pp, mean ± std)", fontsize=9.2)

    handles = [
        Line2D([0], [0], color=PALETTE["rose_main"], lw=2.1, marker="o", markersize=8.2,
               markerfacecolor=PALETTE["rose_soft"], markeredgecolor=PALETTE["rose_main"], markeredgewidth=1.6,
               label="Partition / Constant Control (< 0)"),
        Line2D([0], [0], color=PALETTE["blue_main"], lw=2.1, marker="o", markersize=8.2,
               markerfacecolor=PALETTE["blue_soft"], markeredgecolor=PALETTE["blue_main"], markeredgewidth=1.6,
               label="Single-Factor / Signal Control (< 0)"),
        Line2D([0], [0], color=PALETTE["teal_main"], lw=2.1, marker="o", markersize=8.2,
               markerfacecolor=PALETTE["teal_soft"], markeredgecolor=PALETTE["teal_main"], markeredgewidth=1.6,
               label="Control Higher than Full (> 0)"),
        Line2D([0], [0], color="#94A3B8", lw=2.0, marker="o", markersize=7.8,
               markerfacecolor="#F1F5F9", markeredgecolor="#94A3B8", markeredgewidth=1.5,
               label="Neutral (|Δ| ≤ 0.02)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.60, 0.888),
               ncol=4, fontsize=8.4, frameon=False, columnspacing=1.2)

    add_ribbon_header(
        fig, 0.028, 0.972, 0.904, 0.054,
        "Rigorous 3-Seed Counterfactual & Constant-Fusion Audit (Official metrics.py Parity)",
        PALETTE["plum_soft"], PALETTE["ink"], "#C9BCE4", fontsize=10.8,
    )

    out_paths = save_figure(fig, args.output_dir / "fig2_causal_interventions", dpi=300)
    print("Saved:", [str(p) for p in out_paths], flush=True)


if __name__ == "__main__":
    main()
