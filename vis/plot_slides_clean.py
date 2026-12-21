r"""Generate clean single-purpose figures and cropped real case photos for the oral slide deck.

Produces:
  1. slide_fig_zca.png         : Single-panel 3-seed FIQ 15.4k visual anchor ablation (Raw / Centered / ZCA).
  2. slide_fig_pt_boundary.png : Single-panel 3-seed target-p_t gain & failure boundaries (Far / Mid / Near).
  3. slide_cases/*.jpg         : Clean square thumbnails of verified real cases across CIRR, FashionIQ, and Shoes.

Run from CIR_code/:
  python vis/plot_slides_clean.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import PALETTE, apply_style


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit-root", type=Path, default=Path("../CIR_data/analysis/v41_rigorous_audit"))
    p.add_argument("--addon-root", type=Path, default=Path("../CIR_data/analysis/v41_round2_addon"))
    p.add_argument("--vis-dir", type=Path, default=Path("../CIR_data/analysis/vis_v41"))
    p.add_argument("--output-dir", type=Path, default=Path("../CIR_data/analysis/vis_v41/slide_assets"))
    return p.parse_args()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_square_jpg(src_path, dst_path, size=360):
    with Image.open(src_path) as im:
        im = im.convert("RGB")
        im = ImageOps.contain(im, (size, size), method=Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (size, size), (255, 255, 255))
        canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
        canvas.save(dst_path, quality=93, optimize=True)


def plot_zca_single(audit_root, out_path):
    """Single clean bar chart: Raw vs Centered vs Train-ZCA on FIQ 15.4k (3-seed)."""
    fiq_s = load_json(audit_root / "fashioniq" / "summary_3seed.json")["protocols"]["standard"]
    vs = fiq_s["visual_sources_Avg"]
    base_c = fiq_s["decomp_Avg"]["C"]["mean"]

    anchors = ["Frozen CLIP\n(Pre-FT)", "DINOv3-L/16\n(Frozen)", "DINOv2-L/14\n(Frozen)"]
    keys_raw = ["clip_raw", "dino_raw", "dinov2_raw"]
    keys_cen = ["clip_centered", "dino_centered", "dinov2_centered"]
    keys_zca = ["clip_zca", "dino_zca", "dinov2_zca"]

    raw_m = [vs[k]["fixed_gate"]["mean"] for k in keys_raw]
    cen_m = [vs[k]["fixed_gate"]["mean"] for k in keys_cen]
    zca_m = [vs[k]["fixed_gate"]["mean"] for k in keys_zca]
    zca_s = [vs[k]["fixed_gate"]["std"] for k in keys_zca]

    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    x = np.arange(len(anchors))
    w = 0.24

    ax.bar(x - w, raw_m, width=w, color="#F3E4E8", edgecolor=PALETTE["rose_main"], lw=1.3, label="Raw", zorder=3)
    ax.bar(x, cen_m, width=w, color=PALETTE["amber_soft"], edgecolor=PALETTE["amber_main"], lw=1.3, label="Centered", zorder=3)
    ax.bar(x + w, zca_m, width=w, yerr=zca_s, color=PALETTE["teal_soft"], edgecolor=PALETTE["teal_main"], lw=1.5,
           capsize=3.0, error_kw=dict(ecolor=PALETTE["ink"], lw=1.1), label="Train-ZCA (Ours)", zorder=4)

    ax.axhline(base_c, color=PALETTE["slate"], lw=1.2, ls="--", zorder=2)
    ax.text(2.42, base_c + 0.035, f"Base C ({base_c:.2f})", ha="right", va="bottom",
            fontsize=8.6, color=PALETTE["slate"], fontweight="bold")

    for xi, r_v, c_v, z_v, z_sd in zip(x, raw_m, cen_m, zca_m, zca_s):
        ax.text(xi - w, r_v + 0.04, f"{r_v:.2f}", ha="center", va="bottom", fontsize=8.3, color=PALETTE["rose_main"])
        ax.text(xi, c_v + 0.04, f"{c_v:.2f}", ha="center", va="bottom", fontsize=8.3, color=PALETTE["amber_main"])
        ax.text(xi + w, z_v + z_sd + 0.05, f"{z_v:.2f}", ha="center", va="bottom",
                fontsize=9.0, fontweight="bold", color=PALETTE["teal_main"])

    ax.set_xticks(x)
    ax.set_xticklabels(anchors, fontsize=9.8, fontweight="bold")
    ax.set_ylabel("FashionIQ 15.4k Mean (%)", fontsize=10.0, fontweight="bold")
    ax.set_ylim(68.25, 70.10)
    ax.grid(axis="y", color=PALETTE["grid"], lw=0.75)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=False, fontsize=9.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_pt_boundary_single(audit_root, out_path):
    """Single clean chart: 3-seed Full - C gain across target-p_t tertiles (Far / Mid / Near)."""
    specs = [
        ("CIRR\nval", "cirr", ["cirr-v41-ours", "cirr-v41-ours-s43", "cirr-v41-ours-s44"], "cirr"),
        ("FIQ\n15.4k", "fashioniq", ["fiq-v41-ours-nodict", "fiq-v41-ours-nodict-s43", "fiq-v41-ours-nodict-s44"], "standard"),
        ("FIQ\n8.6k", "fashioniq", ["fiq-v41-ours-nodict", "fiq-v41-ours-nodict-s43", "fiq-v41-ours-nodict-s44"], "combiner"),
        ("Shoes\nval", "shoes", ["shoes-v41-ours", "shoes-v41-ours-s43", "shoes-v41-ours-s44"], "shoes"),
    ]
    bins = ["Far", "Mid", "Near"]
    data = {b: [] for b in bins}
    for _, ds, runs, proto in specs:
        per_bin = {b: [] for b in bins}
        for r in runs:
            d = load_json(audit_root / ds / r / "rigorous_audit.json")
            btp = d["results"][proto]["cauchy_schwarz_and_regime_bins"]["by_target_p"]["bins"]
            for b in bins:
                per_bin[b].append(float(btp[b]["dAvg"]))
        for b in bins:
            data[b].append(per_bin[b])

    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    x = np.arange(len(specs))
    w = 0.24
    offs = [-w, 0.0, w]
    fills = [PALETTE["rose_soft"], PALETTE["sage_soft"], PALETTE["blue_soft"]]
    edges = [PALETTE["rose_main"], PALETTE["sage_main"], PALETTE["blue_main"]]
    lbls = ["Far target (low p)", "Mid target (mid p)", "Near target (high p)"]

    ax.axhline(0.0, color=PALETTE["ink"], lw=1.25, zorder=2)

    for b, off, fc, ec, lbl in zip(bins, offs, fills, edges, lbls):
        vals_list = data[b]
        means = [float(np.mean(vs)) for vs in vals_list]
        ax.bar(x + off, means, width=w, color=fc, edgecolor=ec, lw=1.35, label=lbl, zorder=3)
        for xi, vs, mv in zip(x, vals_list, means):
            jitter = np.linspace(-0.045, 0.045, len(vs))
            ax.scatter(np.full(len(vs), xi + off) + jitter, vs, s=22,
                       facecolor="white", edgecolor=ec, lw=1.2, zorder=5)
            v_ext = max(vs) if mv >= 0 else min(vs)
            dy = 0.08 if mv >= 0 else -0.09
            va = "bottom" if mv >= 0 else "top"
            ax.text(xi + off, v_ext + dy, f"{mv:+.2f}", ha="center", va=va,
                    fontsize=8.2, fontweight="bold", color=ec)

    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in specs], fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Full − Base C  (Δ pp, 3 Seeds)", fontsize=10.0, fontweight="bold")
    ax.set_ylim(-1.75, 1.90)
    ax.grid(axis="y", color=PALETTE["grid"], lw=0.75)

    handles = [
        Patch(facecolor=fc, edgecolor=ec, lw=1.3, label=lbl)
        for fc, ec, lbl in zip(fills, edges, lbls)
    ] + [
        Line2D([0], [0], color="none", marker="o", markersize=5.5,
               markerfacecolor="white", markeredgecolor=PALETTE["ink"], markeredgewidth=1.2, label="Individual seed")
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False, fontsize=8.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def export_cases(vis_dir, addon_root, cases_dir):
    cases_dir.mkdir(parents=True, exist_ok=True)
    legacy = load_json(vis_dir / "fig4_cases_meta.json")
    cirr_addon = load_json(addon_root / "cirr" / "cirr-v41-ours" / "round2_addon.json")["results"]["cirr"]["uvs_boundary_vs_C"]
    fiq_addon = load_json(addon_root / "fashioniq" / "fiq-v41-ours-nodict" / "round2_addon.json")["results"]["standard"]["uvs_boundary_vs_C"]
    shoes_addon = load_json(addon_root / "shoes" / "shoes-v41-ours" / "round2_addon.json")["results"]["shoes"]["uvs_boundary_vs_C"]

    def find_key(lst, key):
        return next(x for x in lst if x["query_key"] == key)

    picks = [
        ("cirr_sled", legacy[0]["ref_path"], legacy[0]["fp_path"], legacy[0]["tgt_path"]),
        ("shoes_asics", legacy[2]["ref_path"], legacy[2]["fp_path"], legacy[2]["tgt_path"]),
    ]

    for tag, item in [
        ("cirr_pos_29618", find_key(cirr_addon["top_symmetric_pos_cases"], "29618")),
        ("cirr_neg_38418", find_key(cirr_addon["top_symmetric_neg_cases"], "38418")),
        ("fiq_pos_dress1211", find_key(fiq_addon["top_symmetric_pos_cases"], "dress/1211")),
        ("fiq_pos_shirt1803", find_key(fiq_addon["top_symmetric_pos_cases"], "shirt/1803")),
        ("fiq_pos_dress35", find_key(fiq_addon["top_symmetric_pos_cases"], "dress/35")),
        ("fiq_neg_toptee862", find_key(fiq_addon["top_symmetric_neg_cases"], "toptee/862")),
        ("fiq_neg_shirt991", find_key(fiq_addon["top_symmetric_neg_cases"], "shirt/991")),
        ("shoes_pos_653", find_key(shoes_addon["top_symmetric_pos_cases"], "shoes/653")),
    ]:
        picks.append((tag, item["ref_path"], item["comp_path"], item["tgt_path"]))

    for tag, rp, cp, tp in picks:
        save_square_jpg(rp, cases_dir / f"{tag}_ref.jpg")
        save_square_jpg(cp, cases_dir / f"{tag}_wrong.jpg")
        save_square_jpg(tp, cases_dir / f"{tag}_tgt.jpg")
    print(f"Exported {len(picks)} case triplets to {cases_dir}", flush=True)


def main():
    args = parse_args()
    apply_style(base_font=10.0)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_zca_single(args.audit_root, args.output_dir / "slide_fig_zca.png")
    plot_pt_boundary_single(args.audit_root, args.output_dir / "slide_fig_pt_boundary.png")
    export_cases(args.vis_dir, args.addon_root, args.output_dir / "cases")
    print("Done generating clean slide assets:", args.output_dir, flush=True)


if __name__ == "__main__":
    main()
