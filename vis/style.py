"""Unified publication figure style for PPDS-CIR visualizations.

Combines the repository's minimalist publication house style (clean spines,
frameless legends, high-contrast semantic colors, print-safe hatching, 300 DPI)
with the soft pastel narrative ribbon aesthetic from recent top-venue retrieval
papers (SPARC, SAVERA, PRAM).
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


PALETTE = {
    # Core semantic colors (scientific-figure-making + SPARC/SAVERA harmony)
    "blue_main": "#1D4E89",
    "blue_mid": "#3B75AF",
    "blue_soft": "#DCE9F7",
    "amber_main": "#C97A2B",
    "amber_soft": "#F7E6CE",
    "coral_main": "#C24D47",
    "coral_soft": "#F7DCD9",
    "teal_main": "#3F8C82",
    "teal_soft": "#D9EFEA",
    "plum_main": "#7B5EA7",
    "plum_soft": "#EBE3F5",
    "green_main": "#3B8C52",
    "green_soft": "#DCEFE1",
    "ink": "#1F2937",
    "slate": "#5B6573",
    "grid": "#D8DEE6",
    "neutral": "#C9CED6",
    "bg_tint": "#FAFBFD",
}


def apply_style(base_font=11.5):
    """Apply consistent publication-grade matplotlib rcParams."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
        "font.size": base_font,
        "axes.titlesize": base_font + 1.2,
        "axes.titleweight": "bold",
        "axes.labelsize": base_font,
        "axes.labelcolor": PALETTE["ink"],
        "axes.edgecolor": "#475569",
        "axes.linewidth": 1.35,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": PALETTE["ink"],
        "ytick.color": PALETTE["ink"],
        "xtick.labelsize": base_font - 1.0,
        "ytick.labelsize": base_font - 1.0,
        "legend.frameon": False,
        "legend.fontsize": base_font - 1.2,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
    })


def add_ribbon_header(fig, x0, x1, y, height, title, fill_color, text_color=None, border_color=None, fontsize=11.5):
    """Draw a rounded pastel narrative ribbon header across one or more figure columns."""
    if text_color is None:
        text_color = PALETTE["ink"]
    if border_color is None:
        border_color = "#CBD5E1"
    patch = FancyBboxPatch(
        (x0, y), x1 - x0, height,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        transform=fig.transFigure,
        facecolor=fill_color,
        edgecolor=border_color,
        linewidth=1.1,
        zorder=10,
    )
    fig.patches.append(patch)
    fig.text(
        0.5 * (x0 + x1), y + 0.5 * height, title,
        ha="center", va="center",
        fontsize=fontsize, fontweight="bold", color=text_color,
        zorder=11,
    )


def save_figure(fig, out_stem, dpi=300):
    """Save both PNG and vector PDF cleanly, creating parent directories."""
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in (".png", ".pdf"):
        out_p = stem.with_suffix(ext)
        fig.savefig(out_p, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
        paths.append(out_p)
    plt.close(fig)
    return paths
