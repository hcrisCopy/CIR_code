"""Unified publication figure style for PPDS-CIR visualizations.

Follows a refined Shen-Fei (SPARC / SAVERA) Morandi-academic visual system:
  - Classic academic serif typography (STIX / DejaVu Serif / Times) with STIX math.
  - Low-saturation harmonious Morandi palette with translucent glass fills and crisp borders.
  - Minimalist frameless legends, clean top/right spines removed, subtle horizontal gridlines,
    and soft pastel rounded container ribbons without heavy borders.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


PALETTE = {
    # Primary Morandi-academic tones (inspired by SPARC Fig. 2 & SAVERA Fig. 5)
    "blue_main": "#4778A8",
    "blue_mid": "#6897C4",
    "blue_soft": "#E4EFF9",
    "teal_main": "#468F94",
    "teal_soft": "#DDF0F0",
    "rose_main": "#B8667E",
    "rose_soft": "#F6E1E7",
    "coral_main": "#C26D53",
    "coral_soft": "#F8E6DF",
    "amber_main": "#C48E44",
    "amber_soft": "#FBF0DA",
    "plum_main": "#836FA9",
    "plum_soft": "#EFEAF8",
    "sage_main": "#538F6E",
    "sage_soft": "#DFF0E6",
    # Neutrals
    "ink": "#222B38",
    "slate": "#5B6777",
    "muted": "#8B97A7",
    "grid": "#E7ECF2",
    "line": "#CBD5E1",
    "card_bg": "#FAFBFD",
}


def apply_style(base_font=11.0):
    """Apply consistent publication-grade serif matplotlib rcParams."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman", "Georgia", "serif"],
        "mathtext.fontset": "stix",
        "font.size": base_font,
        "axes.titlesize": base_font + 1.0,
        "axes.titleweight": "bold",
        "axes.labelsize": base_font,
        "axes.labelcolor": PALETTE["ink"],
        "axes.edgecolor": "#4B5563",
        "axes.linewidth": 1.15,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": PALETTE["ink"],
        "ytick.color": PALETTE["ink"],
        "xtick.labelsize": base_font - 1.0,
        "ytick.labelsize": base_font - 1.0,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "legend.frameon": False,
        "legend.fontsize": base_font - 1.0,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def add_section_card(fig, x0, y0, width, height, fill_color, edge_color, lw=1.0, radius=0.016):
    """Draw a soft SPARC-style outer rounded container card BEHIND all axes (zorder=-10)."""
    patch = FancyBboxPatch(
        (x0, y0), width, height,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        transform=fig.transFigure,
        facecolor=fill_color,
        edgecolor=edge_color,
        linewidth=lw,
        zorder=-10,
    )
    fig.patches.append(patch)
    return patch


def add_ribbon_header(fig, x0, x1, y, height, title, fill_color, text_color=None,
                      border_color=None, fontsize=11.2):
    """Draw a refined, low-contrast pastel pill ribbon header (SPARC Fig. 2 style)."""
    if text_color is None:
        text_color = PALETTE["ink"]
    if border_color is None:
        border_color = fill_color
    patch = FancyBboxPatch(
        (x0, y), x1 - x0, height,
        boxstyle="round,pad=0.003,rounding_size=0.014",
        transform=fig.transFigure,
        facecolor=fill_color,
        edgecolor=border_color,
        linewidth=0.85,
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
    """Save both crisp 300 DPI PNG and vector PDF cleanly."""
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in (".png", ".pdf"):
        out_p = stem.with_suffix(ext)
        fig.savefig(out_p, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
        paths.append(out_p)
    plt.close(fig)
    return paths
