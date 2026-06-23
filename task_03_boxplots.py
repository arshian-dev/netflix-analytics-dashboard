"""
Task 03 — Box & Whisker Plots (All-in-One Comparison)
Shows every variable's box plot side-by-side for easy comparison,
with a descriptive statistics panel underneath.
"""
import tkinter as tk
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import (
    df, VARS, LABELS, COLORS,
    BG_DARK, BG_CARD, RED_PRIMARY, RED_GLOW, WHITE, GREY_LIGHT, GREY_MID, GREY_DARK,
    apply_dark_style, embed_figure, make_scrollable,
)


def build(parent):
    """Render all box-and-whisker plots together for comparison."""
    inner = make_scrollable(parent)
    n = len(VARS)

    # ── Figure layout: top row = box plots side-by-side, bottom row = stats panels
    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor(BG_DARK)

    gs = gridspec.GridSpec(
        2, n, figure=fig,
        height_ratios=[1.4, 1],
        hspace=0.35, wspace=0.30,
        left=0.04, right=0.98, top=0.92, bottom=0.04,
    )

    fig.suptitle(
        "BOX & WHISKER — ALL VARIABLES COMPARED",
        color=RED_PRIMARY, fontsize=14, fontweight='bold', y=0.97,
    )

    for i in range(n):
        var = VARS[i]
        label = LABELS[i]
        color = COLORS[i]
        data = df[var].dropna()

        # ── Top row: box plot ────────────────────────────────────────────
        ax = fig.add_subplot(gs[0, i])
        ax.set_facecolor(BG_CARD)

        ax.boxplot(
            data, patch_artist=True, notch=False, widths=0.45, showfliers=True,
            flierprops=dict(marker='o', color=RED_GLOW, markersize=7,
                            markerfacecolor=RED_GLOW, alpha=0.85),
            medianprops=dict(color=WHITE, linewidth=2.5),
            whiskerprops=dict(color=color, linewidth=1.8),
            capprops=dict(color=color, linewidth=2),
            boxprops=dict(facecolor=color + '40', edgecolor=color, linewidth=2),
        )

        ax.set_title(label, color=color, fontsize=10, fontweight='bold', pad=10)
        ax.set_xticklabels([label], fontsize=7, color=GREY_LIGHT)
        ax.tick_params(axis='y', colors=GREY_LIGHT, labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(GREY_DARK)
        ax.grid(True, axis='y', color=GREY_DARK, linewidth=0.5, alpha=0.6)

        # ── Bottom row: statistics panel ─────────────────────────────────
        ax2 = fig.add_subplot(gs[1, i])
        ax2.axis('off')

        Q1, Q3 = data.quantile(0.25), data.quantile(0.75)
        IQR = Q3 - Q1
        outs = data[(data < Q1 - 1.5 * IQR) | (data > Q3 + 1.5 * IQR)]

        stats_text = (
            f"Mean:      {data.mean():.2f}\n"
            f"Median:    {data.median():.2f}\n"
            f"Std Dev:   {data.std():.2f}\n"
            f"Q1:        {Q1:.2f}\n"
            f"Q3:        {Q3:.2f}\n"
            f"IQR:       {IQR:.2f}\n"
            f"Min:       {data.min():.2f}\n"
            f"Max:       {data.max():.2f}\n"
            f"Range:     {data.max() - data.min():.2f}\n"
            f"Outliers:  {len(outs)}\n"
            f"Skew:      {data.skew():.3f}\n"
            f"Kurtosis:  {data.kurtosis():.3f}"
        )

        ax2.text(
            0.5, 0.95, stats_text, transform=ax2.transAxes,
            fontsize=7.5, verticalalignment='top', horizontalalignment='center',
            fontfamily='monospace', color=WHITE,
            bbox=dict(boxstyle='round', facecolor=BG_CARD,
                      edgecolor=color, linewidth=1.3, alpha=0.9),
            linespacing=1.5,
        )

    embed_figure(fig, inner)
