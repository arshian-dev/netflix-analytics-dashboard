"""
Task 02 — Summary Statistics
Displays descriptive statistics (Mean, Median, Mode, Std Dev, Q1, Q3, Min, Max)
for all five variables, plus time-series mini-charts.
"""
import tkinter as tk
import numpy as np
import matplotlib.pyplot as plt

from config import (
    df, VARS, LABELS, COLORS,
    BG_DARK, BG_CARD, RED_PRIMARY, WHITE, GREY_LIGHT, GREY_MID, GREY_DARK,
    embed_figure, make_scrollable,
)


def build(parent):
    """Populate *parent* frame with the summary statistics view."""
    inner_root = make_scrollable(parent)
    outer = tk.Frame(inner_root, bg=BG_DARK)
    outer.pack(fill='both', expand=True)

    # ── Title strip ──────────────────────────────────────────────────────
    tk.Label(outer, text="SUMMARY STATISTICS", bg=BG_DARK, fg=RED_PRIMARY,
             font=("Georgia", 13, "bold")).pack(pady=(12, 4))
    tk.Label(outer, text="Descriptive statistics for all model variables  "
             "(N = 44 quarterly observations)",
             bg=BG_DARK, fg=GREY_MID, font=("Helvetica", 9)).pack()

    # ── Stat cards ───────────────────────────────────────────────────────
    cards_frame = tk.Frame(outer, bg=BG_DARK)
    cards_frame.pack(fill='x', padx=16, pady=10)

    stat_labels = ["Mean", "Median", "Std Dev", "Min", "Q1", "Q3", "Max", "Mode"]

    for col_idx, (var, label, color) in enumerate(zip(VARS, LABELS, COLORS)):
        s = df[var]
        mode_val = s.mode().iloc[0]
        vals = [
            s.mean(), s.median(), s.std(), s.min(),
            s.quantile(0.25), s.quantile(0.75), s.max(), mode_val,
        ]

        card = tk.Frame(cards_frame, bg=BG_CARD, relief='flat', bd=0)
        card.grid(row=0, column=col_idx, padx=6, pady=4, sticky='nsew')
        cards_frame.columnconfigure(col_idx, weight=1)

        # Color bar top
        tk.Frame(card, bg=color, height=4).pack(fill='x')
        tk.Label(card, text=label, bg=BG_CARD, fg=color,
                 font=("Helvetica", 9, "bold"), pady=6).pack()

        for stat_lbl, val in zip(stat_labels, vals):
            row_f = tk.Frame(card, bg=BG_CARD)
            row_f.pack(fill='x', padx=10, pady=1)
            tk.Label(row_f, text=stat_lbl, bg=BG_CARD, fg=GREY_MID,
                     font=("Helvetica", 7), anchor='w').pack(side='left')
            fmt = (f"{val:,.2f}"
                   if var != "Major_Competitors_Active"
                   else f"{val:.1f}")
            tk.Label(row_f, text=fmt, bg=BG_CARD, fg=WHITE,
                     font=("Helvetica", 8, "bold"), anchor='e').pack(side='right')

        tk.Frame(card, height=8, bg=BG_CARD).pack()

    # ── Time-series mini charts ──────────────────────────────────────────
    fig, axes = plt.subplots(1, 5, figsize=(16, 2.8))
    fig.patch.set_facecolor(BG_DARK)
    quarters = np.arange(len(df))

    for ax, var, label, color in zip(axes, VARS, LABELS, COLORS):
        ax.set_facecolor(BG_CARD)
        ax.plot(quarters, df[var], color=color, linewidth=1.8, alpha=0.9)
        ax.fill_between(quarters, df[var], alpha=0.15, color=color)
        ax.set_title(label, color=WHITE, fontsize=7.5, fontweight='bold')
        ax.tick_params(colors=GREY_LIGHT, labelsize=6)
        for spine in ax.spines.values():
            spine.set_edgecolor(GREY_DARK)
        ax.set_xticks([0, 11, 23, 35, 43])
        ax.set_xticklabels(['2013', '2016', '2018', '2021', '2023'],
                           fontsize=5.5, color=GREY_MID)
        ax.grid(True, color=GREY_DARK, linewidth=0.4, alpha=0.5)

    plt.tight_layout(pad=0.8)
    embed_figure(fig, outer)
