"""
Task 04 — Scatter Plots (Master-Detail)
Exposes ITEMS for the master list and build_detail() for individual pairs.
"""
import tkinter as tk
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

from config import (
    df, VARS, LABELS, COLORS,
    BG_DARK, BG_CARD, RED_PRIMARY, WHITE, GREY_LIGHT, GREY_MID, GREY_DARK,
    ACCENT_TEAL, apply_dark_style, embed_figure, make_scrollable,
)

# Build all unique pairs (upper triangle)
_PAIRS = []
for i in range(len(VARS)):
    for j in range(i + 1, len(VARS)):
        _PAIRS.append((i, j))

# Master list items
ITEMS = [f"{LABELS[i]} vs {LABELS[j]}" for i, j in _PAIRS]


def build_detail(parent, idx):
    """Render a single scatter plot for pair *idx*."""
    i, j = _PAIRS[idx]
    var_x, var_y = VARS[i], VARS[j]
    label_x, label_y = LABELS[i], LABELS[j]
    color_x, color_y = COLORS[i], COLORS[j]

    fig = plt.figure(figsize=(12, 8))
    fig.patch.set_facecolor(BG_DARK)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.35,
                           left=0.1, right=0.93, top=0.88, bottom=0.12)

    cmap = matplotlib.cm.get_cmap('plasma')
    t_colors = [cmap(k / len(df)) for k in range(len(df))]

    x_data = df[var_x].values
    y_data = df[var_y].values

    # ── Main scatter ─────────────────────────────────────────────────
    ax_main = fig.add_subplot(gs[0, :])
    ax_main.set_facecolor(BG_CARD)
    ax_main.scatter(x_data, y_data, c=t_colors, s=80, alpha=0.8,
                    zorder=3, edgecolors='white', linewidth=0.5)

    m, b, r, p, se = stats.linregress(x_data, y_data)
    x_fit = np.linspace(x_data.min(), x_data.max(), 100)
    ax_main.plot(x_fit, m * x_fit + b, color=RED_PRIMARY, linewidth=2.5,
                 alpha=0.85, label=f'OLS Fit (r²={r**2:.3f})')

    ax_main.set_xlabel(label_x, color=GREY_LIGHT, fontsize=10)
    ax_main.set_ylabel(label_y, color=GREY_LIGHT, fontsize=10)
    ax_main.set_title(f"{label_x} vs {label_y} — Relationship Analysis",
                      color=WHITE, fontsize=12, fontweight='bold', pad=10)
    ax_main.tick_params(colors=GREY_LIGHT, labelsize=9)
    for spine in ax_main.spines.values():
        spine.set_edgecolor(GREY_DARK)
    ax_main.grid(True, color=GREY_DARK, linewidth=0.5, alpha=0.5)
    ax_main.legend(fontsize=10, facecolor=BG_DARK, edgecolor=GREY_DARK,
                   labelcolor=WHITE, loc='upper left')

    # ── X distribution ───────────────────────────────────────────────
    ax_x = fig.add_subplot(gs[1, 0])
    ax_x.set_facecolor(BG_CARD)
    kde_x = np.linspace(x_data.min(), x_data.max(), 200)
    kde_x_obj = stats.gaussian_kde(x_data)
    ax_x.fill_between(kde_x, kde_x_obj(kde_x), alpha=0.4, color=color_x)
    ax_x.plot(kde_x, kde_x_obj(kde_x), color=color_x, linewidth=2)
    ax_x.set_xlabel(label_x, color=GREY_LIGHT, fontsize=9)
    ax_x.set_ylabel("Density", color=GREY_LIGHT, fontsize=9)
    ax_x.set_title(f"{label_x} Distribution", color=color_x,
                    fontsize=10, fontweight='bold')
    ax_x.tick_params(colors=GREY_LIGHT, labelsize=8)
    for spine in ax_x.spines.values():
        spine.set_edgecolor(GREY_DARK)
    ax_x.grid(True, color=GREY_DARK, linewidth=0.4, alpha=0.5)

    # ── Y distribution ───────────────────────────────────────────────
    ax_y = fig.add_subplot(gs[1, 1])
    ax_y.set_facecolor(BG_CARD)
    kde_y = np.linspace(y_data.min(), y_data.max(), 200)
    kde_y_obj = stats.gaussian_kde(y_data)
    ax_y.fill_between(kde_y, kde_y_obj(kde_y), alpha=0.4, color=color_y)
    ax_y.plot(kde_y, kde_y_obj(kde_y), color=color_y, linewidth=2)
    ax_y.set_xlabel(label_y, color=GREY_LIGHT, fontsize=9)
    ax_y.set_ylabel("Density", color=GREY_LIGHT, fontsize=9)
    ax_y.set_title(f"{label_y} Distribution", color=color_y,
                    fontsize=10, fontweight='bold')
    ax_y.tick_params(colors=GREY_LIGHT, labelsize=8)
    for spine in ax_y.spines.values():
        spine.set_edgecolor(GREY_DARK)
    ax_y.grid(True, color=GREY_DARK, linewidth=0.4, alpha=0.5)

    # ── Time colorbar ────────────────────────────────────────────────
    sm = plt.cm.ScalarMappable(cmap='plasma',
                                norm=plt.Normalize(0, len(df) - 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=[ax_main, ax_x, ax_y],
                        orientation='vertical', fraction=0.012, pad=0.01)
    cbar.ax.tick_params(colors=GREY_LIGHT, labelsize=7)
    cbar.set_ticks([0, 11, 23, 35, 43])
    cbar.set_ticklabels(['2013', '2016', '2018', '2021', '2023'])
    cbar.set_label("Time Period", color=GREY_LIGHT, fontsize=8)

    embed_figure(fig, parent)

    # ── Interpretation text below the chart ──────────────────────────
    r_val, p_val = stats.pearsonr(x_data, y_data)
    strength = ("Strong" if abs(r_val) > 0.7
                else ("Moderate" if abs(r_val) > 0.4 else "Weak"))
    direction = "positive" if r_val > 0 else "negative"
    sig = f"p<0.001" if p_val < 0.001 else f"p={p_val:.4f}"

    interp_frame = tk.Frame(parent, bg=BG_CARD)
    interp_frame.pack(fill='x', padx=20, pady=(4, 12))
    tk.Label(interp_frame, text="  INTERPRETATION", bg=BG_CARD,
             fg=RED_PRIMARY, font=("Georgia", 10, "bold"),
             pady=6).pack(anchor='w')
    text = (f"  {label_x} and {label_y} show a {strength.lower()} "
            f"{direction} correlation (r = {r_val:+.3f}, {sig}).\n"
            f"  Linear fit explains {r**2*100:.1f}% of the variance. "
            f"Points are colored by time period (2013→2023).")
    tk.Label(interp_frame, text=text, bg=BG_CARD, fg=GREY_LIGHT,
             font=("Courier", 8), anchor='w', justify='left',
             wraplength=900).pack(anchor='w', padx=8, pady=(0, 6))


def build(parent):
    """Render a professional N x N Scatter Plot Matrix (Pairs Plot)."""
    inner = make_scrollable(parent)
    
    n = len(VARS)
    # Increase figure size for a 5x5 matrix to remain readable
    fig, axes = plt.subplots(n, n, figsize=(16, 15))
    fig.patch.set_facecolor(BG_DARK)
    plt.subplots_adjust(hspace=0.3, wspace=0.3, left=0.07, right=0.97, top=0.95, bottom=0.07)
    
    cmap = matplotlib.cm.get_cmap('plasma')
    t_colors = [cmap(k / len(df)) for k in range(len(df))]
    
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            ax.set_facecolor(BG_CARD)
            
            var_x = VARS[j]
            var_y = VARS[i]
            x_data = df[var_x].values
            y_data = df[var_y].values
            
            if i == j:
                # Diagonal: Distribution (Histogram + KDE)
                ax.hist(x_data, bins=15, color=COLORS[i], alpha=0.4, density=True)
                kde_x = np.linspace(x_data.min(), x_data.max(), 100)
                kde = stats.gaussian_kde(x_data)
                ax.plot(kde_x, kde(kde_x), color=COLORS[i], linewidth=2)
                if i == 0: ax.set_title("Distributions", color=WHITE, fontsize=10, fontweight='bold', pad=10)
            else:
                # Off-diagonal: Scatter plot
                ax.scatter(x_data, y_data, c=t_colors, s=15, alpha=0.6, edgecolors='white', linewidth=0.2)
                
                # Simple OLS line
                m, b, r, p, se = stats.linregress(x_data, y_data)
                x_fit = np.linspace(x_data.min(), x_data.max(), 10)
                ax.plot(x_fit, m * x_fit + b, color=RED_PRIMARY, linewidth=1, alpha=0.7)
                
                # Add r value in corner
                ax.text(0.05, 0.95, f"r={r:.2f}", transform=ax.transAxes, 
                        fontsize=8, color=WHITE, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor=BG_DARK, alpha=0.5))

            # Styling
            apply_dark_style(ax)
            
            # Labels only on edges
            if i == n - 1:
                ax.set_xlabel(LABELS[j], color=GREY_LIGHT, fontsize=8, fontweight='bold')
            else:
                ax.set_xticklabels([])
                
            if j == 0:
                ax.set_ylabel(LABELS[i], color=GREY_LIGHT, fontsize=8, fontweight='bold')
            else:
                ax.set_yticklabels([])

    fig.suptitle("SCATTER PLOT MATRIX (PAIRS PLOT)", color=RED_PRIMARY, 
                 fontsize=16, fontweight='bold', y=0.98)
    
    embed_figure(fig, inner)
    
    # Add a legend/interpretation panel at the bottom
    interp_frame = tk.Frame(inner, bg=BG_CARD)
    interp_frame.pack(fill='x', padx=40, pady=20)
    tk.Label(interp_frame, text="HOW TO READ THIS MATRIX", bg=BG_CARD,
             fg=RED_PRIMARY, font=("Georgia", 11, "bold"), pady=8).pack(anchor='w', padx=10)
    
    guide_text = (
        "• DIAGONAL: Shows the distribution of each variable using a Histogram and KDE (Kernel Density Estimate).\n"
        "• OFF-DIAGONAL: Shows the correlation between two variables. Each point is a quarterly observation.\n"
        "• COLOR: Points are shaded by time (Yellow/White = Recent, Purple/Dark = Older).\n"
        "• TRENDS: The red line shows the linear relationship. A 'r' value closer to 1 or -1 indicates a stronger correlation."
    )
    tk.Label(interp_frame, text=guide_text, bg=BG_CARD, fg=WHITE,
             font=("Helvetica", 10), justify='left', anchor='w', padx=10, pady=5).pack(anchor='w')
