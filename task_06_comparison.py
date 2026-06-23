"""
Task 06 — Model Comparison & Conclusion (Master-Detail)
Exposes ITEMS for the master list and build_detail() for individual views.
"""
import tkinter as tk
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

from config import (
    df, X_VARS, Y_VAR,
    BG_DARK, BG_CARD, RED_PRIMARY, WHITE, GREY_LIGHT, GREY_MID, GREY_DARK,
    ACCENT_TEAL, ACCENT_GREEN, ACCENT_GOLD, ACCENT_ORAN,
    ACCENT_TEAL, ACCENT_GREEN, ACCENT_GOLD, ACCENT_ORAN,
    apply_dark_style, embed_figure, make_scrollable,
)

# Master list items
ITEMS = [
    "Time Series Comparison — Full Dataset",
    "Residual Analysis and Error Distribution",
    "Model Performance Metrics & Conclusion",
]


def _fit_full():
    """Fit both models on full data and return results dict."""
    X = df[X_VARS].values
    y = df[Y_VAR].values

    ols = LinearRegression().fit(X, y)
    y_ols = ols.predict(X)

    gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                    max_depth=3, random_state=42)
    gb.fit(X, y)
    y_gb = gb.predict(X)

    return dict(
        y=y, y_ols=y_ols, y_gb=y_gb,
        ols_mse=mean_squared_error(y, y_ols),
        ols_r2=r2_score(y, y_ols),
        gb_mse=mean_squared_error(y, y_gb),
        gb_r2=r2_score(y, y_gb),
    )


def build_detail(parent, idx):
    """Render the selected comparison view."""
    m = _fit_full()
    y, y_ols, y_gb = m['y'], m['y_ols'], m['y_gb']
    ols_mse, ols_r2 = m['ols_mse'], m['ols_r2']
    gb_mse, gb_r2 = m['gb_mse'], m['gb_r2']

    quarters = np.arange(len(df))
    xticks = [0, 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43]
    xlabels = [df['Time_Period'].iloc[i] for i in xticks]

    if idx == 0:  # Time Series
        fig = plt.figure(figsize=(15, 7))
        fig.patch.set_facecolor(BG_DARK)

        ax1 = fig.add_subplot(111)
        ax1.set_facecolor(BG_CARD)
        ax1.plot(quarters, y, color=WHITE, linewidth=2.5, zorder=5,
                 label='Actual Data', alpha=0.95, marker='o', markersize=3)
        ax1.plot(quarters, y_ols, color=ACCENT_TEAL, linewidth=2,
                 linestyle='--', zorder=4,
                 label=f'OLS (MSE={ols_mse:.2f}, R²={ols_r2:.3f})', alpha=0.9)
        ax1.plot(quarters, y_gb, color=ACCENT_GREEN, linewidth=2,
                 linestyle='-.', zorder=4,
                 label=f'ML GBR (MSE={gb_mse:.2f}, R²={gb_r2:.3f})', alpha=0.9)
        ax1.fill_between(quarters, y, y_ols, alpha=0.1, color=ACCENT_TEAL)
        ax1.fill_between(quarters, y, y_gb, alpha=0.1, color=ACCENT_GREEN)
        ax1.set_xticks(xticks)
        ax1.set_xticklabels(xlabels, rotation=35, fontsize=7, color=GREY_LIGHT)
        ax1.axvspan(33, 43, alpha=0.08, color=ACCENT_GOLD, label='2022-23 Period')
        apply_dark_style(ax1, "Predicted vs Actual — Full Timeline",
                         "Time Period (Quarter)", "Netflix Originals Count")
        ax1.legend(fontsize=9, facecolor=BG_DARK, edgecolor=GREY_DARK,
                   labelcolor=WHITE, loc='best', framealpha=0.95)
        fig.tight_layout(pad=1.5)

    elif idx == 1:  # Residual Analysis
        fig = plt.figure(figsize=(15, 8))
        fig.patch.set_facecolor(BG_DARK)
        gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35,
                               top=0.92, bottom=0.08, left=0.07, right=0.96)

        resid_ols = y - y_ols
        resid_gb = y - y_gb

        ax2a = fig.add_subplot(gs[0, 0])
        ax2a.set_facecolor(BG_CARD)
        c_ols = [ACCENT_TEAL if r >= 0 else RED_PRIMARY for r in resid_ols]
        ax2a.bar(quarters, resid_ols, color=c_ols, alpha=0.75, width=0.7,
                 edgecolor='white', linewidth=0.3)
        ax2a.axhline(0, color=WHITE, linewidth=1.2, linestyle='--', alpha=0.7)
        apply_dark_style(ax2a, "OLS Residuals", "Quarter", "Residual")
        ax2a.set_xticks([0, 10, 20, 30, 40])

        ax2b = fig.add_subplot(gs[0, 1])
        ax2b.set_facecolor(BG_CARD)
        c_gb = [ACCENT_GREEN if r >= 0 else ACCENT_ORAN for r in resid_gb]
        ax2b.bar(quarters, resid_gb, color=c_gb, alpha=0.75, width=0.7,
                 edgecolor='white', linewidth=0.3)
        ax2b.axhline(0, color=WHITE, linewidth=1.2, linestyle='--', alpha=0.7)
        apply_dark_style(ax2b, "ML Residuals", "Quarter", "Residual")
        ax2b.set_xticks([0, 10, 20, 30, 40])

        ax2c = fig.add_subplot(gs[1, 0])
        ax2c.set_facecolor(BG_CARD)
        ax2c.hist(resid_ols, bins=15, color=ACCENT_TEAL, alpha=0.7,
                  edgecolor='white', linewidth=0.5, density=True)
        kde_x = np.linspace(resid_ols.min() - 2, resid_ols.max() + 2, 200)
        kde_ols = stats.gaussian_kde(resid_ols)
        ax2c.plot(kde_x, kde_ols(kde_x), color=WHITE, linewidth=2, label='KDE')
        ax2c.axvline(0, color=WHITE, linewidth=1.2, linestyle='--', alpha=0.7)
        apply_dark_style(ax2c, "OLS Residual Distribution", "Residual Value", "Density")
        ax2c.legend(fontsize=8, facecolor=BG_DARK, edgecolor=GREY_DARK, labelcolor=WHITE)

        ax2d = fig.add_subplot(gs[1, 1])
        ax2d.set_facecolor(BG_CARD)
        ax2d.hist(resid_gb, bins=15, color=ACCENT_GREEN, alpha=0.7,
                  edgecolor='white', linewidth=0.5, density=True)
        kde_gb = stats.gaussian_kde(resid_gb)
        ax2d.plot(kde_x, kde_gb(kde_x), color=WHITE, linewidth=2, label='KDE')
        ax2d.axvline(0, color=WHITE, linewidth=1.2, linestyle='--', alpha=0.7)
        apply_dark_style(ax2d, "ML Residual Distribution", "Residual Value", "Density")
        ax2d.legend(fontsize=8, facecolor=BG_DARK, edgecolor=GREY_DARK, labelcolor=WHITE)

    else:  # Performance Metrics (idx == 2)
        fig = plt.figure(figsize=(15, 7))
        fig.patch.set_facecolor(BG_DARK)
        gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35,
                               top=0.88, bottom=0.12, left=0.08, right=0.96)

        models = ['OLS', 'ML GBR']

        ax3a = fig.add_subplot(gs[0])
        ax3a.set_facecolor(BG_CARD)
        mse_vals = [ols_mse, gb_mse]
        bars_m = ax3a.bar(models, mse_vals, color=[ACCENT_TEAL, ACCENT_GREEN],
                          alpha=0.85, width=0.5, edgecolor='white', linewidth=1)
        for bar, val in zip(bars_m, mse_vals):
            ax3a.text(bar.get_x() + bar.get_width() / 2,
                      val + max(mse_vals) * 0.03,
                      f"{val:.3f}", ha='center', color=WHITE,
                      fontsize=11, fontweight='bold')
        apply_dark_style(ax3a, "Mean Squared Error (MSE)", "", "MSE (Lower is Better)")

        ax3b = fig.add_subplot(gs[1])
        ax3b.set_facecolor(BG_CARD)
        r2_vals = [ols_r2, gb_r2]
        bars_r = ax3b.bar(models, r2_vals, color=[ACCENT_TEAL, ACCENT_GREEN],
                          alpha=0.85, width=0.5, edgecolor='white', linewidth=1)
        for bar, val in zip(bars_r, r2_vals):
            ax3b.text(bar.get_x() + bar.get_width() / 2,
                      val + max(r2_vals) * 0.02,
                      f"{val:.4f}", ha='center', color=WHITE,
                      fontsize=11, fontweight='bold')
        ax3b.set_ylim([0, 1])
        apply_dark_style(ax3b, "R² Score Comparison", "", "R² (Higher is Better)")

        ax3c = fig.add_subplot(gs[2])
        ax3c.axis('off')
        winner = "ML Gradient Boosting" if gb_mse < ols_mse else "OLS Linear Regression"
        improvement = abs(ols_mse - gb_mse) / ols_mse * 100
        conclusion = (
            f"MODEL PERFORMANCE COMPARISON\n\n"
            f"OLS Linear Regression:\n"
            f"  • MSE:  {ols_mse:.3f}\n"
            f"  • R²:   {ols_r2:.4f}\n"
            f"  • RMSE: {ols_mse**0.5:.3f}\n\n"
            f"ML Gradient Boosting:\n"
            f"  • MSE:  {gb_mse:.3f}\n"
            f"  • R²:   {gb_r2:.4f}\n"
            f"  • RMSE: {gb_mse**0.5:.3f}\n\n"
            f"Winner: {winner}\n"
            f"Improvement: {improvement:.1f}%\n\n"
            f"ML captures nonlinear relationships\n"
            f"that OLS misses at higher volumes."
        )
        edge_col = RED_PRIMARY if gb_mse < ols_mse else ACCENT_TEAL
        ax3c.text(0.05, 0.95, conclusion, transform=ax3c.transAxes,
                  fontsize=9.5, verticalalignment='top', fontfamily='monospace',
                  color=WHITE,
                  bbox=dict(boxstyle='round', facecolor=BG_CARD,
                            edgecolor=edge_col, linewidth=2, alpha=0.95),
                  linespacing=1.3)

    embed_figure(fig, parent)


def build(parent):
    """Render all final comparison visualizations on one screen."""
    inner = make_scrollable(parent)
    m = _fit_full()
    y, y_ols, y_gb = m['y'], m['y_ols'], m['y_gb']
    ols_mse, ols_r2 = m['ols_mse'], m['ols_r2']
    gb_mse, gb_r2 = m['gb_mse'], m['gb_r2']

    quarters = np.arange(len(df))
    xticks = [0, 11, 23, 35, 43]
    xlabels = [df['Time_Period'].iloc[i] for i in xticks]

    fig = plt.figure(figsize=(15, 14))
    fig.patch.set_facecolor(BG_DARK)
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.3,
                           left=0.08, right=0.95, top=0.95, bottom=0.05)

    # 1. Timeline (Full Width)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.set_facecolor(BG_CARD)
    ax1.plot(quarters, y, color=WHITE, label='Actual')
    ax1.plot(quarters, y_ols, color=ACCENT_TEAL, label='OLS')
    ax1.plot(quarters, y_gb, color=ACCENT_GREEN, label='ML')
    ax1.set_xticks(xticks)
    ax1.set_xticklabels(xlabels)
    apply_dark_style(ax1, "Time Series: Predicted vs Actual", "Time", "Originals")
    ax1.legend()

    # 2. Residual Distribution OLS
    resid_ols = y - y_ols
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_facecolor(BG_CARD)
    ax2.hist(resid_ols, bins=15, color=ACCENT_TEAL, alpha=0.7)
    apply_dark_style(ax2, "OLS Residuals Distribution", "Error", "Count")

    # 3. Residual Distribution ML
    resid_gb = y - y_gb
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_facecolor(BG_CARD)
    ax3.hist(resid_gb, bins=15, color=ACCENT_GREEN, alpha=0.7)
    apply_dark_style(ax3, "ML Residuals Distribution", "Error", "Count")

    # 4. Metrics Comparison
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.set_facecolor(BG_CARD)
    ax4.bar(['OLS', 'ML'], [ols_mse, gb_mse], color=[ACCENT_TEAL, ACCENT_GREEN])
    apply_dark_style(ax4, "MSE Comparison (Lower is Better)", "", "MSE")

    # 5. Conclusion Panel (as text plot)
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.axis('off')
    conclusion = (
        f"FINAL PERFORMANCE\n\n"
        f"OLS MSE: {ols_mse:.2f}\n"
        f"ML  MSE: {gb_mse:.2f}\n\n"
        f"ML provides a better fit\n"
        f"for non-linear trends."
    )
    ax5.text(0.1, 0.5, conclusion, color=WHITE, fontsize=12, fontweight='bold',
             bbox=dict(boxstyle='round', facecolor=BG_CARD, edgecolor=RED_PRIMARY))

    embed_figure(fig, inner)
