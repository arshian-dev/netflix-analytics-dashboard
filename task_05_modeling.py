"""
Task 05 — Regression Modeling (Master-Detail)
Exposes ITEMS for the master list and build_detail() for individual model views.
"""
import tkinter as tk
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

from config import (
    df, X_VARS, Y_VAR,
    BG_DARK, BG_CARD, RED_PRIMARY, WHITE, GREY_LIGHT, GREY_MID, GREY_DARK,
    ACCENT_TEAL, ACCENT_GREEN, ACCENT_GOLD, ACCENT_PURP,
    ACCENT_TEAL, ACCENT_GREEN, ACCENT_GOLD, ACCENT_PURP,
    apply_dark_style, embed_figure, make_scrollable,
)

# Master list items
ITEMS = [
    "Both Models — Side-by-Side Comparison",
    "OLS Linear Regression — Detailed Analysis",
    "ML Gradient Boosting — Detailed Analysis",
]


def _fit_models():
    """Fit both models and return results dict."""
    X = df[X_VARS].values
    y = df[Y_VAR].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)

    ols = LinearRegression().fit(X_tr, y_tr)
    y_pred_ols = ols.predict(X_te)

    gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                    max_depth=3, random_state=42)
    gb.fit(X_tr, y_tr)
    y_pred_gb = gb.predict(X_te)

    return dict(
        X=X, y=y, X_tr=X_tr, X_te=X_te, y_tr=y_tr, y_te=y_te,
        ols=ols, gb=gb,
        y_pred_ols=y_pred_ols, y_pred_gb=y_pred_gb,
        ols_mse=mean_squared_error(y_te, y_pred_ols),
        ols_r2=r2_score(y_te, y_pred_ols),
        gb_mse=mean_squared_error(y_te, y_pred_gb),
        gb_r2=r2_score(y_te, y_pred_gb),
    )


def _add_metric_cards(parent, m):
    """Add the metric cards row."""
    card_frame = tk.Frame(parent, bg=BG_DARK)
    card_frame.pack(fill='x', padx=20, pady=4)
    metrics = [
        ("OLS — R²",   f"{m['ols_r2']:.4f}",        ACCENT_TEAL),
        ("OLS — MSE",  f"{m['ols_mse']:.2f}",        ACCENT_TEAL),
        ("OLS — RMSE", f"{m['ols_mse']**0.5:.2f}",   ACCENT_TEAL),
        ("ML  — R²",   f"{m['gb_r2']:.4f}",          ACCENT_GREEN),
        ("ML  — MSE",  f"{m['gb_mse']:.2f}",          ACCENT_GREEN),
        ("ML  — RMSE", f"{m['gb_mse']**0.5:.2f}",     ACCENT_GREEN),
    ]
    for ci, (title, val, col) in enumerate(metrics):
        c = tk.Frame(card_frame, bg=BG_CARD)
        c.grid(row=0, column=ci, padx=6, sticky='ew')
        card_frame.columnconfigure(ci, weight=1)
        tk.Frame(c, bg=col, height=3).pack(fill='x')
        tk.Label(c, text=title, bg=BG_CARD, fg=GREY_LIGHT,
                 font=("Helvetica", 8), pady=4).pack()
        tk.Label(c, text=val, bg=BG_CARD, fg=WHITE,
                 font=("Helvetica", 13, "bold"), pady=2).pack()
        tk.Frame(c, height=6, bg=BG_CARD).pack()


def _add_equation(parent, ols):
    """Add the OLS equation panel."""
    eq_frame = tk.Frame(parent, bg=BG_CARD)
    eq_frame.pack(fill='x', padx=20, pady=6)
    tk.Label(eq_frame, text="  OLS MODEL EQUATION", bg=BG_CARD,
             fg=ACCENT_TEAL, font=("Courier", 8, "bold"), pady=4).pack(anchor='w')
    names = ["Revenue", "Subscribers", "MktgSpend", "Competitors"]
    coef_str = " + ".join(f"({c:.3f})·{n}" for c, n in zip(ols.coef_, names))
    eq_text = f"  Originals = {ols.intercept_:.2f} + {coef_str}"
    tk.Label(eq_frame, text=eq_text, bg=BG_CARD, fg=WHITE,
             font=("Courier", 8), pady=2, wraplength=900,
             justify='left').pack(anchor='w')
    tk.Frame(eq_frame, height=4, bg=BG_CARD).pack()


def build_detail(parent, idx):
    """Render the selected model view."""
    m = _fit_models()
    _add_metric_cards(parent, m)
    _add_equation(parent, m['ols'])

    bar_names = ["Revenue", "Subscribers", "Mktg\nSpend", "Competitors"]
    y, y_te = m['y'], m['y_te']
    y_pred_ols, y_pred_gb = m['y_pred_ols'], m['y_pred_gb']
    ols, gb = m['ols'], m['gb']

    if idx == 0:  # Both Models
        fig = plt.figure(figsize=(15, 6))
        fig.patch.set_facecolor(BG_DARK)
        gs = gridspec.GridSpec(1, 4, figure=fig, wspace=0.35,
                               left=0.05, right=0.97, top=0.88, bottom=0.12)

        # OLS coefficients
        ax1 = fig.add_subplot(gs[0])
        ax1.set_facecolor(BG_CARD)
        colors_bar = [ACCENT_GREEN if c > 0 else RED_PRIMARY for c in ols.coef_]
        bars = ax1.barh(bar_names, ols.coef_, color=colors_bar, alpha=0.85)
        for bar, val in zip(bars, ols.coef_):
            off = max(abs(ols.coef_)) * 0.03
            ax1.text(val + (off if val >= 0 else -off),
                     bar.get_y() + bar.get_height() / 2, f"{val:.2f}",
                     va='center', ha='left' if val >= 0 else 'right',
                     color=WHITE, fontsize=7.5, fontweight='bold')
        ax1.axvline(0, color=GREY_MID, linewidth=0.8)
        apply_dark_style(ax1, "OLS Coefficients", "Coefficient Value", "")

        # OLS Actual vs Predicted
        ax2 = fig.add_subplot(gs[1])
        ax2.set_facecolor(BG_CARD)
        ax2.scatter(y_te, y_pred_ols, color=ACCENT_TEAL, s=40, alpha=0.85, zorder=3, label='OLS')
        lims = [min(y.min(), y_pred_ols.min()) - 5, max(y.max(), y_pred_ols.max()) + 5]
        ax2.plot(lims, lims, color=RED_PRIMARY, linewidth=1.5, linestyle='--', label='Perfect fit')
        apply_dark_style(ax2, "OLS: Actual vs Predicted", "Actual", "Predicted")
        ax2.legend(fontsize=7, facecolor=BG_DARK, edgecolor=GREY_DARK, labelcolor=WHITE)

        # ML feature importance
        ax3 = fig.add_subplot(gs[2])
        ax3.set_facecolor(BG_CARD)
        imp = gb.feature_importances_
        bcol = [ACCENT_TEAL, ACCENT_GREEN, ACCENT_GOLD, ACCENT_PURP]
        bars2 = ax3.bar(bar_names, imp, color=bcol, alpha=0.85)
        for bar, val in zip(bars2, imp):
            ax3.text(bar.get_x() + bar.get_width() / 2, val + 0.005,
                     f"{val:.3f}", ha='center', color=WHITE, fontsize=7.5, fontweight='bold')
        apply_dark_style(ax3, "ML Feature Importance", "", "Importance Score")

        # ML Actual vs Predicted
        ax4 = fig.add_subplot(gs[3])
        ax4.set_facecolor(BG_CARD)
        ax4.scatter(y_te, y_pred_gb, color=ACCENT_GREEN, s=40, alpha=0.85, zorder=3, label='GBR')
        ax4.plot(lims, lims, color=RED_PRIMARY, linewidth=1.5, linestyle='--', label='Perfect fit')
        apply_dark_style(ax4, "ML: Actual vs Predicted", "Actual", "Predicted")
        ax4.legend(fontsize=7, facecolor=BG_DARK, edgecolor=GREY_DARK, labelcolor=WHITE)

    elif idx == 1:  # OLS only
        fig = plt.figure(figsize=(15, 6))
        fig.patch.set_facecolor(BG_DARK)
        gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35,
                               left=0.08, right=0.97, top=0.88, bottom=0.12)

        ax1 = fig.add_subplot(gs[0])
        ax1.set_facecolor(BG_CARD)
        colors_bar = [ACCENT_GREEN if c > 0 else RED_PRIMARY for c in ols.coef_]
        bars = ax1.barh(bar_names, ols.coef_, color=colors_bar, alpha=0.85)
        for bar, val in zip(bars, ols.coef_):
            off = max(abs(ols.coef_)) * 0.03
            ax1.text(val + (off if val >= 0 else -off),
                     bar.get_y() + bar.get_height() / 2, f"{val:.2f}",
                     va='center', ha='left' if val >= 0 else 'right',
                     color=WHITE, fontsize=8, fontweight='bold')
        ax1.axvline(0, color=GREY_MID, linewidth=0.8)
        apply_dark_style(ax1, "OLS Coefficients", "Coefficient Value", "")

        ax2 = fig.add_subplot(gs[1])
        ax2.set_facecolor(BG_CARD)
        ax2.scatter(y_te, y_pred_ols, color=ACCENT_TEAL, s=60, alpha=0.85, zorder=3,
                    edgecolors='white', linewidth=0.5)
        lims = [min(y.min(), y_pred_ols.min()) - 5, max(y.max(), y_pred_ols.max()) + 5]
        ax2.plot(lims, lims, color=RED_PRIMARY, linewidth=2, linestyle='--', label='Perfect Fit', alpha=0.8)
        apply_dark_style(ax2, "Actual vs Predicted", "Actual Values", "Predicted Values")
        ax2.legend(fontsize=9, facecolor=BG_DARK, edgecolor=GREY_DARK, labelcolor=WHITE)

        ax3 = fig.add_subplot(gs[2])
        ax3.set_facecolor(BG_CARD)
        resid = y_te - y_pred_ols
        ax3.hist(resid, bins=12, color=ACCENT_TEAL, alpha=0.7, edgecolor='white', linewidth=0.5)
        kde_x = np.linspace(resid.min() - 2, resid.max() + 2, 200)
        kde = stats.gaussian_kde(resid)
        ax3_twin = ax3.twinx()
        ax3_twin.plot(kde_x, kde(kde_x), color=WHITE, linewidth=2)
        ax3_twin.set_ylabel("Density", color=GREY_LIGHT, fontsize=9)
        ax3_twin.tick_params(colors=GREY_LIGHT, labelsize=8)
        ax3.axvline(0, color=WHITE, linewidth=1.5, linestyle='--', alpha=0.7)
        apply_dark_style(ax3, "Residual Distribution", "Residual Value", "Frequency")

    else:  # ML only (idx == 2)
        fig = plt.figure(figsize=(15, 6))
        fig.patch.set_facecolor(BG_DARK)
        gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35,
                               left=0.08, right=0.97, top=0.88, bottom=0.12)

        ax1 = fig.add_subplot(gs[0])
        ax1.set_facecolor(BG_CARD)
        imp = gb.feature_importances_
        bcol = [ACCENT_TEAL, ACCENT_GREEN, ACCENT_GOLD, ACCENT_PURP]
        bars = ax1.bar(bar_names, imp, color=bcol, alpha=0.85, edgecolor='white', linewidth=0.5)
        for bar, val in zip(bars, imp):
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.008,
                     f"{val:.3f}", ha='center', color=WHITE, fontsize=8, fontweight='bold')
        apply_dark_style(ax1, "ML Feature Importance", "", "Importance Score")

        ax2 = fig.add_subplot(gs[1])
        ax2.set_facecolor(BG_CARD)
        ax2.scatter(y_te, y_pred_gb, color=ACCENT_GREEN, s=60, alpha=0.85, zorder=3,
                    edgecolors='white', linewidth=0.5)
        lims = [min(y.min(), y_pred_gb.min()) - 5, max(y.max(), y_pred_gb.max()) + 5]
        ax2.plot(lims, lims, color=RED_PRIMARY, linewidth=2, linestyle='--', label='Perfect Fit', alpha=0.8)
        apply_dark_style(ax2, "Actual vs Predicted", "Actual Values", "Predicted Values")
        ax2.legend(fontsize=9, facecolor=BG_DARK, edgecolor=GREY_DARK, labelcolor=WHITE)

        ax3 = fig.add_subplot(gs[2])
        ax3.set_facecolor(BG_CARD)
        resid = y_te - y_pred_gb
        ax3.hist(resid, bins=12, color=ACCENT_GREEN, alpha=0.7, edgecolor='white', linewidth=0.5)
        kde_x = np.linspace(resid.min() - 2, resid.max() + 2, 200)
        kde = stats.gaussian_kde(resid)
        ax3_twin = ax3.twinx()
        ax3_twin.plot(kde_x, kde(kde_x), color=WHITE, linewidth=2)
        ax3_twin.set_ylabel("Density", color=GREY_LIGHT, fontsize=9)
        ax3_twin.tick_params(colors=GREY_LIGHT, labelsize=8)
        ax3.axvline(0, color=WHITE, linewidth=1.5, linestyle='--', alpha=0.7)
        apply_dark_style(ax3, "Residual Distribution", "Residual Value", "Frequency")

    plt.tight_layout()
    embed_figure(fig, parent)


def build(parent):
    """Render all modeling diagnostics on one screen."""
    inner = make_scrollable(parent)
    m = _fit_models()
    _add_metric_cards(inner, m)
    _add_equation(inner, m['ols'])

    # Build a composite figure with all 4 diagnostic plots
    fig = plt.figure(figsize=(15, 12))
    fig.patch.set_facecolor(BG_DARK)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3,
                           left=0.08, right=0.95, top=0.95, bottom=0.05)

    bar_names = ["Revenue", "Subscribers", "Mktg\nSpend", "Competitors"]
    ols, gb = m['ols'], m['gb']
    y_te, y_pred_ols, y_pred_gb = m['y_te'], m['y_pred_ols'], m['y_pred_gb']
    y = m['y']

    # 1. OLS Coefficients
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(BG_CARD)
    colors_bar = [ACCENT_GREEN if c > 0 else RED_PRIMARY for c in ols.coef_]
    ax1.barh(bar_names, ols.coef_, color=colors_bar, alpha=0.85)
    apply_dark_style(ax1, "OLS Coefficients", "Value", "")

    # 2. ML Feature Importance
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(BG_CARD)
    ax2.bar(bar_names, gb.feature_importances_, color=[ACCENT_TEAL, ACCENT_GREEN, ACCENT_GOLD, ACCENT_PURP], alpha=0.85)
    apply_dark_style(ax2, "ML Feature Importance", "", "Score")

    # 3. OLS Actual vs Predicted
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor(BG_CARD)
    ax3.scatter(y_te, y_pred_ols, color=ACCENT_TEAL, s=40, alpha=0.8, label='OLS')
    lims = [min(y.min(), y_pred_ols.min())-5, max(y.max(), y_pred_ols.max())+5]
    ax3.plot(lims, lims, color=RED_PRIMARY, linestyle='--')
    apply_dark_style(ax3, "OLS: Actual vs Predicted", "Actual", "Predicted")

    # 4. ML Actual vs Predicted
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor(BG_CARD)
    ax4.scatter(y_te, y_pred_gb, color=ACCENT_GREEN, s=40, alpha=0.8, label='GBR')
    ax4.plot(lims, lims, color=RED_PRIMARY, linestyle='--')
    apply_dark_style(ax4, "ML: Actual vs Predicted", "Actual", "Predicted")

    embed_figure(fig, inner)
