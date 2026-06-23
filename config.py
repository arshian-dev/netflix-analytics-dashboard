"""
Shared configuration, constants, data loading, and helper functions
for the Netflix Originals Analytics Dashboard.
"""
import os
import tkinter as tk
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import warnings
warnings.filterwarnings('ignore')

# ─── NETFLIX BRAND PALETTE ────────────────────────────────────────────────────
BG_DARK      = "#0f0f0f"
BG_CARD      = "#1a1a1a"
BG_PANEL     = "#141414"
RED_PRIMARY  = "#E50914"
RED_DARK     = "#b20710"
RED_GLOW     = "#ff2b39"
WHITE        = "#ffffff"
GREY_LIGHT   = "#b3b3b3"
GREY_MID     = "#6d6d6e"
GREY_DARK    = "#2a2a2a"
ACCENT_GOLD  = "#f5c518"
ACCENT_TEAL  = "#00b4d8"
ACCENT_GREEN = "#06d6a0"
ACCENT_PURP  = "#c77dff"
ACCENT_ORAN  = "#ff6b35"

# ─── VARIABLE DEFINITIONS ────────────────────────────────────────────────────
VARS = [
    "Netflix_Originals_Count",
    "Quarterly_Revenue_Billion_USD",
    "Global_Paid_Subscribers_Millions",
    "Marketing_Spend_Billion_USD",
    "Major_Competitors_Active",
]
LABELS = [
    "Originals Count",
    "Revenue (B$)",
    "Subscribers (M)",
    "Mktg Spend (B$)",
    "Competitors",
]
COLORS = [RED_PRIMARY, ACCENT_TEAL, ACCENT_GREEN, ACCENT_GOLD, ACCENT_PURP]

# ─── MODELING VARIABLES ──────────────────────────────────────────────────────
X_VARS = [
    "Quarterly_Revenue_Billion_USD",
    "Global_Paid_Subscribers_Millions",
    "Marketing_Spend_Billion_USD",
    "Major_Competitors_Active",
]
Y_VAR = "Netflix_Originals_Count"

# ─── LOAD DATA ───────────────────────────────────────────────────────────────
_data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Prob_dataset.xlsx")
df = pd.read_excel(_data_path)

# ─── MATPLOTLIB STYLE HELPER ─────────────────────────────────────────────────
def apply_dark_style(ax, title="", xlabel="", ylabel=""):
    """Apply the Netflix dark theme to a matplotlib axis."""
    ax.set_facecolor(BG_CARD)
    ax.tick_params(colors=GREY_LIGHT, labelsize=8)
    ax.xaxis.label.set_color(GREY_LIGHT)
    ax.yaxis.label.set_color(GREY_LIGHT)
    ax.title.set_color(WHITE)
    for spine in ax.spines.values():
        spine.set_edgecolor(GREY_DARK)
    ax.grid(True, color=GREY_DARK, linewidth=0.5, alpha=0.6)
    if title:
        ax.set_title(title, color=WHITE, fontsize=10, fontweight='bold', pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=GREY_LIGHT, fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=GREY_LIGHT, fontsize=8)


def embed_figure(fig, parent):
    """Embed a matplotlib figure into a tkinter parent and close it to free memory."""
    canvas = FigureCanvasTkAgg(fig, master=parent)
    canvas.draw()
    canvas.get_tk_widget().pack(fill='both', expand=True, padx=8, pady=8)
    # Do NOT call plt.close here — the canvas still needs the figure alive.
    # Figures are cleaned up in main_ui._switch_tab via plt.close('all') before rebuild.
    return canvas


def make_scrollable(parent):
    """
    Create a scrollable container inside `parent`.
    Returns the inner frame to pack widgets into.
    """
    canvas = tk.Canvas(parent, bg=BG_DARK, highlightthickness=0)
    scrollbar = tk.Scrollbar(parent, orient='vertical', command=canvas.yview)
    inner_frame = tk.Frame(canvas, bg=BG_DARK)

    inner_frame.bind(
        "<Configure>",
        lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
    )

    canvas.create_window((0, 0), window=inner_frame, anchor="nw")
    canvas.configure(yscrollcommand=scrollbar.set)

    # Mouse-wheel scrolling
    def _on_mousewheel(event):
        canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    canvas.bind_all("<MouseWheel>", _on_mousewheel)

    canvas.pack(side='left', fill='both', expand=True)
    scrollbar.pack(side='right', fill='y')

    # Store a cleanup function to unbind the global mousewheel later
    inner_frame._unbind_scroll = lambda: canvas.unbind_all("<MouseWheel>")

    return inner_frame
