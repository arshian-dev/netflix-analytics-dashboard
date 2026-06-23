"""
main_ui.py — Netflix Originals Analytics Dashboard
Central controller with strict Master-Detail drill-down architecture.

State 1 (Master List): A prominent vertical list of clickable items.
State 2 (Detail View): A single graph rendered large, with a '← Back to List' button.
"""
import tkinter as tk
from tkinter import ttk
import matplotlib.pyplot as plt

from config import (
    BG_DARK, BG_CARD, BG_PANEL, RED_PRIMARY, RED_DARK,
    WHITE, GREY_LIGHT, GREY_MID, GREY_DARK,
)

import task_02_summary
import task_03_boxplots
import task_04_scatter
import task_05_modeling
import task_06_comparison

# ─── Tab definitions ──────────────────────────────────────────────────────────
# Each tab is either:
#   "direct"        → has a build(parent) function (no list)
#   "master_detail" → has ITEMS list + build_detail(parent, idx)
# Each tab is now "direct" to show all charts together for the demo.
TABS = [
    {
        "label": "📊  Summary Statistics",
        "type": "direct",
        "title": "SUMMARY STATISTICS",
        "subtitle": "Descriptive statistics and trends for all variables",
        "build": task_02_summary.build,
    },
    {
        "label": "📦  Box & Whisker",
        "type": "direct",
        "title": "BOX & WHISKER OVERVIEW",
        "subtitle": "Distribution comparison across all variables",
        "build": task_03_boxplots.build,
    },
    {
        "label": "🔵  Scatter Matrix",
        "type": "direct",
        "title": "SCATTER PLOT MATRIX (PAIRS PLOT)",
        "subtitle": "Multivariate Analysis: Distributions and Pairwise Correlations",
        "build": task_04_scatter.build,
    },
    {
        "label": "📈  Regression Models",
        "type": "direct",
        "title": "MODELING DIAGNOSTICS",
        "subtitle": "OLS vs Gradient Boosting comparison and performance",
        "build": task_05_modeling.build,
    },
    {
        "label": "🤖  Final Comparison",
        "type": "direct",
        "title": "MODEL COMPARISON & CONCLUSION",
        "subtitle": "Final evaluation of OLS vs ML for the full dataset",
        "build": task_06_comparison.build,
    },
]


class NetflixDashboard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Netflix Originals Analytics Dashboard")
        self.configure(bg=BG_DARK)
        self.state('zoomed')

        # State tracking
        self._active_tab_idx = 0

        self._build_ui()

    # ── UI skeleton ──────────────────────────────────────────────────────
    def _build_ui(self):
        # Header
        hdr = tk.Frame(self, bg=BG_PANEL, height=64)
        hdr.pack(fill='x', side='top')
        hdr.pack_propagate(False)

        logo = tk.Label(hdr, text="N", bg=RED_PRIMARY, fg=WHITE,
                        font=("Georgia", 26, "bold"), width=2, padx=4)
        logo.pack(side='left', padx=(16, 6), pady=8)
        tk.Label(hdr, text="ETFLIX  ORIGINALS  ANALYTICS", bg=BG_PANEL,
                 fg=WHITE, font=("Georgia", 16, "bold")).pack(side='left', pady=20)
        tk.Label(hdr, text="Probability and Statistics Final Project  •  "
                 "2013–2023 Quarterly Data",
                 bg=BG_PANEL, fg=GREY_MID,
                 font=("Helvetica", 9)).pack(side='right', padx=20, pady=22)

        # Red accent line
        tk.Frame(self, bg=RED_PRIMARY, height=2).pack(fill='x')

        # Tab bar
        tab_bar = tk.Frame(self, bg=BG_PANEL)
        tab_bar.pack(fill='x')

        self.tab_btns = []
        for i, tab in enumerate(TABS):
            btn = tk.Button(
                tab_bar, text=tab["label"], bg=BG_PANEL, fg=GREY_LIGHT,
                font=("Helvetica", 9, "bold"), bd=0, pady=10,
                activebackground=GREY_DARK, activeforeground=WHITE,
                cursor="hand2",
                command=lambda idx=i: self._switch_tab(idx),
            )
            btn.pack(side='left', padx=2)
            self.tab_btns.append(btn)

        tk.Frame(tab_bar, bg=GREY_DARK, height=1).pack(fill='x', side='bottom')

        # Content area
        self.content = tk.Frame(self, bg=BG_DARK)
        self.content.pack(fill='both', expand=True)

        # Show first tab
        self._switch_tab(0)

    # ── Tab switching ────────────────────────────────────────────────────
    def _switch_tab(self, idx):
        """Clear content, update tab highlight, and show State 1 for the tab."""
        self._active_tab_idx = idx
        self._clear_content()

        # Highlight active tab
        for i, btn in enumerate(self.tab_btns):
            if i == idx:
                btn.config(bg=RED_PRIMARY, fg=WHITE)
            else:
                btn.config(bg=BG_PANEL, fg=GREY_LIGHT)

        tab = TABS[idx]

        if tab["type"] == "direct":
            # Direct render (e.g., Summary Statistics)
            tab["build"](self.content)
        else:
            # Master-Detail: show State 1 (Master List)
            self._show_master_list(tab)

    # ── State 1: Master List ─────────────────────────────────────────────
    def _show_master_list(self, tab):
        """Render the master list of clickable items for the given tab config."""
        outer = tk.Frame(self.content, bg=BG_DARK)
        outer.pack(fill='both', expand=True)

        # Section title
        tk.Label(outer, text=tab["title"], bg=BG_DARK, fg=RED_PRIMARY,
                 font=("Georgia", 14, "bold")).pack(pady=(18, 4))
        tk.Label(outer, text=tab["subtitle"], bg=BG_DARK, fg=GREY_MID,
                 font=("Helvetica", 10)).pack(pady=(0, 6))

        # Instruction
        tk.Label(outer, text="Click on any item below to view that visualization",
                 bg=BG_DARK, fg=GREY_MID,
                 font=("Helvetica", 9, "italic")).pack(pady=(0, 14))

        # Scrollable list area
        list_container = tk.Frame(outer, bg=BG_DARK)
        list_container.pack(fill='both', expand=True, padx=40, pady=(0, 20))

        canvas = tk.Canvas(list_container, bg=BG_DARK, highlightthickness=0)
        scrollbar = tk.Scrollbar(list_container, orient='vertical',
                                  command=canvas.yview)
        scrollable = tk.Frame(canvas, bg=BG_DARK)

        scrollable.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=scrollable, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)

        # Build item buttons
        for item_idx, item_text in enumerate(tab["items"]):
            number = item_idx + 1

            btn = tk.Button(
                scrollable,
                text=f"  {number}  –  {item_text}",
                bg=BG_CARD,
                fg=WHITE,
                font=("Helvetica", 12),
                bd=0,
                pady=14,
                padx=24,
                anchor='w',
                activebackground=RED_PRIMARY,
                activeforeground=WHITE,
                cursor="hand2",
                command=lambda t=tab, ii=item_idx: self._show_detail(t, ii),
            )
            btn.pack(fill='x', pady=6)

            # Hover effects
            btn.bind("<Enter>", lambda e, b=btn: b.config(bg=GREY_DARK))
            btn.bind("<Leave>", lambda e, b=btn: b.config(bg=BG_CARD))

        canvas.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')

    # ── State 2: Detail View ─────────────────────────────────────────────
    def _show_detail(self, tab, item_idx):
        """Clear master list, show the Back button + single graph."""
        self._clear_content()

        outer = tk.Frame(self.content, bg=BG_DARK)
        outer.pack(fill='both', expand=True)

        # Section title
        tk.Label(outer, text=tab["title"], bg=BG_DARK, fg=RED_PRIMARY,
                 font=("Georgia", 13, "bold")).pack(pady=(12, 2))
        tk.Label(outer, text=tab["subtitle"], bg=BG_DARK, fg=GREY_MID,
                 font=("Helvetica", 9)).pack(pady=(0, 4))

        # ← Back to List button
        back_btn = tk.Button(
            outer,
            text="  ← Back to List  ",
            bg=RED_PRIMARY,
            fg=WHITE,
            font=("Helvetica", 10, "bold"),
            bd=0,
            pady=8,
            padx=16,
            activebackground=RED_DARK,
            activeforeground=WHITE,
            cursor="hand2",
            command=lambda: self._back_to_master(tab),
        )
        back_btn.pack(anchor='nw', padx=16, pady=(8, 6))

        # Render the single detail graph into outer
        tab["build_detail"](outer, item_idx)

    # ── Back navigation ──────────────────────────────────────────────────
    def _back_to_master(self, tab):
        """Return to State 1 (Master List) for the current tab."""
        self._clear_content()
        self._show_master_list(tab)

    # ── Cleanup helper ───────────────────────────────────────────────────
    def _clear_content(self):
        """Destroy all content widgets and close all matplotlib figures."""
        try:
            self.content.unbind_all("<MouseWheel>")
        except Exception:
            pass

        for w in self.content.winfo_children():
            w.destroy()

        plt.close('all')


# ─── LAUNCH ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = NetflixDashboard()
    app.mainloop()
