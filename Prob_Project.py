import tkinter as tk
from tkinter import ttk, font
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import FancyBboxPatch
import matplotlib.patches as mpatches
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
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

VARS = ["Netflix_Originals_Count","Quarterly_Revenue_Billion_USD",
        "Global_Paid_Subscribers_Millions","Marketing_Spend_Billion_USD",
        "Major_Competitors_Active"]
LABELS = ["Originals Count","Revenue (B$)","Subscribers (M)","Mktg Spend (B$)","Competitors"]
COLORS = [RED_PRIMARY, ACCENT_TEAL, ACCENT_GREEN, ACCENT_GOLD, ACCENT_PURP]

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
df = pd.read_excel("Prob_dataset.xlsx")
X_vars = ["Quarterly_Revenue_Billion_USD","Global_Paid_Subscribers_Millions",
          "Marketing_Spend_Billion_USD","Major_Competitors_Active"]
Y_var  = "Netflix_Originals_Count"

# ─── MATPLOTLIB STYLE ─────────────────────────────────────────────────────────
def apply_dark_style(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(BG_CARD)
    ax.tick_params(colors=GREY_LIGHT, labelsize=8)
    ax.xaxis.label.set_color(GREY_LIGHT)
    ax.yaxis.label.set_color(GREY_LIGHT)
    ax.title.set_color(WHITE)
    for spine in ax.spines.values():
        spine.set_edgecolor(GREY_DARK)
    ax.grid(True, color=GREY_DARK, linewidth=0.5, alpha=0.6)
    if title:  ax.set_title(title, color=WHITE, fontsize=10, fontweight='bold', pad=8)
    if xlabel: ax.set_xlabel(xlabel, color=GREY_LIGHT, fontsize=8)
    if ylabel: ax.set_ylabel(ylabel, color=GREY_LIGHT, fontsize=8)

# ══════════════════════════════════════════════════════════════════════════════
class NetflixDashboard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Netflix Originals Analytics Dashboard")
        self.configure(bg=BG_DARK)
        self.state('zoomed')
        
        # Master-Detail state tracking
        self.current_detail_view = None  # Track which detail view is active (boxplot, scatter, etc.)
        self.selected_boxplot_idx = 0
        self.selected_scatter_idx = 0
        self.selected_regression_idx = 0
        self.selected_comparison_idx = None
        
        self._build_ui()

    # ── TOP HEADER ──────────────────────────────────────────────────────────
    def _build_ui(self):
        # Header
        hdr = tk.Frame(self, bg=BG_PANEL, height=64)
        hdr.pack(fill='x', side='top')
        hdr.pack_propagate(False)

        logo = tk.Label(hdr, text="N", bg=RED_PRIMARY, fg=WHITE,
                        font=("Georgia", 26, "bold"), width=2, padx=4)
        logo.pack(side='left', padx=(16,6), pady=8)
        tk.Label(hdr, text="ETFLIX  ORIGINALS  ANALYTICS", bg=BG_PANEL, fg=WHITE,
                 font=("Georgia", 16, "bold")).pack(side='left', pady=20)
        tk.Label(hdr, text="Probability and Statistics Final Project  •  2013–2023 Quarterly Data",
                 bg=BG_PANEL, fg=GREY_MID, font=("Helvetica", 9)).pack(side='right', padx=20, pady=22)

        # Red accent line
        tk.Frame(self, bg=RED_PRIMARY, height=2).pack(fill='x')

        # Tab bar
        self._build_tabs()

    def _build_tabs(self):
        tab_bar = tk.Frame(self, bg=BG_PANEL)
        tab_bar.pack(fill='x')

        self.content = tk.Frame(self, bg=BG_DARK)
        self.content.pack(fill='both', expand=True)

        tabs = [
            ("📊  Summary Statistics", self._show_summary),
            ("📦  Box & Whisker",       self._show_boxplot),
            ("🔵  Scatter Matrix",      self._show_scatter),
            ("📈  Regression Models",   self._show_regression),
            ("🤖  ML vs OLS Compare",  self._show_comparison),
        ]
        self.tab_btns = []
        self.active_tab = tk.IntVar(value=0)

        for i, (label, cmd) in enumerate(tabs):
            btn = tk.Button(tab_bar, text=label, bg=BG_PANEL, fg=GREY_LIGHT,
                            font=("Helvetica", 9, "bold"), bd=0, pady=10,
                            activebackground=GREY_DARK, activeforeground=WHITE,
                            cursor="hand2",
                            command=lambda c=cmd, idx=i: self._switch_tab(c, idx))
            btn.pack(side='left', padx=2)
            self.tab_btns.append(btn)

        tk.Frame(tab_bar, bg=GREY_DARK, height=1).pack(fill='x', side='bottom')

        # Show first tab
        self._switch_tab(self._show_summary, 0)

    def _switch_tab(self, cmd, idx):
        for w in self.content.winfo_children():
            w.destroy()
        for i, btn in enumerate(self.tab_btns):
            if i == idx:
                btn.config(bg=RED_PRIMARY, fg=WHITE)
            else:
                btn.config(bg=BG_PANEL, fg=GREY_LIGHT)
        # Reset detail view state when switching tabs
        self.current_detail_view = None
        cmd()

    # ── HELPER: Master-Detail UI components ─────────────────────────────────
    def _create_master_list(self, parent, items):
        """Create a numbered clickable list of items in Master view"""
        container = tk.Frame(parent, bg=BG_DARK)
        container.pack(fill='both', expand=True, padx=20, pady=20)
        
        # Title
        title_frame = tk.Frame(container, bg=BG_DARK)
        title_frame.pack(fill='x', pady=(0, 20))
        tk.Label(title_frame, text="Available Plots", bg=BG_DARK, fg=WHITE,
                font=("Georgia", 14, "bold")).pack(anchor='w')
        tk.Label(title_frame, text="Click on any item below to view that visualization",
                bg=BG_DARK, fg=GREY_MID, font=("Helvetica", 10)).pack(anchor='w', pady=(4, 0))
        
        # Scrollable list
        list_frame = tk.Frame(container, bg=BG_DARK)
        list_frame.pack(fill='both', expand=True)
        
        canvas = tk.Canvas(list_frame, bg=BG_DARK, highlightthickness=0)
        scrollbar = ttk.Scrollbar(list_frame, orient='vertical', command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg=BG_DARK)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Create list items
        for idx, (number, item_text, callback) in enumerate(items):
            item_btn = tk.Button(
                scrollable_frame,
                text=f"{number}  –  {item_text}",
                bg=BG_CARD,
                fg=WHITE,
                font=("Helvetica", 11),
                bd=0,
                pady=12,
                padx=20,
                anchor='w',
                activebackground=RED_PRIMARY,
                activeforeground=WHITE,
                cursor="hand2",
                command=callback
            )
            item_btn.pack(fill='x', pady=8)
        
        canvas.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        
        return container

    def _create_back_button(self, parent, callback):
        """Create a prominent 'Go Back' button"""
        back_btn = tk.Button(
            parent,
            text="← Back to List",
            bg=RED_PRIMARY,
            fg=WHITE,
            font=("Helvetica", 10, "bold"),
            bd=0,
            pady=8,
            padx=16,
            activebackground=RED_DARK,
            activeforeground=WHITE,
            cursor="hand2",
            command=callback
        )
        back_btn.pack(anchor='nw', padx=16, pady=12)
        return back_btn

    # ── HELPER: embed matplotlib figure ─────────────────────────────────────
    def _embed(self, fig, parent=None):
        parent = parent or self.content
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True, padx=8, pady=8)
        return canvas

    # ════════════════════════════════════════════════════════════════════════
    # TASK 02 — SUMMARY STATISTICS
    # ════════════════════════════════════════════════════════════════════════
    def _show_summary(self):
        outer = tk.Frame(self.content, bg=BG_DARK)
        outer.pack(fill='both', expand=True)

        # Title strip
        tk.Label(outer, text="SUMMARY STATISTICS", bg=BG_DARK, fg=RED_PRIMARY,
                 font=("Georgia", 13, "bold")).pack(pady=(12,4))
        tk.Label(outer, text="Descriptive statistics for all model variables  (N = 44 quarterly observations)",
                 bg=BG_DARK, fg=GREY_MID, font=("Helvetica", 9)).pack()

        # Cards row
        cards_frame = tk.Frame(outer, bg=BG_DARK)
        cards_frame.pack(fill='x', padx=16, pady=10)

        stat_labels = ["Mean","Median","Std Dev","Min","Q1","Q3","Max","Mode"]
        for col_idx, (var, label, color) in enumerate(zip(VARS, LABELS, COLORS)):
            s = df[var]
            mode_val = s.mode().iloc[0]
            vals = [s.mean(), s.median(), s.std(), s.min(),
                    s.quantile(0.25), s.quantile(0.75), s.max(), mode_val]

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
                fmt = f"{val:,.2f}" if var != "Major_Competitors_Active" else f"{val:.1f}"
                tk.Label(row_f, text=fmt, bg=BG_CARD, fg=WHITE,
                         font=("Helvetica", 8, "bold"), anchor='e').pack(side='right')

            tk.Frame(card, height=8, bg=BG_CARD).pack()

        # Time series mini charts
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
            ax.set_xticklabels(['2013','2016','2018','2021','2023'], fontsize=5.5, color=GREY_MID)
            ax.grid(True, color=GREY_DARK, linewidth=0.4, alpha=0.5)

        plt.tight_layout(pad=0.8)
        self._embed(fig, outer)

    # ════════════════════════════════════════════════════════════════════════
    # TASK 03 — BOX & WHISKER (Master-Detail Pattern)
    # ════════════════════════════════════════════════════════════════════════
    def _show_boxplot(self):
        """Show master list or detail view of box plots"""
        outer = tk.Frame(self.content, bg=BG_DARK)
        outer.pack(fill='both', expand=True)
        
        tk.Label(outer, text="BOX & WHISKER PLOTS", bg=BG_DARK, fg=RED_PRIMARY,
                 font=("Georgia", 13, "bold")).pack(pady=(12,2))
        tk.Label(outer, text="Distribution, spread and outlier detection",
                 bg=BG_DARK, fg=GREY_MID, font=("Helvetica", 9)).pack(pady=(0,4))
        
        if self.current_detail_view != 'boxplot' or self.current_detail_view is None:
            # Show master list
            self.current_detail_view = 'boxplot_master'
            items = [
                (i+1, f"Box & Whisker for {LABELS[i]}", 
                 lambda idx=i: self._show_boxplot_detail(outer, idx))
                for i in range(len(VARS))
            ]
            self._create_master_list(outer, items)
        
    def _show_boxplot_detail(self, parent_outer, var_idx):
        """Show detail view for specific box plot"""
        # Clear parent and rebuild with back button
        for w in self.content.winfo_children():
            w.destroy()
        
        outer = tk.Frame(self.content, bg=BG_DARK)
        outer.pack(fill='both', expand=True)
        
        tk.Label(outer, text="BOX & WHISKER PLOTS", bg=BG_DARK, fg=RED_PRIMARY,
                 font=("Georgia", 13, "bold")).pack(pady=(12,2))
        tk.Label(outer, text="Distribution, spread and outlier detection",
                 bg=BG_DARK, fg=GREY_MID, font=("Helvetica", 9)).pack(pady=(0,4))
        
        # Back button
        self._create_back_button(outer, lambda: self._reset_to_boxplot_master())
        
        # Generate and display the specific boxplot
        self.selected_boxplot_idx = var_idx
        self._plot_boxplot_content(outer, var_idx)
    
    def _reset_to_boxplot_master(self):
        """Return to box plot master list"""
        self.current_detail_view = None
        self._show_boxplot()
    
    def _plot_boxplot_content(self, parent, var_idx):
        """Create and display boxplot for selected variable"""
        var = VARS[var_idx]
        label = LABELS[var_idx]
        color = COLORS[var_idx]

        fig = plt.figure(figsize=(14, 6))
        fig.patch.set_facecolor(BG_DARK)
        gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35, 
                               left=0.08, right=0.95, top=0.85, bottom=0.15)

        # Left: Individual boxplot with details
        ax1 = fig.add_subplot(gs[0])
        ax1.set_facecolor(BG_CARD)

        data = df[var].dropna()
        bp = ax1.boxplot(data, patch_artist=True, notch=False,
                        widths=0.4, showfliers=True,
                        flierprops=dict(marker='o', color=RED_GLOW, markersize=8,
                                        markerfacecolor=RED_GLOW, alpha=0.85),
                        medianprops=dict(color=WHITE, linewidth=3),
                        whiskerprops=dict(color=color, linewidth=2),
                        capprops=dict(color=color, linewidth=2.5),
                        boxprops=dict(facecolor=color+'40', edgecolor=color, linewidth=2.2))

        # Detect outliers
        Q1, Q3 = data.quantile(0.25), data.quantile(0.75)
        IQR = Q3 - Q1
        outs = data[(data < Q1-1.5*IQR) | (data > Q3+1.5*IQR)]

        ax1.set_title(f"{label} — Detailed Distribution", color=color, 
                     fontsize=11, fontweight='bold', pad=12)
        ax1.set_ylabel("Value", color=GREY_LIGHT, fontsize=9)
        ax1.set_xticklabels([label])
        ax1.tick_params(colors=GREY_LIGHT, labelsize=9)
        for spine in ax1.spines.values():
            spine.set_edgecolor(GREY_DARK)
        ax1.grid(True, axis='y', color=GREY_DARK, linewidth=0.5, alpha=0.6)

        # Right: Statistics panel
        ax2 = fig.add_subplot(gs[1])
        ax2.axis('off')

        stats_text = f"""
DESCRIPTIVE STATISTICS — {label.upper()}

Mean:                    {data.mean():.2f}
Median (Q2):            {data.median():.2f}
Std Deviation:          {data.std():.2f}

Q1 (25th percentile):   {data.quantile(0.25):.2f}
Q3 (75th percentile):   {data.quantile(0.75):.2f}
IQR:                     {IQR:.2f}

Minimum:                {data.min():.2f}
Maximum:                {data.max():.2f}
Range:                   {data.max()-data.min():.2f}

Outliers:               {len(outs)} point{'s' if len(outs)!=1 else ''}
Skewness:               {data.skew():.3f}
Kurtosis:               {data.kurtosis():.3f}
"""

        ax2.text(0.05, 0.95, stats_text, transform=ax2.transAxes,
                fontsize=9, verticalalignment='top', fontfamily='monospace',
                color=WHITE, bbox=dict(boxstyle='round', facecolor=BG_CARD, 
                                      edgecolor=color, linewidth=1.5, alpha=0.9),
                pad=10)

        plt.suptitle("", fontsize=1)
        self._embed(fig, parent)

    # ════════════════════════════════════════════════════════════════════════
    # TASK 04 — SCATTER MATRIX (Master-Detail Pattern)
    # ════════════════════════════════════════════════════════════════════════
    def _show_scatter(self):
        """Show master list or detail view of scatter plots"""
        outer = tk.Frame(self.content, bg=BG_DARK)
        outer.pack(fill='both', expand=True)

        tk.Label(outer, text="SCATTER PLOT MATRIX", bg=BG_DARK, fg=RED_PRIMARY,
                 font=("Georgia", 13, "bold")).pack(pady=(12,2))
        tk.Label(outer, text="Pairwise relationships with regression fit and r² values",
                 bg=BG_DARK, fg=GREY_MID, font=("Helvetica", 9)).pack(pady=(0,4))

        if self.current_detail_view != 'scatter' or self.current_detail_view is None:
            # Show master list
            self.current_detail_view = 'scatter_master'
            
            # Build pair options
            pairs = []
            pair_counter = 0
            for i, var_x in enumerate(VARS):
                for j, var_y in enumerate(VARS):
                    if i < j:  # Only upper triangle
                        label_x = LABELS[i]
                        label_y = LABELS[j]
                        pair_label = f"{label_x} vs {label_y}"
                        pairs.append({
                            'idx': pair_counter,
                            'label': pair_label,
                            'var_x': var_x,
                            'var_y': var_y,
                            'idx_x': i,
                            'idx_y': j
                        })
                        pair_counter += 1
            
            self.scatter_pairs = pairs
            
            items = [
                (p['idx']+1, p['label'], 
                 lambda pair_idx=p['idx']: self._show_scatter_detail(outer, pair_idx))
                for p in pairs
            ]
            self._create_master_list(outer, items)
    
    def _show_scatter_detail(self, parent_outer, pair_idx):
        """Show detail view for specific scatter plot"""
        # Clear parent and rebuild with back button
        for w in self.content.winfo_children():
            w.destroy()
        
        outer = tk.Frame(self.content, bg=BG_DARK)
        outer.pack(fill='both', expand=True)
        
        tk.Label(outer, text="SCATTER PLOT MATRIX", bg=BG_DARK, fg=RED_PRIMARY,
                 font=("Georgia", 13, "bold")).pack(pady=(12,2))
        tk.Label(outer, text="Pairwise relationships with regression fit and r² values",
                 bg=BG_DARK, fg=GREY_MID, font=("Helvetica", 9)).pack(pady=(0,4))
        
        # Back button
        self._create_back_button(outer, lambda: self._reset_to_scatter_master())
        
        # Generate and display the specific scatter plot
        self.selected_scatter_idx = pair_idx
        self._plot_scatter_content(outer, pair_idx)
    
    def _reset_to_scatter_master(self):
        """Return to scatter plot master list"""
        self.current_detail_view = None
        self._show_scatter()
    
    def _plot_scatter_content(self, parent, pair_idx):
        """Create and display scatter plot for selected pair"""
        pair = self.scatter_pairs[pair_idx]
        var_x, var_y = pair['var_x'], pair['var_y']
        idx_x, idx_y = pair['idx_x'], pair['idx_y']
        label_x = LABELS[idx_x]
        label_y = LABELS[idx_y]
        color_x = COLORS[idx_x]
        color_y = COLORS[idx_y]

        fig = plt.figure(figsize=(12, 8))
        fig.patch.set_facecolor(BG_DARK)
        gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.35,
                               left=0.1, right=0.93, top=0.88, bottom=0.12)

        quarters = np.arange(len(df))
        cmap = matplotlib.cm.get_cmap('plasma')
        t_colors = [cmap(i/len(df)) for i in range(len(df))]

        # Main scatter plot
        ax_main = fig.add_subplot(gs[0, :])
        ax_main.set_facecolor(BG_CARD)
        
        x_data, y_data = df[var_x].values, df[var_y].values
        scatter = ax_main.scatter(x_data, y_data, c=t_colors, s=80, alpha=0.8, 
                                 zorder=3, edgecolors='white', linewidth=0.5)
        
        # OLS fit line
        m, b, r, p, se = stats.linregress(x_data, y_data)
        x_fit = np.linspace(x_data.min(), x_data.max(), 100)
        ax_main.plot(x_fit, m*x_fit+b, color=RED_PRIMARY, linewidth=2.5, 
                    alpha=0.85, label=f'OLS Fit (r²={r**2:.3f})')
        
        ax_main.set_xlabel(label_x, color=GREY_LIGHT, fontsize=10)
        ax_main.set_ylabel(label_y, color=GREY_LIGHT, fontsize=10)
        ax_main.set_title(f"{label_x} vs {label_y} — Relationship Analysis",
                         color=WHITE, fontsize=12, fontweight='bold', pad=10)
        ax_main.tick_params(colors=GREY_LIGHT, labelsize=9)
        for spine in ax_main.spines.values():
            spine.set_edgecolor(GREY_DARK)
        ax_main.grid(True, color=GREY_DARK, linewidth=0.5, alpha=0.5)
        ax_main.legend(fontsize=10, facecolor=BG_DARK, edgecolor=GREY_DARK, labelcolor=WHITE, loc='upper left')

        # X variable distribution (bottom left)
        ax_x = fig.add_subplot(gs[1, 0])
        ax_x.set_facecolor(BG_CARD)
        kde_x = np.linspace(x_data.min(), x_data.max(), 200)
        kde_x_obj = stats.gaussian_kde(x_data)
        ax_x.fill_between(kde_x, kde_x_obj(kde_x), alpha=0.4, color=color_x)
        ax_x.plot(kde_x, kde_x_obj(kde_x), color=color_x, linewidth=2)
        ax_x.set_xlabel(label_x, color=GREY_LIGHT, fontsize=9)
        ax_x.set_ylabel("Density", color=GREY_LIGHT, fontsize=9)
        ax_x.set_title(f"{label_x} Distribution", color=color_x, fontsize=10, fontweight='bold')
        ax_x.tick_params(colors=GREY_LIGHT, labelsize=8)
        for spine in ax_x.spines.values():
            spine.set_edgecolor(GREY_DARK)
        ax_x.grid(True, color=GREY_DARK, linewidth=0.4, alpha=0.5)

        # Y variable distribution (bottom right)
        ax_y = fig.add_subplot(gs[1, 1])
        ax_y.set_facecolor(BG_CARD)
        kde_y = np.linspace(y_data.min(), y_data.max(), 200)
        kde_y_obj = stats.gaussian_kde(y_data)
        ax_y.fill_between(kde_y, kde_y_obj(kde_y), alpha=0.4, color=color_y)
        ax_y.plot(kde_y, kde_y_obj(kde_y), color=color_y, linewidth=2)
        ax_y.set_xlabel(label_y, color=GREY_LIGHT, fontsize=9)
        ax_y.set_ylabel("Density", color=GREY_LIGHT, fontsize=9)
        ax_y.set_title(f"{label_y} Distribution", color=color_y, fontsize=10, fontweight='bold')
        ax_y.tick_params(colors=GREY_LIGHT, labelsize=8)
        for spine in ax_y.spines.values():
            spine.set_edgecolor(GREY_DARK)
        ax_y.grid(True, color=GREY_DARK, linewidth=0.4, alpha=0.5)

        # Colorbar for time
        sm = plt.cm.ScalarMappable(cmap='plasma', norm=plt.Normalize(0, len(df)-1))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=[ax_main, ax_x, ax_y], orientation='vertical', 
                           fraction=0.012, pad=0.01)
        cbar.ax.tick_params(colors=GREY_LIGHT, labelsize=7)
        tick_positions = [0, 11, 23, 35, 43]
        cbar.set_ticks(tick_positions)
        cbar.set_ticklabels(['2013','2016','2018','2021','2023'])
        cbar.set_label("Time Period", color=GREY_LIGHT, fontsize=8)

        self._embed(fig, parent)

    # ════════════════════════════════════════════════════════════════════════
    # TASK 05 — REGRESSION MODELS (Master-Detail Pattern)
    # ════════════════════════════════════════════════════════════════════════
    def _show_regression(self):
        """Show master list or detail view of regression models"""
        outer = tk.Frame(self.content, bg=BG_DARK)
        outer.pack(fill='both', expand=True)

        tk.Label(outer, text="REGRESSION MODEL RESULTS", bg=BG_DARK, fg=RED_PRIMARY,
                 font=("Georgia", 13, "bold")).pack(pady=(12,2))
        tk.Label(outer, text="Multiple Linear Regression (OLS) & Gradient Boosting Regressor (ML)",
                 bg=BG_DARK, fg=GREY_MID, font=("Helvetica", 9)).pack(pady=(0,6))

        if self.current_detail_view != 'regression' or self.current_detail_view is None:
            # Show master list
            self.current_detail_view = 'regression_master'
            
            items = [
                (1, "Both Models - Side-by-Side Comparison",
                 lambda: self._show_regression_detail(outer, 0)),
                (2, "OLS Linear Regression - Detailed Analysis",
                 lambda: self._show_regression_detail(outer, 1)),
                (3, "ML Gradient Boosting - Detailed Analysis",
                 lambda: self._show_regression_detail(outer, 2)),
            ]
            self._create_master_list(outer, items)

    def _show_regression_detail(self, parent_outer, model_idx):
        """Show detail view for specific regression model"""
        # Clear parent and rebuild with back button
        for w in self.content.winfo_children():
            w.destroy()
        
        outer = tk.Frame(self.content, bg=BG_DARK)
        outer.pack(fill='both', expand=True)
        
        tk.Label(outer, text="REGRESSION MODEL RESULTS", bg=BG_DARK, fg=RED_PRIMARY,
                 font=("Georgia", 13, "bold")).pack(pady=(12,2))
        tk.Label(outer, text="Multiple Linear Regression (OLS) & Gradient Boosting Regressor (ML)",
                 bg=BG_DARK, fg=GREY_MID, font=("Helvetica", 9)).pack(pady=(0,6))
        
        # Back button
        self._create_back_button(outer, lambda: self._reset_to_regression_master())
        
        # Generate and display the specific model visualization
        self.selected_regression_idx = model_idx
        self._plot_regression_content(outer, model_idx)
    
    def _reset_to_regression_master(self):
        """Return to regression master list"""
        self.current_detail_view = None
        self._show_regression()
    
    def _plot_regression_content(self, parent, model_idx):
        """Create and display regression analysis for selected model"""
        # --- Fit models ---
        X = df[X_vars].values
        y = df[Y_var].values
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)

        # OLS
        ols = LinearRegression()
        ols.fit(X_tr, y_tr)
        y_pred_ols = ols.predict(X_te)
        ols_mse   = mean_squared_error(y_te, y_pred_ols)
        ols_r2    = r2_score(y_te, y_pred_ols)
        ols_full  = ols.predict(X)

        # ML (Gradient Boosting)
        gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                        max_depth=3, random_state=42)
        gb.fit(X_tr, y_tr)
        y_pred_gb = gb.predict(X_te)
        gb_mse   = mean_squared_error(y_te, y_pred_gb)
        gb_r2    = r2_score(y_te, y_pred_gb)
        gb_full  = gb.predict(X)

        # --- Metric cards ---
        card_frame = tk.Frame(parent, bg=BG_DARK)
        card_frame.pack(fill='x', padx=20, pady=4)

        metric_data = [
            ("OLS — R²",  f"{ols_r2:.4f}",  ACCENT_TEAL),
            ("OLS — MSE", f"{ols_mse:.2f}",  ACCENT_TEAL),
            ("OLS — RMSE",f"{ols_mse**0.5:.2f}", ACCENT_TEAL),
            ("ML  — R²",  f"{gb_r2:.4f}",   ACCENT_GREEN),
            ("ML  — MSE", f"{gb_mse:.2f}",   ACCENT_GREEN),
            ("ML  — RMSE",f"{gb_mse**0.5:.2f}", ACCENT_GREEN),
        ]
        for ci, (title, val, col) in enumerate(metric_data):
            c = tk.Frame(card_frame, bg=BG_CARD)
            c.grid(row=0, column=ci, padx=6, sticky='ew')
            card_frame.columnconfigure(ci, weight=1)
            tk.Frame(c, bg=col, height=3).pack(fill='x')
            tk.Label(c, text=title, bg=BG_CARD, fg=GREY_LIGHT,
                     font=("Helvetica", 8), pady=4).pack()
            tk.Label(c, text=val, bg=BG_CARD, fg=WHITE,
                     font=("Helvetica", 13, "bold"), pady=2).pack()
            tk.Frame(c, height=6, bg=BG_CARD).pack()

        # --- Equation panel ---
        eq_frame = tk.Frame(parent, bg=BG_CARD)
        eq_frame.pack(fill='x', padx=20, pady=6)
        tk.Label(eq_frame, text="  OLS MODEL EQUATION", bg=BG_CARD, fg=ACCENT_TEAL,
                 font=("Courier", 8, "bold"), pady=4).pack(anchor='w')
        coef_str = " + ".join([f"({c:.3f})·{n}" for c, n in zip(ols.coef_, 
                               ["Revenue","Subscribers","MktgSpend","Competitors"])])
        eq_text = f"  Originals = {ols.intercept_:.2f} + {coef_str}"
        tk.Label(eq_frame, text=eq_text, bg=BG_CARD, fg=WHITE,
                 font=("Courier", 8), pady=2, wraplength=900, justify='left').pack(anchor='w')
        tk.Frame(eq_frame, height=4, bg=BG_CARD).pack()

        # --- Diagnostic chart based on model selection ---
        if model_idx == 0:  # Both Models
            fig = plt.figure(figsize=(15, 6))
            fig.patch.set_facecolor(BG_DARK)
            gs = gridspec.GridSpec(1, 4, figure=fig, wspace=0.35,
                                   left=0.05, right=0.97, top=0.88, bottom=0.12)

            # Panel 1: OLS coefficients
            ax1 = fig.add_subplot(gs[0])
            ax1.set_facecolor(BG_CARD)
            coef_names = ["Revenue","Subscribers","Mktg\nSpend","Competitors"]
            colors_bar = [ACCENT_GREEN if c > 0 else RED_PRIMARY for c in ols.coef_]
            bars = ax1.barh(coef_names, ols.coef_, color=colors_bar, alpha=0.85, edgecolor='none')
            for bar, val in zip(bars, ols.coef_):
                ax1.text(val + (max(abs(ols.coef_))*0.03 if val>=0 else -max(abs(ols.coef_))*0.03),
                         bar.get_y()+bar.get_height()/2, f"{val:.2f}",
                         va='center', ha='left' if val>=0 else 'right',
                         color=WHITE, fontsize=7.5, fontweight='bold')
            ax1.axvline(0, color=GREY_MID, linewidth=0.8)
            apply_dark_style(ax1, "OLS Coefficients", "Coefficient Value", "")

            # Panel 2: OLS Actual vs Predicted
            ax2 = fig.add_subplot(gs[1])
            ax2.set_facecolor(BG_CARD)
            ax2.scatter(y_te, y_pred_ols, color=ACCENT_TEAL, s=40, alpha=0.85, zorder=3, label='OLS')
            lims = [min(y.min(), y_pred_ols.min())-5, max(y.max(), y_pred_ols.max())+5]
            ax2.plot(lims, lims, color=RED_PRIMARY, linewidth=1.5, linestyle='--', label='Perfect fit')
            apply_dark_style(ax2, "OLS: Actual vs Predicted", "Actual", "Predicted")
            ax2.legend(fontsize=7, facecolor=BG_DARK, edgecolor=GREY_DARK, labelcolor=WHITE)

            # Panel 3: ML feature importance
            ax3 = fig.add_subplot(gs[2])
            ax3.set_facecolor(BG_CARD)
            imp = gb.feature_importances_
            imp_names = ["Revenue","Subscribers","Mktg\nSpend","Competitors"]
            bar_colors = [ACCENT_TEAL, ACCENT_GREEN, ACCENT_GOLD, ACCENT_PURP]
            bars2 = ax3.bar(imp_names, imp, color=bar_colors, alpha=0.85, edgecolor='none')
            for bar, val in zip(bars2, imp):
                ax3.text(bar.get_x()+bar.get_width()/2, val+0.005,
                         f"{val:.3f}", ha='center', color=WHITE, fontsize=7.5, fontweight='bold')
            apply_dark_style(ax3, "ML Feature Importance", "", "Importance Score")

            # Panel 4: ML Actual vs Predicted
            ax4 = fig.add_subplot(gs[3])
            ax4.set_facecolor(BG_CARD)
            ax4.scatter(y_te, y_pred_gb, color=ACCENT_GREEN, s=40, alpha=0.85, zorder=3, label='GBR')
            ax4.plot(lims, lims, color=RED_PRIMARY, linewidth=1.5, linestyle='--', label='Perfect fit')
            apply_dark_style(ax4, "ML: Actual vs Predicted", "Actual", "Predicted")
            ax4.legend(fontsize=7, facecolor=BG_DARK, edgecolor=GREY_DARK, labelcolor=WHITE)

        elif model_idx == 1:  # OLS only
            fig = plt.figure(figsize=(15, 6))
            fig.patch.set_facecolor(BG_DARK)
            gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35,
                                   left=0.08, right=0.97, top=0.88, bottom=0.12)

            # OLS coefficients
            ax1 = fig.add_subplot(gs[0])
            ax1.set_facecolor(BG_CARD)
            coef_names = ["Revenue","Subscribers","Mktg\nSpend","Competitors"]
            colors_bar = [ACCENT_GREEN if c > 0 else RED_PRIMARY for c in ols.coef_]
            bars = ax1.barh(coef_names, ols.coef_, color=colors_bar, alpha=0.85, edgecolor='none')
            for bar, val in zip(bars, ols.coef_):
                ax1.text(val + (max(abs(ols.coef_))*0.03 if val>=0 else -max(abs(ols.coef_))*0.03),
                         bar.get_y()+bar.get_height()/2, f"{val:.2f}",
                         va='center', ha='left' if val>=0 else 'right',
                         color=WHITE, fontsize=8, fontweight='bold')
            ax1.axvline(0, color=GREY_MID, linewidth=0.8)
            apply_dark_style(ax1, "OLS Coefficients", "Coefficient Value", "")

            # Actual vs Predicted
            ax2 = fig.add_subplot(gs[1])
            ax2.set_facecolor(BG_CARD)
            ax2.scatter(y_te, y_pred_ols, color=ACCENT_TEAL, s=60, alpha=0.85, zorder=3, edgecolors='white', linewidth=0.5)
            lims = [min(y.min(), y_pred_ols.min())-5, max(y.max(), y_pred_ols.max())+5]
            ax2.plot(lims, lims, color=RED_PRIMARY, linewidth=2, linestyle='--', label='Perfect Fit', alpha=0.8)
            apply_dark_style(ax2, "Actual vs Predicted", "Actual Values", "Predicted Values")
            ax2.legend(fontsize=9, facecolor=BG_DARK, edgecolor=GREY_DARK, labelcolor=WHITE)

            # Residuals distribution
            ax3 = fig.add_subplot(gs[2])
            ax3.set_facecolor(BG_CARD)
            resid = y_te - y_pred_ols
            ax3.hist(resid, bins=12, color=ACCENT_TEAL, alpha=0.7, edgecolor='white', linewidth=0.5)
            kde_x = np.linspace(resid.min()-2, resid.max()+2, 200)
            kde = stats.gaussian_kde(resid)
            ax3_twin = ax3.twinx()
            ax3_twin.plot(kde_x, kde(kde_x), color=WHITE, linewidth=2, label='KDE')
            ax3_twin.set_ylabel("Density", color=GREY_LIGHT, fontsize=9)
            ax3_twin.tick_params(colors=GREY_LIGHT, labelsize=8)
            ax3.axvline(0, color=WHITE, linewidth=1.5, linestyle='--', alpha=0.7)
            apply_dark_style(ax3, "Residual Distribution", "Residual Value", "Frequency")

        else:  # ML only (model_idx == 2)
            fig = plt.figure(figsize=(15, 6))
            fig.patch.set_facecolor(BG_DARK)
            gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35,
                                   left=0.08, right=0.97, top=0.88, bottom=0.12)

            # Feature importance
            ax1 = fig.add_subplot(gs[0])
            ax1.set_facecolor(BG_CARD)
            imp = gb.feature_importances_
            imp_names = ["Revenue","Subscribers","Mktg\nSpend","Competitors"]
            bar_colors = [ACCENT_TEAL, ACCENT_GREEN, ACCENT_GOLD, ACCENT_PURP]
            bars = ax1.bar(imp_names, imp, color=bar_colors, alpha=0.85, edgecolor='white', linewidth=0.5)
            for bar, val in zip(bars, imp):
                ax1.text(bar.get_x()+bar.get_width()/2, val+0.008,
                         f"{val:.3f}", ha='center', color=WHITE, fontsize=8, fontweight='bold')
            apply_dark_style(ax1, "ML Feature Importance", "", "Importance Score")

            # Actual vs Predicted
            ax2 = fig.add_subplot(gs[1])
            ax2.set_facecolor(BG_CARD)
            ax2.scatter(y_te, y_pred_gb, color=ACCENT_GREEN, s=60, alpha=0.85, zorder=3, edgecolors='white', linewidth=0.5)
            lims = [min(y.min(), y_pred_gb.min())-5, max(y.max(), y_pred_gb.max())+5]
            ax2.plot(lims, lims, color=RED_PRIMARY, linewidth=2, linestyle='--', label='Perfect Fit', alpha=0.8)
            apply_dark_style(ax2, "Actual vs Predicted", "Actual Values", "Predicted Values")
            ax2.legend(fontsize=9, facecolor=BG_DARK, edgecolor=GREY_DARK, labelcolor=WHITE)

            # Residuals distribution
            ax3 = fig.add_subplot(gs[2])
            ax3.set_facecolor(BG_CARD)
            resid = y_te - y_pred_gb
            ax3.hist(resid, bins=12, color=ACCENT_GREEN, alpha=0.7, edgecolor='white', linewidth=0.5)
            kde_x = np.linspace(resid.min()-2, resid.max()+2, 200)
            kde = stats.gaussian_kde(resid)
            ax3_twin = ax3.twinx()
            ax3_twin.plot(kde_x, kde(kde_x), color=WHITE, linewidth=2, label='KDE')
            ax3_twin.set_ylabel("Density", color=GREY_LIGHT, fontsize=9)
            ax3_twin.tick_params(colors=GREY_LIGHT, labelsize=8)
            ax3.axvline(0, color=WHITE, linewidth=1.5, linestyle='--', alpha=0.7)
            apply_dark_style(ax3, "Residual Distribution", "Residual Value", "Frequency")

        plt.tight_layout()
        self._embed(fig, parent)

    # ════════════════════════════════════════════════════════════════════════
    # TASK 06 — COMPARISON: PREDICTED vs ACTUAL (Master-Detail Pattern)
    # ════════════════════════════════════════════════════════════════════════
    def _show_comparison(self):
        """Show master list or detail view of model comparison"""
        outer = tk.Frame(self.content, bg=BG_DARK)
        outer.pack(fill='both', expand=True)

        tk.Label(outer, text="MODEL COMPARISON: PREDICTED vs ACTUAL", bg=BG_DARK, fg=RED_PRIMARY,
                 font=("Georgia", 13, "bold")).pack(pady=(12,2))
        tk.Label(outer, text="OLS vs Gradient Boosting Regressor — Comprehensive Analysis",
                 bg=BG_DARK, fg=GREY_MID, font=("Helvetica", 9)).pack(pady=(0,6))

        if self.current_detail_view != 'comparison' or self.current_detail_view is None:
            # Show master list
            self.current_detail_view = 'comparison_master'
            
            items = [
                (1, "Time Series Comparison - Full Dataset",
                 lambda: self._show_comparison_detail(outer, 0)),
                (2, "Residual Analysis and Error Distribution",
                 lambda: self._show_comparison_detail(outer, 1)),
                (3, "Model Performance Metrics",
                 lambda: self._show_comparison_detail(outer, 2)),
            ]
            self._create_master_list(outer, items)
    
    def _show_comparison_detail(self, parent_outer, comparison_idx):
        """Show detail view for specific comparison visualization"""
        # Clear parent and rebuild with back button
        for w in self.content.winfo_children():
            w.destroy()
        
        outer = tk.Frame(self.content, bg=BG_DARK)
        outer.pack(fill='both', expand=True)
        
        tk.Label(outer, text="MODEL COMPARISON: PREDICTED vs ACTUAL", bg=BG_DARK, fg=RED_PRIMARY,
                 font=("Georgia", 13, "bold")).pack(pady=(12,2))
        tk.Label(outer, text="OLS vs Gradient Boosting Regressor — Comprehensive Analysis",
                 bg=BG_DARK, fg=GREY_MID, font=("Helvetica", 9)).pack(pady=(0,6))
        
        # Back button
        self._create_back_button(outer, lambda: self._reset_to_comparison_master())
        
        # Generate and display the specific comparison visualization
        self.selected_comparison_idx = comparison_idx
        self._plot_comparison_content(outer, comparison_idx)
    
    def _reset_to_comparison_master(self):
        """Return to comparison master list"""
        self.current_detail_view = None
        self._show_comparison()
    
    def _plot_comparison_content(self, parent, comparison_idx):
        """Create and display comparison visualization for selected view"""
        # Fit on full data for visual comparison
        X = df[X_vars].values
        y = df[Y_var].values

        ols = LinearRegression()
        ols.fit(X, y)
        y_ols = ols.predict(X)
        ols_mse = mean_squared_error(y, y_ols)
        ols_r2 = r2_score(y, y_ols)

        gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                        max_depth=3, random_state=42)
        gb.fit(X, y)
        y_gb = gb.predict(X)
        gb_mse = mean_squared_error(y, y_gb)
        gb_r2 = r2_score(y, y_gb)

        quarters = np.arange(len(df))
        xticks = [0, 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43]
        xlabels = [df['Time_Period'].iloc[i] for i in xticks]

        if comparison_idx == 0:  # Time Series Comparison
            fig = plt.figure(figsize=(15, 7))
            fig.patch.set_facecolor(BG_DARK)
            gs = gridspec.GridSpec(1, 1, figure=fig, hspace=0.3, wspace=0.3,
                                   top=0.88, bottom=0.12, left=0.08, right=0.96)

            ax1 = fig.add_subplot(gs[0])
            ax1.set_facecolor(BG_CARD)
            ax1.plot(quarters, y, color=WHITE, linewidth=2.5, zorder=5, label='Actual Data', alpha=0.95, marker='o', markersize=3)
            ax1.plot(quarters, y_ols, color=ACCENT_TEAL, linewidth=2, linestyle='--',
                     zorder=4, label=f'OLS Regression (MSE={ols_mse:.2f}, R²={ols_r2:.3f})', alpha=0.9)
            ax1.plot(quarters, y_gb, color=ACCENT_GREEN, linewidth=2, linestyle='-.',
                     zorder=4, label=f'ML Gradient Boosting (MSE={gb_mse:.2f}, R²={gb_r2:.3f})', alpha=0.9)
            ax1.fill_between(quarters, y, y_ols, alpha=0.1, color=ACCENT_TEAL)
            ax1.fill_between(quarters, y, y_gb,  alpha=0.1, color=ACCENT_GREEN)
            ax1.set_xticks(xticks)
            ax1.set_xticklabels(xlabels, rotation=35, fontsize=7, color=GREY_LIGHT)
            ax1.axvspan(33, 43, alpha=0.08, color=ACCENT_GOLD, label='2022-23 Period')
            apply_dark_style(ax1, "Predicted vs Actual — Full Timeline Comparison", "Time Period (Quarter)", "Netflix Originals Count")
            ax1.legend(fontsize=9, facecolor=BG_DARK, edgecolor=GREY_DARK,
                       labelcolor=WHITE, loc='best', framealpha=0.95)
            ax1.grid(True, color=GREY_DARK, linewidth=0.4, alpha=0.6)

        elif comparison_idx == 1:  # Residual Analysis
            fig = plt.figure(figsize=(15, 8))
            fig.patch.set_facecolor(BG_DARK)
            gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35,
                                   top=0.88, bottom=0.1, left=0.08, right=0.96)

            # OLS residuals bar chart
            ax2 = fig.add_subplot(gs[0, 0])
            ax2.set_facecolor(BG_CARD)
            resid_ols = y - y_ols
            colors_ols = [ACCENT_TEAL if r>=0 else RED_PRIMARY for r in resid_ols]
            ax2.bar(quarters, resid_ols, color=colors_ols, alpha=0.75, width=0.7, edgecolor='white', linewidth=0.3)
            ax2.axhline(0, color=WHITE, linewidth=1.2, linestyle='--', alpha=0.7)
            apply_dark_style(ax2, "OLS Residuals (Actual − Predicted)", "Quarter", "Residual")
            ax2.set_xticks([0, 10, 20, 30, 40])

            # ML residuals bar chart
            ax3 = fig.add_subplot(gs[0, 1])
            ax3.set_facecolor(BG_CARD)
            resid_gb = y - y_gb
            colors_gb = [ACCENT_GREEN if r>=0 else ACCENT_ORAN for r in resid_gb]
            ax3.bar(quarters, resid_gb, color=colors_gb, alpha=0.75, width=0.7, edgecolor='white', linewidth=0.3)
            ax3.axhline(0, color=WHITE, linewidth=1.2, linestyle='--', alpha=0.7)
            apply_dark_style(ax3, "ML Residuals (Actual − Predicted)", "Quarter", "Residual")
            ax3.set_xticks([0, 10, 20, 30, 40])

            # OLS residual distribution
            ax4 = fig.add_subplot(gs[1, 0])
            ax4.set_facecolor(BG_CARD)
            ax4.hist(resid_ols, bins=15, color=ACCENT_TEAL, alpha=0.7, edgecolor='white', linewidth=0.5, density=True)
            kde_x = np.linspace(resid_ols.min()-2, resid_ols.max()+2, 200)
            kde_ols = stats.gaussian_kde(resid_ols)
            ax4.plot(kde_x, kde_ols(kde_x), color=WHITE, linewidth=2, label='KDE')
            ax4.axvline(0, color=WHITE, linewidth=1.2, linestyle='--', alpha=0.7)
            apply_dark_style(ax4, "OLS Residual Distribution", "Residual Value", "Density")
            ax4.legend(fontsize=8, facecolor=BG_DARK, edgecolor=GREY_DARK, labelcolor=WHITE)

            # ML residual distribution
            ax5 = fig.add_subplot(gs[1, 1])
            ax5.set_facecolor(BG_CARD)
            ax5.hist(resid_gb, bins=15, color=ACCENT_GREEN, alpha=0.7, edgecolor='white', linewidth=0.5, density=True)
            kde_gb = stats.gaussian_kde(resid_gb)
            ax5.plot(kde_x, kde_gb(kde_x), color=WHITE, linewidth=2, label='KDE')
            ax5.axvline(0, color=WHITE, linewidth=1.2, linestyle='--', alpha=0.7)
            apply_dark_style(ax5, "ML Residual Distribution", "Residual Value", "Density")
            ax5.legend(fontsize=8, facecolor=BG_DARK, edgecolor=GREY_DARK, labelcolor=WHITE)

        else:  # Model Performance Metrics (comparison_idx == 2)
            fig = plt.figure(figsize=(15, 7))
            fig.patch.set_facecolor(BG_DARK)
            gs = gridspec.GridSpec(1, 3, figure=fig, hspace=0.3, wspace=0.35,
                                   top=0.88, bottom=0.12, left=0.08, right=0.96)

            # MSE comparison
            ax1 = fig.add_subplot(gs[0])
            ax1.set_facecolor(BG_CARD)
            models = ['OLS', 'ML GBR']
            mse_vals = [ols_mse, gb_mse]
            bars_mse = ax1.bar(models, mse_vals, color=[ACCENT_TEAL, ACCENT_GREEN],
                               alpha=0.85, width=0.5, edgecolor='white', linewidth=1)
            for bar, val in zip(bars_mse, mse_vals):
                ax1.text(bar.get_x()+bar.get_width()/2, val+max(mse_vals)*0.03,
                         f"{val:.3f}", ha='center', color=WHITE, fontsize=11, fontweight='bold')
            apply_dark_style(ax1, "Mean Squared Error (MSE) Comparison", "", "MSE Score (Lower is Better)")

            # R² comparison
            ax2 = fig.add_subplot(gs[1])
            ax2.set_facecolor(BG_CARD)
            r2_vals = [ols_r2, gb_r2]
            bars_r2 = ax2.bar(models, r2_vals, color=[ACCENT_TEAL, ACCENT_GREEN],
                              alpha=0.85, width=0.5, edgecolor='white', linewidth=1)
            for bar, val in zip(bars_r2, r2_vals):
                ax2.text(bar.get_x()+bar.get_width()/2, val+max(r2_vals)*0.02,
                         f"{val:.4f}", ha='center', color=WHITE, fontsize=11, fontweight='bold')
            ax2.set_ylim([0, 1])
            apply_dark_style(ax2, "R² Score Comparison", "", "R² Score (Higher is Better)")

            # Model comparison table (as text)
            ax3 = fig.add_subplot(gs[2])
            ax3.axis('off')
            
            better_model = "ML Gradient Boosting" if gb_mse < ols_mse else "OLS Linear Regression"
            improvement = abs(ols_mse - gb_mse) / ols_mse * 100
            
            comparison_text = f"""
MODEL PERFORMANCE COMPARISON

OLS Linear Regression:
  • MSE:  {ols_mse:.3f}
  • R²:   {ols_r2:.4f}
  • RMSE: {ols_mse**0.5:.3f}

ML Gradient Boosting:
  • MSE:  {gb_mse:.3f}
  • R²:   {gb_r2:.4f}
  • RMSE: {gb_mse**0.5:.3f}

Winner: {better_model}
Improvement: {improvement:.1f}%

ML captures nonlinear relationships
that OLS misses at higher volumes.
"""
            ax3.text(0.05, 0.95, comparison_text, transform=ax3.transAxes,
                    fontsize=9.5, verticalalignment='top', fontfamily='monospace',
                    color=WHITE, bbox=dict(boxstyle='round', facecolor=BG_CARD, 
                                          edgecolor=RED_PRIMARY if gb_mse < ols_mse else ACCENT_TEAL,
                                          linewidth=2, alpha=0.95),
                    pad=12)

        self._embed(fig, parent)

# ─── LAUNCH ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = NetflixDashboard()
    app.mainloop()