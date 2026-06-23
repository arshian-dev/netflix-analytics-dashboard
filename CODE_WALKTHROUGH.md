# 👨‍💻 Detailed Code Walkthrough

This document provides a line-by-line and step-by-step technical explanation for every major code file in the Netflix Originals Analytics project.

---

## 1. `config.py` – The Core Foundation
This file acts as the central hub for all shared settings, data, and utility functions.

*   **Step 1: Imports & Setup**: Imports `pandas` for data, `matplotlib` for charts, and `tkinter` for the interface. It sets the Matplotlib backend to `TkAgg` to ensure charts render correctly inside Tkinter windows.
*   **Step 2: Brand Palette**: Defines constants for the Netflix theme (e.g., `RED_PRIMARY`, `BG_DARK`). Using these constants ensures the entire dashboard has a consistent, professional look.
*   **Step 3: Variable Definitions**: Lists the column names from the Excel file (`VARS`) and their human-readable aliases (`LABELS`). It also defines which variables are predictors (`X_VARS`) and which is the target (`Y_VAR`).
*   **Step 4: Data Loading**: Loads `Prob_dataset.xlsx` into a Global DataFrame (`df`) so every other file can access the data immediately without reloading it.
*   **Step 5: `apply_dark_style()`**: A helper function that takes a chart axis and applies the dark theme (removes borders, sets grid colors, changes text to white).
*   **Step 6: `embed_figure()`**: Connects Matplotlib to Tkinter. It takes a "Figure" and draws it onto a Tkinter "Frame".
*   **Step 7: `make_scrollable()`**: A complex helper that wraps a Tkinter canvas and scrollbar around a frame, allowing the user to scroll through long pages of analysis.

---

## 2. `main_ui.py` – The Dashboard Controller
This script manages the window and navigation.

*   **Step 1: Tab Definitions**: The `TABS` list defines the name of each tab and links it to the `build()` function of the corresponding module (e.g., `task_02_summary.build`).
*   **Step 2: `NetflixDashboard` Class**: Initializes the main window, sets it to fullscreen (`zoomed`), and sets the dark background.
*   **Step 3: `_build_ui()`**: Creates the header (the "N" logo and title) and the navigation bar at the top.
*   **Step 4: `_switch_tab()`**: The most important logic. When you click a tab, it:
    1. Destroys all widgets currently on the screen.
    2. Closes all open Matplotlib charts to save memory.
    3. Calls the `build()` function of the new tab to "draw" the new screen.
*   **Step 5: Master-Detail Logic**: Includes functions (`_show_master_list`, `_show_detail`) to handle tabs that have a list of items (like the Scatter Matrix drill-down).

---

## 3. `task_02_summary.py` – Descriptive Statistics
Focuses on the mathematical "Snapshot" of the data.

*   **Step 1: Metric Calculation**: Uses Pandas functions like `.mean()`, `.median()`, and `.std()` to calculate stats for each of the 5 variables.
*   **Step 2: UI Stat Cards**: Iterates through the variables and creates a "Card" for each. It uses `tk.Label` to display the values neatly.
*   **Step 3: Time-Series Plotting**: Creates a row of 5 small line charts. It uses `ax.fill_between` to add a subtle red glow under the lines, showing how revenue and content have grown since 2013.

---

## 4. `task_03_boxplots.py` – Distribution & Outliers
Focuses on the spread and shape of the data.

*   **Step 1: `gridspec` Layout**: Uses `GridSpec` to divide the screen into two rows: the top row for charts and the bottom row for text boxes.
*   **Step 2: Boxplot Creation**: Calls `ax.boxplot`. It customizes the "median line" to be thick white and the "whiskers" to match the variable's color.
*   **Step 3: Outlier Detection**: Uses the **IQR (Interquartile Range)** method: `(data > Q3 + 1.5*IQR)`. Any points outside this range are drawn as red circles (fliers).
*   **Step 4: Stats Panel**: Calculates advanced metrics like **Skewness** (is the data leaning left or right?) and **Kurtosis** (is the peak sharp or flat?) and displays them in a monospace font box.

---

## 5. `task_04_scatter.py` – Correlation Analysis
Focuses on how variables move together.

*   **Step 1: Pearson Correlation**: Uses `scipy.stats.pearsonr` to calculate the **r** value. 
*   **Step 2: The N x N Matrix**: Uses a nested loop (for i in range(5), for j in range(5)) to create a 5x5 grid of charts.
*   **Step 3: Diagonal Plots**: If `i == j` (e.g., Revenue vs Revenue), it draws a **Histogram** and a **KDE** (Kernel Density Estimate) curve.
*   **Step 4: Off-Diagonal Plots**: If `i != j`, it draws a scatter plot. It also calculates a simple "Trend Line" (OLS) for every pair.
*   **Step 5: Time Coloring**: Maps the 44 quarters to a color spectrum (`plasma` map), so older data looks purple and newer data looks yellow.

---

## 6. `task_05_modeling.py` – Predictive Analysis
Focuses on building the "Crystal Ball" for predictions.

*   **Step 1: Train/Test Split**: Uses `train_test_split` to hide 25% of the data from the model. This allows us to test the model on "unseen" data to see if it actually works.
*   **Step 2: Model Fitting**:
    - **OLS**: Fits a straight line through the data.
    - **Gradient Boosting**: Builds an ensemble of decision trees to capture non-linear jumps in production.
*   **Step 3: Coefficients**: For OLS, it extracts the weights (e.g., "For every $1B in revenue, Netflix makes X more originals").
*   **Step 4: Feature Importance**: For the ML model, it calculates which variable was most "useful" for making predictions.
*   **Step 5: Actual vs. Predicted**: Draws a scatter plot where the X-axis is the real number and the Y-axis is what the model guessed. The closer the points are to the diagonal dashed line, the more accurate the model is.

---

## 7. `task_06_comparison.py` – Final Evaluation
Focuses on the "Winner" and final results.

*   **Step 1: Full-Timeline Fit**: Runs both models on the entire 10-year dataset to see how they track the history of Netflix.
*   **Step 2: Metric Comparison**: Calculates **MSE** (Mean Squared Error - how far off were the guesses?) and **R²** (how much of the variance did we explain?).
*   **Step 3: Residual Analysis**: Plots the "Errors" (Actual - Predicted). If the errors are randomly scattered around zero, the model is unbiased.
*   **Step 4: Conclusion Logic**: Automatically compares the MSE of both models and declares a "Winner" (usually the Machine Learning model for this dataset).

---

## 8. `Prob_Project.py` – The Legacy Monolith
This is a single script that contains the entire logic of the dashboard in one place.

*   **Design**: It uses the same classes and functions as the modular version but doesn't require importing from `task_02`, `task_03`, etc.
*   **Purpose**: This script is excellent for seeing the "big picture" of how the entire Tkinter app is initialized, updated, and closed in one flow.
