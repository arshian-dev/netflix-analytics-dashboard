# 🎬 Netflix Originals Analytics Dashboard - Project Explanation

This document provides a comprehensive guide to understanding the **Netflix Originals Analytics Dashboard**, a data science project developed for the Probability and Statistics course.

---

## 📌 Project Overview
The primary goal of this project is to analyze Netflix's original content production trends from **2013 to 2023**. It explores how various factors like **Revenue**, **Subscribers**, **Marketing Spend**, and **Competitor Activity** influence the number of Netflix Originals produced each quarter.

The project combines descriptive statistics, visual exploratory data analysis, and predictive modeling (Linear Regression vs. Machine Learning) into a professional, "Netflix-branded" interactive dashboard.

---

## 🏗️ Project Architecture
The project follows a modular design to keep the codebase clean and maintainable:

- **`main_ui.py`**: The entry point. It creates the main window using `tkinter`, manages the navigation tabs, and embeds charts from other modules.
- **`config.py`**: The "brain" of the project. It handles:
  - Loading the dataset (`Prob_dataset.xlsx`).
  - Defining the shared color palette (Netflix dark theme).
  - Providing helper functions to style charts and embed them into the UI.
- **`task_0X_...py`**: Modular scripts where each represents a specific stage of analysis.
- **`Prob_Project.py`**: A standalone, "all-in-one" version of the project (useful for reference or single-script execution).

---

## 📊 Data & Variables
The analysis is based on **44 quarterly observations** (2013–2023).

### Key Variables:
1.  **Netflix Originals Count (Target Variable)**: The number of original titles released.
2.  **Quarterly Revenue (Billion USD)**: Total money earned by Netflix.
3.  **Global Paid Subscribers (Millions)**: Total subscriber base size.
4.  **Marketing Spend (Billion USD)**: Investment in advertising and promotion.
5.  **Major Competitors Active**: Count of significant streaming rivals (e.g., Disney+, HBO Max).

---

## 🔍 Module Breakdown

### 1. Summary Statistics (`task_02_summary.py`)
- **What it does**: Calculates the Mean, Median, Mode, Standard Deviation, and Quartiles for every variable.
- **Visualization**: Displays "Metric Cards" for quick reading and time-series line charts to show growth trends over the decade.

### 2. Box & Whisker Overview (`task_03_boxplots.py`)
- **What it does**: Analyzes the distribution and spread of data.
- **Why it matters**: It helps detect **outliers** (extreme values) and understand the **skewness** (symmetry) of the data.
- **Features**: Includes a detailed statistics panel for each variable (Skewness, Kurtosis, IQR).

### 3. Scatter Plot Matrix (`task_04_scatter.py`)
- **What it does**: Performs **Multivariate Analysis** to see how variables relate to each other.
- **Visuals**: A professional 5x5 matrix showing:
  - **Histograms** on the diagonal (self-distribution).
  - **Scatter plots** on the off-diagonal (pairwise correlation).
- **Interpretation**: Uses the **Pearson Correlation Coefficient (r)** to quantify relationship strength.

### 4. Regression Modeling (`task_05_modeling.py`)
- **What it does**: Builds two predictive models to estimate "Originals Count" based on the other four variables.
- **Models Used**:
  - **OLS (Ordinary Least Squares)**: A standard statistical linear regression.
  - **Gradient Boosting (ML)**: A modern machine learning algorithm that captures complex, non-linear patterns.
- **Diagnostics**: Shows "Actual vs. Predicted" plots and "Residual Distributions" (error analysis).

### 5. Final Comparison & Conclusion (`task_06_comparison.py`)
- **What it does**: Evaluates which model performed better across the entire timeline.
- **Metrics**: Compares **MSE (Mean Squared Error)** and **R² (Coefficient of Determination)**.
- **Finding**: Usually shows that the **Machine Learning model** is more accurate as it adapts better to the rapid growth Netflix experienced in later years.

---

## 🛠️ Technical Stack
- **Python**: Core programming language.
- **Tkinter**: GUI framework for the dashboard.
- **Matplotlib**: Engine for all professional-grade charts.
- **Pandas/NumPy**: Data manipulation and numerical analysis.
- **Scikit-Learn**: Machine learning and regression modeling.
- **SciPy**: Advanced statistical calculations.

---

## 🚀 How to Run
1.  Ensure dependencies are installed: `pip install -r requirements.txt`
2.  Run the dashboard: `python main_ui.py`
3.  Navigate through the tabs at the top to explore the analysis.

---
*This project serves as a bridge between traditional statistics and modern data science, demonstrating how business metrics drive content strategy.*
