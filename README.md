# Netflix Originals Analytics Dashboard

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-%23ffffff.svg?style=for-the-badge&logo=Matplotlib&logoColor=black)

**Probability and Statistics Final Project (2013–2023)**

## 📊 Overview
This interactive dashboard provides a comprehensive analysis of the **Netflix Originals** dataset, covering quarterly performance metrics from **2013 to 2023**. The project explores trends in original content production, revenue growth, subscriber counts, and marketing efficiency through statistical analysis and predictive modeling.

## ✨ Key Features
- **Summary Statistics**: Explore descriptive metrics (Mean, Median, Std Dev) and historical trends across all variables.
- **Box & Whisker Overview**: Visualize data distributions and detect outliers across the 10-year span.
- **Scatter Plot Matrix**: Analyze multivariate relationships and pairwise correlations between revenue, subscribers, and content.
- **Modeling Diagnostics**: Compare performance between **Ordinary Least Squares (OLS) Regression** and **Gradient Boosting (Machine Learning)** models.
- **Final Comparison**: In-depth evaluation of predictive performance metrics (MAE, MSE, R²) for model selection.

## 🛠️ Prerequisites
- **Python 3.8+**
- **pip** (Python package installer)

## 🚀 Getting Started

### 1. Clone the Repository
Clone the project to your local machine:

```bash
git clone https://github.com/arshian-dev/netflix-analytics-dashboard.git
cd netflix-analytics-dashboard
```

### 2. Environment Setup
First, ensure you are in the project root directory. It is highly recommended to use a virtual environment:

```bash
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
Install the required analytical libraries using the provided `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 4. Run the Dashboard
Launch the graphical interface with the following command:

```bash
python main_ui.py
```

## 📂 Project Structure
- `main_ui.py`: The central GUI controller and dashboard entry point.
- `config.py`: Centralized theme settings (Netflix branding), shared data loading, and helper utilities.
- `task_02_summary.py`: descriptive statistics and time-series trends.
- `task_03_boxplots.py`: Variable distribution and outlier visualization.
- `task_04_scatter.py`: Correlation matrices and scatter plot visualizations.
- `task_05_modeling.py`: Regression analysis and diagnostic plotting.
- `task_06_comparison.py`: Side-by-side performance comparison of OLS vs ML models.
- `Prob_dataset.xlsx`: The source dataset containing 2013–2023 quarterly Netflix data.

---
*Developed for the Probability and Statistics Course Final Project.*
