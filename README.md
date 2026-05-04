# Sales Forecasting using Machine Learning

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/) [![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)](https://scikit-learn.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A comparative study of **Linear Regression** and **Random Forest Regressor** on the Superstore Sales Dataset (~10K transactions, 2014–2017). The tuned Random Forest improves test-set MAE by **~12%** over the linear baseline (R² 0.36 → 0.41) and exposes/fixes a textbook overfitting issue in the default RF (train R² 0.91 → test 0.38) — making this project a useful demonstration of *why hyperparameter tuning and cross-validation matter*, not just a results dump.

![Monthly sales trend 2014–2017](images/monthly_sales_trend.png)

## Highlights

| Model | MAE ($) | RMSE ($) | R² (test) | R² (train) |
|---|---|---|---|---|
| Linear Regression (baseline) | 183.11 | 339.01 | 0.3615 | 0.3640 |
| Random Forest (default) | 173.05 | 335.32 | 0.3753 | 0.9073 (overfit) |
| **Random Forest (tuned)** | **160.88** | **324.90** | **0.4135** | 0.6490 |

![Model comparison — MAE / RMSE / R²](images/model_comparison.png)

5-fold cross-validation confirms stability: LR R² = 0.36 ± 0.03, tuned RF R² = 0.38 ± 0.03.

![Top 15 feature importances from tuned Random Forest](images/feature_importance.png)

The most striking finding: **product mix (Category + Sub-Category) collectively dominates `Discount`** in feature importance. Order quantity is the strongest single predictor (~20% importance); discount sits at #8 (~4%).

See [project_report.md](project_report.md) for the full report and [Sales_Forecasting_ML.ipynb](Sales_Forecasting_ML.ipynb) for the executable pipeline (renders directly on GitHub with all outputs and plots).

## What this project does

Builds an end-to-end ML pipeline:

1. Loads & cleans the Superstore retail transaction dataset
2. Engineers temporal features from order dates
3. Runs exploratory data analysis with rich visualisations
4. Trains a **Linear Regression** baseline
5. Trains a **Random Forest Regressor** and tunes it via **GridSearchCV**
6. Validates with **5-fold cross-validation**
7. Compares all models on **MAE, RMSE, R²**
8. Extracts **feature importance** for business insight

## Project structure

```
.
├── Sales_Forecasting_ML.ipynb   # Main notebook — open this
├── Sample - Superstore.csv      # Dataset (download from Kaggle, see below)
├── images/                      # Generated plots used in this README
├── requirements.txt             # Python dependencies
├── project_report.md            # Final project report
├── LICENSE                      # MIT License
└── README.md                    # This file
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

If you prefer a virtual environment:

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Kaggle API (one-time)

The notebook will auto-download the dataset using the Kaggle API. To enable this:

1. Go to https://www.kaggle.com/settings/account
2. Click **Create New API Token** — this downloads a `kaggle.json` file
3. Place it at:
   - **Linux / macOS:** `~/.kaggle/kaggle.json` then `chmod 600 ~/.kaggle/kaggle.json`
   - **Windows:** `C:\Users\<YourUser>\.kaggle\kaggle.json`

### 3. (Fallback) Manual dataset download

If you'd rather not use the Kaggle API, download `Sample - Superstore.csv` manually from:

> https://www.kaggle.com/datasets/vivek468/superstore-dataset-final

and place it in the project root. The notebook will detect the existing file and skip the API call.

### 4. Run the notebook

```bash
jupyter notebook Sales_Forecasting_ML.ipynb
```

Then **Cell → Run All** to execute every step.

## Expected runtime

| Step | Time on a modern laptop |
|------|------------------------|
| Data loading & EDA | < 30 sec |
| Linear Regression | < 5 sec |
| Random Forest (default) | ~ 30 sec |
| GridSearchCV (24 combinations × 3 folds = 72 fits) | 5–15 min |
| 5-fold cross-validation | 2–5 min |
| **Total** | **~ 10–25 min** |

To run faster while iterating, reduce the grid in **Section 11**:

```python
param_grid = {
    'regressor__n_estimators':      [100],
    'regressor__max_depth':         [10, 20],
    'regressor__min_samples_split': [2],
    'regressor__min_samples_leaf':  [1],
}
```

## Results summary (actual run, scikit-learn 1.8, `random_state=42`)

| Model | MAE ($) | RMSE ($) | R² (test) | R² (train) |
|-------|---------|----------|-----------|------------|
| Linear Regression (baseline) | 183.11 | 339.01 | 0.3615 | 0.3640 |
| Random Forest (default) | 173.05 | 335.32 | 0.3753 | 0.9073 (overfit) |
| **Random Forest (tuned)** | **160.88** | **324.90** | **0.4135** | 0.6490 |

The tuned RF improves MAE by ~12% over the linear baseline and exposes/fixes a severe overfitting issue in the default RF (train R² 0.91 vs test 0.38). 5-fold CV confirms stability (R² std ≈ 0.03). Exact numbers will vary slightly with scikit-learn version. See [project_report.md](project_report.md) for full results and feature-importance breakdown.

## Tools & technologies

`Python 3.9+` · `pandas` · `numpy` · `scikit-learn` · `matplotlib` · `seaborn` · `Jupyter Notebook`

## License

Submitted as an internship project deliverable. Educational use.
