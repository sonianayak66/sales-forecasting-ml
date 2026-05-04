# Sales Forecasting using Machine Learning
## A Comparative Study of Linear Regression, Random Forest, and XGBoost on Rossmann Store Sales

---

### Project Report

| Field | Detail |
|-------|--------|
| Project type | Internship Capstone — Machine Learning |
| Dataset | Rossmann Store Sales (Kaggle competition, ~1M daily-sales records, 1,115 stores, 2013–2015) |
| Domain | Retail analytics / Sales forecasting |
| Models compared | Linear Regression, Random Forest Regressor, XGBoost Regressor |
| Evaluation metrics | MAE, RMSE, R² |
| Validation strategy | 5-fold **time-series** cross-validation + GridSearchCV |

---

## 1. Abstract

This project develops an end-to-end machine-learning pipeline for forecasting daily sales at retail stores. Using the Rossmann Store Sales dataset — over one million daily transaction records across 1,115 German drugstores from 2013–2015 — we engineer temporal, competition, and promotion features, then train and tune three regression models: Linear Regression as a baseline, Random Forest as a non-linear ensemble, and XGBoost as a gradient-boosted alternative. Hyperparameter tuning is performed via GridSearchCV with chronologically-ordered cross-validation, and held-out evaluation uses a six-week future window — the realistic deployment scenario. Tuned XGBoost achieves a test-set R² of **0.8893** with mean absolute error of **€702.53**, dramatically outperforming the linear baseline (R² 0.2572) and slightly edging out the tuned Random Forest. Feature importance analysis surfaces store type, promotion status, and competition distance as the dominant predictive drivers.

## 2. Introduction

Sales forecasting is foundational to retail operations: it informs inventory ordering, staffing, marketing spend, and financial planning. For a chain operating hundreds of locations, even modest improvements in forecast accuracy translate to material reductions in stock-outs, waste, and labour mismatches. Classical statistical forecasting (ARIMA, exponential smoothing) handles univariate time series well but cannot easily incorporate the rich categorical and operational features available in modern retail systems — store type, assortment level, promotional schedules, competitor proximity, holidays. Tree-based machine-learning models bridge this gap.

This project asks: *given historical daily sales for a chain of 1,115 stores, plus auxiliary store and promotional metadata, how accurately can we forecast sales for a future six-week window, and which features drive those predictions?*

## 3. Objectives

1. To explore, clean, and preprocess the Rossmann Store Sales Dataset for ML readiness.
2. To extract meaningful features through feature engineering, including temporal, competition, and promotion variables.
3. To perform Exploratory Data Analysis (EDA) with rich visualisations.
4. To build and evaluate a Linear Regression model as a baseline predictor.
5. To build and tune a Random Forest Regressor as the primary advanced model.
6. To build and tune an XGBoost Regressor as a third comparator.
7. To apply hyperparameter tuning via GridSearchCV for both tree models.
8. To validate model performance using **time-series cross-validation** (chronologically-ordered, not random KFold).
9. To compare all models using MAE, RMSE, and R² evaluation metrics.
10. To perform feature importance analysis for business insight extraction.
11. To save the best model artifact for downstream deployment.
12. To document all findings in a professional, structured project report.

## 4. Dataset Description

The Rossmann Store Sales dataset is sourced from the [Kaggle competition of the same name](https://www.kaggle.com/c/rossmann-store-sales). Two files are used:

### `train.csv` — 1,017,209 rows × 9 columns

| Column | Type | Description |
|--------|------|-------------|
| Store | Integer | Store identifier (1,115 unique stores) |
| Date | Date | Date of the sales record |
| DayOfWeek | Integer | Day of week (1=Mon … 7=Sun) |
| Open | Binary | 1 if the store was open, 0 otherwise |
| Sales | Numerical | **Target** — daily sales in euros |
| Customers | Numerical | **Excluded as feature (leakage)** — daily customer count |
| Promo | Binary | 1 if a promotion was running on this date |
| StateHoliday | Categorical | Public holiday code (`0`/`a`/`b`/`c`) |
| SchoolHoliday | Binary | 1 if affected by school closure |

### `store.csv` — 1,115 rows × 10 columns (joined on `Store`)

| Column | Type | Description |
|--------|------|-------------|
| StoreType | Categorical | Store type (a/b/c/d) |
| Assortment | Categorical | Product range (a=basic, b=extra, c=extended) |
| CompetitionDistance | Numerical | Distance in metres to nearest competitor |
| CompetitionOpenSince(Month/Year) | Numerical | When the nearest competitor opened |
| Promo2 | Binary | Long-term continuous promotion flag |
| Promo2Since(Week/Year) | Numerical | When the store joined Promo2 |
| PromoInterval | Categorical | Calendar months Promo2 is active (e.g. "Jan,Apr,Jul,Oct") |

### Sample-quality observations

- **Closed-store rows constitute ~17% of `train.csv`** (Sales=0 when Open=0). These are filtered out before modelling — they would dominate the loss without contributing predictive signal.
- **`Customers` is excluded as a feature.** In the original competition this is an additional target you must predict; including it in the Sales model would constitute target leakage at deployment time.
- **After filtering, 844,338 informative rows remain.**

## 5. Methodology

### 5.1 Data preprocessing

- Filtered out closed-store rows (`Open=0` or `Sales=0`).
- Parsed `Date` from string to `datetime64`.
- Imputed missing `CompetitionDistance` (3 NaNs → median).
- Filled missing `CompetitionOpenSince*` and `Promo2Since*` with 0, treating "unknown" as a separate category. Filled `PromoInterval` with `'None'` for the 544 stores that don't run Promo2.
- Merged `train.csv` and `store.csv` on `Store`.
- Standardised `StateHoliday` to a string type (it ships as mixed `0` / `'a'` / `'b'` / `'c'`).

### 5.2 Feature engineering

From `Date`, derived seven temporal features: `Year`, `Month`, `Day`, `WeekOfYear`, `IsWeekend`, `IsMonthStart`, `IsMonthEnd`.

From the merged competition fields, derived `MonthsSinceCompetition` — a single numeric feature giving the number of months since the nearest competitor opened (zero for stores with unknown competition data).

From the Promo2 schedule fields, derived `IsPromoMonth` — a binary flag indicating whether the current month is in the store's Promo2 active calendar.

After engineering, intermediate raw fields (`PromoInterval`, `CompetitionOpenSinceMonth/Year`, `Promo2SinceWeek/Year`) were dropped to avoid double-counting.

### 5.3 Exploratory Data Analysis

Visual exploration revealed:

- **Strong December peaks** — German Christmas-season retail surge, visible across all three years.
- **Mondays are the highest-sales day**, presumably as customers stock up after Sunday closures.
- **Promotions roughly double mean daily sales** — confirmed in both boxplot and bar comparisons.
- **Store type `b` is dramatically different** — its mean daily sales materially exceed the other three types.
- **Sales distribution is right-skewed** with a long tail; log-transform produces a near-normal distribution.

### 5.4 Modelling pipeline

A scikit-learn `Pipeline` was used to ensure no information leakage between train and test:

```
Pipeline
├── ColumnTransformer
│   ├── StandardScaler        (numerical features)
│   └── OneHotEncoder         (categorical features, handle_unknown='ignore')
└── Regressor
    ├── LinearRegression      (baseline)
    ├── RandomForestRegressor (advanced, tuned)
    └── XGBRegressor          (third comparator, tuned)
```

### 5.5 Time-series train/test split

Rather than a random 80/20 split, the dataset was split **chronologically**:

- **Test set:** the **last 6 weeks** (40,282 rows from 2015-06-20 onward)
- **Training set:** all earlier data (804,056 rows up to 2015-06-19)

This is the realistic deployment setting — the model must predict *future* days it has never seen — and prevents the optimistic bias that random splits introduce in time-dependent data.

### 5.6 Hyperparameter tuning

GridSearchCV was applied separately to Random Forest and XGBoost. To keep tuning tractable on ~800K training rows, the search ran on a **200,000-row random sample** of the training set with **3-fold CV**; the best parameters were then refit on the full training set.

**Random Forest grid (12 combinations × 3 folds = 36 fits):**

| Hyperparameter | Values searched | Best (this run) |
|----------------|-----------------|------------------|
| `n_estimators` | 50, 100 | **100** |
| `max_depth` | 15, 25, None | **None** (unbounded) |
| `min_samples_leaf` | 1, 5 | **1** |

**XGBoost grid (8 combinations × 3 folds = 24 fits):**

| Hyperparameter | Values searched | Best (this run) |
|----------------|-----------------|------------------|
| `n_estimators` | 200, 400 | **400** |
| `max_depth` | 6, 10 | **10** |
| `learning_rate` | 0.1, 0.05 | **0.1** |

Negative root mean squared error was used as the GridSearchCV scoring metric so the maximisation direction matches the desired minimisation.

### 5.7 Cross-validation strategy

A **5-fold `TimeSeriesSplit`** was applied for honest cross-validation. Unlike random KFold — which would let the model train on Day *D+1* to predict Day *D*, leaking future information — TimeSeriesSplit guarantees each fold's training data strictly precedes its validation data in time. This was run on the 200K-sample for compute tractability.

## 6. Results

> All numbers below come from a real end-to-end run of `Sales_Forecasting_ML.ipynb` on Python 3.13 / scikit-learn 1.8 / xgboost 3.2 with `random_state=42`. Reproduce the notebook to verify.

### 6.1 Performance comparison (test set — last 6 weeks)

| Model | MAE (€) | RMSE (€) | R² (test) | R² (train) | Generalisation gap |
|-------|---------|----------|-----------|------------|---------------------|
| Linear Regression (Baseline) | 1,953.82 | 2,632.51 | 0.2573 | 0.2174 | None — linear underfits |
| Random Forest (default) | 718.51 | 1,044.50 | 0.8831 | 0.9875 | 0.10 (some overfit) |
| Random Forest (tuned) | 714.91 | 1,038.23 | 0.8845 | 0.9882 | 0.10 |
| XGBoost (default) | 981.99 | 1,339.32 | 0.8078 | 0.8632 | 0.06 |
| **XGBoost (tuned)** | **702.53** | **1,016.45** | **0.8893** | 0.9634 | **0.07** |

Key observations:

- **Tuned XGBoost is the best model** on every test-set metric. It edges out the tuned Random Forest by ~€12 in MAE and 0.5 percentage points in R².
- **The linear baseline is dramatically outperformed** — R² 0.26 vs 0.89 — confirming that the relationships in this dataset (interaction-heavy: promotion effects depend on store type, day of week, etc.) are inherently non-linear.
- **Hyperparameter tuning yields modest improvements** for both tree models on this dataset. Random Forest's defaults were already strong; tuning's primary value here was *confirming* that, rather than producing a large lift. This is a useful contrast to scenarios where defaults overfit and tuning is corrective.
- **XGBoost has a smaller train/test gap than RF** — characteristic of gradient boosting with regularisation (learning rate < 1 acts as implicit regularisation per round).

### 6.2 Time-series cross-validation (5 folds)

Run on a 200,000-row sample of the training data, using `TimeSeriesSplit`:

| Model | R² (mean ± sd) | RMSE (mean ± sd) |
|---|---|---|
| Linear Regression | 0.2165 ± 0.0059 | €2,750.66 ± €14.19 |
| XGBoost (tuned) | **0.9020 ± 0.0240** | **€965.30 ± €109.63** |

Both models show **stable behaviour across chronologically-ordered folds** — particularly XGBoost, whose sub-3% R² standard deviation indicates the held-out test result is not a fluke of the split timing.

### 6.3 Feature importance — top 15 (XGBoost tuned)

| Rank | Feature | Importance | Interpretation |
|------|---------|------------|----------------|
| 1 | `StoreType_b` | 0.274 | Type-B stores have a categorically different sales profile — confirmed by EDA. |
| 2 | `Promo` | 0.122 | Active promotion roughly doubles mean daily sales. |
| 3 | `Assortment_a` | 0.070 | Basic-assortment stores behave differently from extended/extra. |
| 4 | `CompetitionDistance` | 0.069 | Competitor proximity materially modulates baseline sales. |
| 5 | `Promo2` | 0.068 | Long-term promotional programme membership matters. |
| 6 | `StoreType_c` | 0.056 | Type-C stores form their own cluster. |
| 7 | `StoreType_a` | 0.056 | Type-A — the most numerous — still carries signal as its own segment. |
| 8 | `Store` | 0.055 | Store-specific effects (location, history) beyond store type. |
| 9 | `StoreType_d` | 0.050 | The fourth store-type category. |
| 10 | `Assortment_c` | 0.038 | Extended-assortment stores have distinct dynamics. |
| 11 | `StateHoliday_0` | 0.020 | Non-holiday days as a signal. |
| 12 | `MonthsSinceCompetition` | 0.018 | Newer competition has stronger effect than mature competition. |
| 13 | `DayOfWeek` | 0.017 | Day-of-week pattern (Monday spike, Sunday closure). |
| 14 | `SchoolHoliday` | 0.015 | School holidays modulate weekday foot traffic. |
| 15 | `IsMonthEnd` | 0.011 | Pay-cycle effect at month-end. |

The most striking finding: **store-related features (StoreType, Assortment, Store, CompetitionDistance) collectively account for over 60% of model importance**, dwarfing temporal features. This is a useful corrective to the intuition that "sales forecasting = time-series modelling" — for this dataset, *which store* is being predicted matters more than *which date*.

### 6.4 Best-model artifact

The tuned XGBoost pipeline is serialised to `rossmann_xgb_tuned.joblib` at the end of the notebook (~few MB), with a load-and-predict sanity check verifying loaded predictions match the in-memory model exactly. This makes the model immediately deployable: any downstream code can `joblib.load(...)` and call `.predict(X)` without re-training.

## 7. Business Insights

1. **Tailor strategy to store type.** `StoreType_b` is the model's most important feature by a wide margin. Type-B stores have an outsized sales profile and should be treated as a distinct category in operational planning, marketing, and inventory allocation.
2. **Promotions deliver measurable lift.** With ~12% feature importance and EDA showing roughly 2× sales doubling under active promotions, the promo programme is unambiguously working. Continue and consider expanding the calendar.
3. **Competition matters — and its effect changes over time.** `CompetitionDistance` is a top-5 feature, and `MonthsSinceCompetition` matters in its own right. Competitor proximity dampens sales, and that effect appears to attenuate as the competition matures (the engineered feature picked up signal).
4. **Plan inventory and staffing for December and Mondays.** EDA confirms strong December seasonality and a clear Monday weekly peak — both should be reflected in operational forecasts.
5. **The Linear Regression baseline (R² 0.26) is a failure mode worth documenting.** It reaffirms that this domain demands non-linear models with feature interactions; investing in linear models alone would substantially underperform.

## 8. Limitations

- **`Customers` is intentionally excluded.** In the actual Rossmann competition this is a separate target — including it as a Sales feature would constitute leakage. A two-stage model (predict Customers, then predict Sales given predicted Customers) would likely lift R² further.
- **Tuning grids are intentionally compact** to keep notebook runtime under ~12 minutes. Larger grids — particularly for XGBoost, which has many tunable hyperparameters (`subsample`, `colsample_bytree`, `min_child_weight`, regularisation parameters) — would likely yield another 1–2 R² percentage points.
- **No store-specific temporal features.** Lag features such as *trailing 7-day average sales for this store* typically yield strong signal in time-series problems and were not engineered here for simplicity.
- **No external signals.** Weather, regional economic indicators, marketing-spend data, and macroeconomic events are absent.
- **The training/test split is a single fixed 6-week window.** An extended evaluation would roll the window forward and average performance, demonstrating consistency across multiple realistic deployment scenarios.

## 9. Future Work

- Engineer **per-store rolling features** (trailing 7/14/30-day mean sales, promo uptake rate).
- Build the **two-stage pipeline** with predicted Customers as a feature.
- Try **LightGBM** as a fourth model — typically faster than XGBoost on tabular data with similar accuracy.
- Apply **target encoding** for the `Store` ID directly, capturing per-store baseline more efficiently than one-hot.
- Conduct **rolling-window evaluation** — refit and evaluate on multiple sequential 6-week test windows to demonstrate temporal generalisation.
- Add **macroeconomic and weather features** from public sources.

## 10. Conclusion

This project demonstrates the standard end-to-end workflow of an applied machine-learning forecasting project, from raw multi-million-row data to interpretable business insights and a deployable model artifact. The tuned XGBoost Regressor achieves a six-week-ahead test-set R² of **0.8893** with mean absolute error of **€702.53** per store-day, dramatically outperforming the linear baseline (R² 0.26) and slightly outperforming the tuned Random Forest. Time-series cross-validation confirms the result is stable across chronologically-ordered folds.

Beyond the headline metrics, the project surfaces a clear business takeaway: **store characteristics — store type in particular — dominate sales predictability**, far more than time-of-year or day-of-week. Strategy at this retailer is best tailored at the store-type level rather than via blanket policies.

The trained model is persisted to disk, immediately reusable by downstream code, and the full pipeline is reproducible end-to-end via the bundled notebook with a single `Cell → Run All` execution.

---

## Appendices

### A. Tools & Technologies

| Tool | Purpose |
|------|---------|
| Python 3.9+ | Core programming language |
| pandas | Data loading, cleaning, manipulation |
| NumPy | Numerical computation |
| scikit-learn | Linear Regression, Random Forest, GridSearchCV, TimeSeriesSplit, ColumnTransformer |
| XGBoost | Gradient-boosted trees |
| matplotlib | Visualisation |
| seaborn | Statistical charts and heatmaps |
| joblib | Model persistence |
| Jupyter Notebook | Interactive development environment |
| Kaggle (API) | Dataset source |

### B. Reproducibility

- All random states fixed at **42**.
- Train/test split: chronological (last 6 weeks held out).
- Hyperparameter tuning: 200K-row sample with 3-fold CV; best params refit on full 800K-row training set.
- Time-series cross-validation: 5-fold `TimeSeriesSplit`.
- Notebook fully self-contained; auto-downloads dataset on first run; `Cell → Run All` for end-to-end reproduction.

### C. Dataset Source

> Rossmann. *Rossmann Store Sales* (Kaggle competition).
> https://www.kaggle.com/c/rossmann-store-sales

### D. Objectives → Notebook Code Map

| # | Objective | Notebook section | What the code does |
|---|-----------|------------------|----------------------|
| 1 | Explore, clean, preprocess | §3 + §4 + §5 | `df.info()`, `df.describe()`, missing-value diagnosis, closed-store filtering, `store.csv` imputation, train↔store merge, dtype standardisation |
| 2 | Feature engineering | §6 | Seven temporal features, `MonthsSinceCompetition`, `IsPromoMonth` |
| 3 | EDA with rich visualisations | §7.1–7.7 | Seven plots: monthly trend, day-of-week, promo effect, store type / assortment, holidays, distribution (raw + log), correlation heatmap |
| 4 | Linear Regression baseline | §10 | `Pipeline(StandardScaler + OneHotEncoder + LinearRegression)` |
| 5 | Random Forest tuned | §11 + §12 | Default RF in §11; GridSearchCV with 200K-row sample then refit on full data in §12 |
| 6 | XGBoost (third model) | §13 | XGBoost default + GridSearchCV-tuned variant |
| 7 | Hyperparameter tuning | §12 + §13.1 | Two GridSearchCV runs, scored by negative RMSE |
| 8 | Time-series cross-validation | §14 | `TimeSeriesSplit(n_splits=5)` + `cross_val_score` for both R² and RMSE |
| 9 | MAE / RMSE / R² comparison | §9 + §15 | Centralised `evaluate()` helper; comparison DataFrame; 3-panel bar chart; predicted-vs-actual scatter |
| 10 | Feature importance | §16 | `feature_importances_` from XGBoost mapped through fitted `ColumnTransformer`; top-15 horizontal bar chart |
| 11 | Save model artifact | §17 | `joblib.dump` of best pipeline; load-and-predict sanity check |
| 12 | Professional documentation | All markdown + this report | Markdown narrative throughout the notebook plus standalone `project_report.md` |

### E. Tools & Technologies → Where Used

| Tool | Concrete usage |
|------|----------------|
| Python 3 | Core language throughout |
| Pandas | `read_csv`, `merge`, `DataFrame`, `groupby`, `.dt` accessor, `resample('ME')`, `pd.to_datetime`, `fillna`, `clip` |
| NumPy | `np.random.seed`, `np.sqrt` (RMSE), `np.log1p` (skew visualisation), `np.number` dtype filtering |
| scikit-learn | `LinearRegression`, `RandomForestRegressor`, `GridSearchCV`, `TimeSeriesSplit`, `cross_val_score`, `Pipeline`, `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `mean_absolute_error`, `mean_squared_error`, `r2_score` |
| XGBoost | `XGBRegressor` with `tree_method='hist'` for histogram-based training |
| Matplotlib | All figure/axes/labels/colour-bar work |
| Seaborn | `sns.heatmap` (correlations), `sns.boxplot` (promo effect), `sns.color_palette('viridis', ...)` for bar colouring, `sns.set_style('whitegrid')` for global styling |
| Joblib | `joblib.dump` / `joblib.load` for model persistence |
| Jupyter Notebook | Deliverable format (`Sales_Forecasting_ML.ipynb`) |
| Kaggle (API) | Dataset acquisition via `KaggleApi.competition_download_files` |
