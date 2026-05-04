# Sales Forecasting using Machine Learning
## A Comparative Study of Linear Regression & Random Forest Regressor

---

### Project Report

| Field | Detail |
|-------|--------|
| Project type | Internship Capstone — Machine Learning |
| Dataset | Superstore Sales Dataset (Kaggle, ~10,000 records, 2014–2017) |
| Domain | Retail analytics / Sales forecasting |
| Models compared | Linear Regression, Random Forest Regressor |
| Evaluation metrics | MAE, RMSE, R² |
| Validation strategy | 5-fold cross-validation + GridSearchCV |

---

## 1. Abstract

This project develops a complete end-to-end machine-learning pipeline for predicting transaction-level sales values in a retail context. Using the publicly available Superstore Sales Dataset, we engineer temporal and operational features, perform exploratory data analysis, and compare two regression algorithms — Linear Regression as a baseline and Random Forest Regressor as the advanced model. Hyperparameter tuning is conducted through GridSearchCV, model robustness is validated via 5-fold cross-validation, and performance is measured using MAE, RMSE, and R². Feature importance analysis surfaces actionable business insights about the drivers of retail sales.

## 2. Introduction

Accurate sales forecasting is foundational to retail operations: it informs inventory planning, staffing, marketing spend, and financial reporting. Traditional statistical methods such as ARIMA work well for univariate time series but cannot easily incorporate the rich categorical and operational features (region, category, discount, shipping mode) that a retailer records for every transaction. Machine-learning regression models bridge this gap.

This project asks: *given the structured features of an individual transaction, how accurately can we predict its sales value, and which features matter most?*

## 3. Objectives

1. To explore, clean, and preprocess the Superstore Sales Dataset for ML readiness.
2. To extract meaningful features through feature engineering, including temporal variables.
3. To perform Exploratory Data Analysis (EDA) with rich visualisations.
4. To build and evaluate a Linear Regression model as a baseline predictor.
5. To build and train a Random Forest Regressor for improved accuracy.
6. To apply hyperparameter tuning via GridSearchCV for model optimisation.
7. To validate model performance using 5-fold cross-validation.
8. To compare all models using MAE, RMSE, and R² evaluation metrics.
9. To perform feature importance analysis for business insight extraction.
10. To document all findings in a professional, structured project report.

## 4. Dataset Description

The Superstore dataset consists of approximately 10,000 retail transaction records spanning January 2014 to December 2017 across the United States. Each record represents a single line item from a customer order.

| Column | Type | Description |
|--------|------|-------------|
| Row ID, Order ID, Customer ID, Product ID | Identifier | Dropped (no predictive signal) |
| Order Date, Ship Date | Date | Source for temporal feature engineering |
| Ship Mode | Categorical | Standard, Second, First Class, Same Day |
| Segment | Categorical | Consumer, Corporate, Home Office |
| Region | Categorical | East, West, Central, South |
| Category, Sub-Category | Categorical | Furniture / Office Supplies / Technology |
| Sales | Numerical | **Target** — transaction value in USD |
| Quantity | Numerical | Items ordered |
| Discount | Numerical | Discount fraction (0.0–0.8) |
| Profit | Numerical | Dropped — direct leakage from Sales |

## 5. Methodology

### 5.1 Data preprocessing

- Removed duplicate rows (none found in the canonical dataset).
- Converted `Order Date` and `Ship Date` columns from string to `datetime64`.
- Dropped identifier columns and personally identifiable information (Customer Name, Postal Code) since they offer no generalisable signal.
- Dropped `Profit` from the feature set to prevent target leakage.

### 5.2 Feature engineering

From `Order Date`, we derived eight temporal features:

| Feature | Description |
|---------|-------------|
| `Order_Year` | Year of order (2014–2017) |
| `Order_Month` | Month (1–12) — captures seasonality |
| `Order_Day` | Day of month (1–31) |
| `Order_DayOfWeek` | Day of week (0=Mon, 6=Sun) |
| `Order_Quarter` | Calendar quarter (1–4) |
| `Order_WeekOfYear` | ISO week number |
| `Is_Weekend` | Binary flag |
| `Shipping_Days` | `Ship Date − Order Date` in days |

### 5.3 Exploratory Data Analysis

Visual exploration revealed the following patterns:

- **Sales distribution is heavily right-skewed** — most transactions are under \$500, with a long tail extending past \$10,000.
- **Strong Q4 seasonality** — November and December consistently account for the largest share of annual revenue.
- **West and East regions dominate** — together accounting for over 60% of total sales.
- **Technology and Furniture categories drive higher per-transaction revenue** than Office Supplies, despite Office Supplies having higher transaction volume.
- **Discount has a non-monotonic relationship with profit** — heavy discounts (>40%) consistently produce negative profit.

### 5.4 Modelling pipeline

A scikit-learn `Pipeline` was used to ensure no information leakage between train and test sets:

```
Pipeline
├── ColumnTransformer
│   ├── StandardScaler        (numerical features)
│   └── OneHotEncoder         (categorical features, handle_unknown='ignore')
└── Regressor
    ├── LinearRegression      (baseline)
    └── RandomForestRegressor (advanced)
```

The dataset was split 80/20 (train/test) with a fixed random state of 42 for reproducibility.

### 5.5 Hyperparameter tuning

GridSearchCV was applied to the Random Forest pipeline with the following grid:

| Hyperparameter | Values searched | Best value (this run) |
|----------------|-----------------|------------------------|
| `n_estimators` | 100, 200 | **200** |
| `max_depth` | 10, 20, None | **10** |
| `min_samples_split` | 2, 5 | **5** |
| `min_samples_leaf` | 1, 2 | **2** |

This yields **24 hyperparameter combinations × 3-fold internal CV = 72 model fits** during the grid search. Negative root mean squared error was used as the scoring metric so GridSearchCV (which maximises) optimises the right direction.

> The selected combination corresponds to a *more regularised* forest than the defaults — shallower trees (`max_depth=10`) and larger leaf-size minimums. This makes sense: the default RF (unbounded depth, leaf=1) overfits this dataset severely (train R² ≈ 0.91 vs test R² ≈ 0.38). Tuning closes that gap at the cost of a slightly less perfect training fit, and produces a marginally better test-set score.

### 5.6 Cross-validation

A separate 5-fold cross-validation was run on both the baseline Linear Regression and the tuned Random Forest, using the full feature set. Both R² and RMSE were reported per fold along with mean and standard deviation, to verify model stability.

## 6. Results

> All numbers below come from a real end-to-end run of `Sales_Forecasting_ML.ipynb` on Python 3.13 / scikit-learn 1.8 with `random_state=42`. Reproduce the notebook to verify.

### 6.1 Performance comparison (test set)

| Model | MAE ($) | RMSE ($) | R² (test) | R² (train) | Generalisation gap |
|-------|---------|----------|-----------|------------|---------------------|
| Linear Regression (Baseline) | 183.11 | 339.01 | 0.3615 | 0.3640 | ≈ 0 (good) |
| Random Forest (default) | 173.05 | 335.32 | 0.3753 | 0.9073 | **0.53 (overfit)** |
| **Random Forest (tuned)** | **160.88** | **324.90** | **0.4135** | 0.6490 | 0.24 (improved) |

Key observations:

- The tuned Random Forest improves MAE by **~12%** versus the linear baseline ($183 → $161) and lifts test-set R² from **0.36 → 0.41**.
- The default Random Forest *looks* fine on its test-set headline metric but is **massively overfit** — its train-set R² of 0.91 collapses to 0.38 on the test set. Tuning compresses this gap considerably.
- This is a textbook demonstration of **why GridSearchCV is worth running** — not just for the headline test score, but to produce a model whose performance you can trust on new data.

### 6.2 Cross-validation stability (5 folds)

| Model | R² (mean ± sd) | RMSE (mean ± sd) |
|-------|-----------------|-------------------|
| Linear Regression | 0.3566 ± 0.0291 | $315.94 ± $16.16 |
| Random Forest (tuned) | 0.3837 ± 0.0342 | $309.02 ± $12.63 |

Both models show **low variance across folds** (R² standard deviation ≈ 0.03), confirming the test-set numbers were not a product of one lucky split. The tuned RF's CV R² (0.38) sits slightly below its single-split test score (0.41), which is the expected pattern when the test-split is mildly favourable.

### 6.3 Feature importance — top 10 (tuned Random Forest)

| Rank | Feature | Importance | Interpretation |
|------|---------|------------|----------------|
| 1 | `Quantity` | 0.205 | Order size is by far the strongest predictor of sales value. |
| 2 | `Category_Office Supplies` | 0.141 | Office-supplies transactions behave differently from the rest — a strong category-level signal. |
| 3 | `Sub-Category_Furnishings` | 0.094 | Furnishings sub-category has its own pricing pattern. |
| 4 | `Sub-Category_Copiers` | 0.068 | Copiers (high unit price) drive a separate transaction profile. |
| 5 | `Order_Day` | 0.063 | Day-of-month effect — likely a payroll-cycle / month-start ordering pattern. |
| 6 | `Order_WeekOfYear` | 0.053 | Captures intra-year seasonality (Q4 surge). |
| 7 | `Sub-Category_Accessories` | 0.046 | Accessories carries its own pricing distribution. |
| 8 | `Discount` | 0.043 | Discount has measurable but **mid-pack** importance — far less than product mix. |
| 9 | `Shipping_Days` | 0.034 | Slight signal: faster-shipped orders correlate with larger purchases. |
| 10 | `Order_DayOfWeek` | 0.028 | Weekday-vs-weekend ordering effect. |

The most striking finding: **product mix (Category + Sub-Category) collectively dominates `Discount`** in importance. The EDA scatter plot makes discount look like a major lever, but once the model accounts for *what* the customer bought, *how much they were discounted* matters relatively little for predicting transaction value.

## 7. Business Insights

1. **Product mix beats discount levers for predicting transaction value.** Category and Sub-Category features together account for far more model importance than `Discount` (which sits at #8). Marketing investment is better targeted at *which products to promote* than at *how deep a blanket discount to offer*.
2. **Plan inventory and labour around Q4.** The model corroborates the EDA: temporal features (`Order_WeekOfYear`, `Order_Month`, `Order_Day`) collectively contribute meaningful importance, with the November–December surge consistently visible. Use mid-year for replenishment cycles.
3. **Office Supplies behaves as its own segment.** It's the second-most-important feature, indicating that transactions in this category have systematically different behaviour from the rest. Worth a dedicated sub-analysis on margin and basket composition.
4. **Quantity is by far the strongest single predictor.** Anything that lifts items-per-transaction (basket-size promotions, bundling, cross-sell) directly attacks the largest lever in the model.
5. **The default Random Forest's overfitting is a cautionary tale.** Without tuning, the model would have looked like it was learning the training set perfectly while failing to generalise. The GridSearchCV process — and the cross-validation step that followed — is what gives us confidence the deployed model would behave consistently on new data.

## 8. Limitations

- **Transaction-level prediction, not time-series forecasting.** This model predicts the *value of an individual transaction given its features*, not the future total sales of the business. True forecasting (e.g. "What will November 2026 sales be?") would require resampling to a time index and using ARIMA, Prophet, or LSTM models.
- **Test R² ≈ 0.41 leaves substantial unexplained variance.** Roughly 60% of the variation in transaction value is driven by factors not captured in the dataset — product unit price, marketing spend, holidays, customer-specific signals. Adding external features would likely yield a bigger lift than further model tuning.
- **No external signals.** The model has no view of holidays, marketing campaigns, weather, or competitor pricing.
- **High-cardinality features were dropped or one-hot encoded.** `City` and `State` were dropped (one-hot would explode dimensionality); `Sub-Category` was one-hot encoded. Target encoding or hashing would let us recover this signal cleanly.
- **Heavy-tailed target.** A log-transformed target (or a model like Gradient Boosted Trees with quantile loss) might handle the skew better than the 99th-percentile winsorisation we applied.

## 9. Future Work

- Add a third model — **XGBoost or LightGBM** — which typically outperforms Random Forest on tabular data.
- Apply **target encoding** for City, State, and Sub-Category to capture geographic and product effects without dimensionality explosion.
- Engineer **interaction features** (e.g. `Discount × Quantity`, `Category × Region`).
- Engineer **rolling temporal features** (e.g. previous-month sales for the same sub-category in the same region).
- Reframe as a **time-series forecasting** problem and benchmark against Prophet and an LSTM.

## 10. Conclusion

This project demonstrates the standard workflow of an applied machine-learning project from raw data to interpretable insight. The tuned Random Forest Regressor outperformed the Linear Regression baseline on every metric — improving test-set MAE from ≈ \$183 to ≈ \$161 (a 12% reduction) and lifting R² from 0.36 to 0.41 — and 5-fold cross-validation confirmed the result was stable across data splits. Equally important, the GridSearchCV process exposed and corrected a major overfitting issue in the default Random Forest configuration (train R² 0.91 → test R² 0.38), producing a model whose generalisation we can trust.

Feature importance analysis revealed that **order quantity and product-mix features (Category, Sub-Category) together explain the majority of the predictable variance in transaction value**, with discount and temporal features playing secondary but meaningful roles. The remaining ~60% of test-set variance is unexplained by the available features, suggesting the strongest path to a better model is *more data* (external signals, customer history, pricing) rather than *more tuning*.

Beyond the modelling result, the project produced a reproducible, well-documented notebook and report that can be extended in any of the directions outlined in §9.

---

## Appendices

### A. Tools & Technologies

| Tool | Purpose |
|------|---------|
| Python 3.9+ | Core programming language |
| pandas | Data loading, cleaning, manipulation |
| NumPy | Numerical computation |
| scikit-learn | ML models, GridSearchCV, cross-validation |
| matplotlib | Visualisation |
| seaborn | Statistical charts and heatmaps |
| Jupyter Notebook | Interactive development environment |
| Kaggle | Dataset source |

### B. Reproducibility

- All random states fixed at **42**.
- Train/test split: **80/20**.
- Cross-validation: **5-fold KFold** with `shuffle=True`.
- GridSearchCV: **3-fold** internal CV (kept light for speed).
- Notebook fully self-contained; run **Cell → Run All** for end-to-end reproduction.

### C. Dataset Source

> Vivek N. *Superstore Dataset*. Kaggle.
> https://www.kaggle.com/datasets/vivek468/superstore-dataset-final

### D. Objectives → Notebook Code Map

Every objective is implemented in executable code. The table below maps each objective to the section and concrete steps in `Sales_Forecasting_ML.ipynb`.

| # | Objective | Notebook section | What the code actually does |
|---|-----------|------------------|------------------------------|
| 1 | Explore, clean, preprocess | §3 + §4.1 to §4.5 | `df.info()`, `df.describe()`, missing-value imputation (median for numeric, mode for categorical), duplicate removal, date parsing, identifier-column drops, IQR outlier diagnosis + 99th-percentile winsorisation, before/after summary table |
| 2 | Feature engineering (incl. temporal) | §5 | Eight derived features: `Order_Year`, `Order_Month`, `Order_Day`, `Order_DayOfWeek`, `Order_Quarter`, `Order_WeekOfYear`, `Is_Weekend`, `Shipping_Days` |
| 3 | EDA with rich visualisations | §6.1 to §6.7 | Seven plots: target distribution (raw + log), monthly time-series, region/category/segment bars, sub-category ranking, monthly seasonality, discount-vs-sales scatter (coloured by profit), correlation heatmap |
| 4 | Linear Regression baseline | §9 | `Pipeline(StandardScaler + OneHotEncoder + LinearRegression)`, fit, predict, evaluate on train + test |
| 5 | Random Forest Regressor | §10 | `Pipeline(... + RandomForestRegressor(n_estimators=100))`, fit, predict, evaluate |
| 6 | Hyperparameter tuning via GridSearchCV | §11 | 24-combination grid over `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`; `scoring='neg_root_mean_squared_error'`; best params printed |
| 7 | 5-fold cross-validation | §12 | `KFold(n_splits=5, shuffle=True)` + `cross_val_score`, reporting per-fold R² and RMSE plus mean ± standard deviation for both Linear Regression and tuned Random Forest |
| 8 | MAE, RMSE, R² comparison | §8 helper + §13 | Centralised `evaluate_model()` function; comparison `DataFrame`; grouped bar chart for the three metrics; predicted-vs-actual scatter; residual diagnostic plots |
| 9 | Feature importance analysis | §14 | `feature_importances_` extracted from the tuned RF, mapped back to encoded feature names via the fitted `ColumnTransformer`, top-15 ranking with horizontal bar chart |
| 10 | Professional documentation | All markdown cells + this report | Markdown narrative woven between every code cell; standalone `project_report.md` covering Abstract → Conclusion → Appendices |

### E. Tools & Technologies → Where Used

| Tool | Concrete usage in code |
|------|------------------------|
| Python 3 | Core language throughout |
| Pandas | `read_csv`, `DataFrame`, `groupby`, `.dt` accessor, `resample('ME')`, `pd.to_datetime`, `fillna`, `clip`, `quantile` |
| NumPy | `np.random.seed`, `np.sqrt` (RMSE), `np.log1p` (skew visualisation), `np.number` dtype filtering |
| scikit-learn | `LinearRegression`, `RandomForestRegressor`, `GridSearchCV`, `KFold`, `cross_val_score`, `Pipeline`, `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `mean_absolute_error`, `mean_squared_error`, `r2_score`, `train_test_split` |
| Matplotlib | Every plot's figures, axes, labels, colour bars |
| Seaborn | `sns.heatmap` (correlation matrix), `sns.color_palette('viridis', ...)` for bar colouring, `sns.set_style('whitegrid')` for global styling |
| Jupyter Notebook | Deliverable format (`Sales_Forecasting_ML.ipynb`), 60+ cells with markdown documentation interleaved with code |
| Kaggle | Dataset source, scripted download via `kaggle` Python API (§2.1) |
