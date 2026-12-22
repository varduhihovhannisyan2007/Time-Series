# Time Series Forecasting Project

A machine learning project for analyzing historical value data and generating multi-step time series forecasts using Python.

## Project Overview

**Time Series Forecasting Project** explores time series analysis, feature engineering, machine learning model development, and recursive forecasting.

The project implements multiple forecasting approaches, compares their performance against baseline methods, and investigates two Random Forest forecasting strategies:

- A feature-based model using calendar and lag features.
- A sliding-window model using the previous 28 observations.

## What this project is

This is a small, carefully engineered **forecasting workbench** for one univariate daily series, not a general forecasting library and not a production service. A year of daily `value` observations (with a weekly cycle and an upward trend) is used to compare a few simple ways of predicting the next weeks, and most of the code exists to make that comparison trustworthy and repeatable.

What the code shows:

- **The models are deliberately modest.** Naive baselines, a Random Forest on calendar and lag features, and a Random Forest on a 28-day sliding window. Everything is forecast recursively, so each prediction feeds the next one.
- **The engineering is the main contribution.** Data validation, config-driven experiments, run folders that are never overwritten, a SQLite run history, exports, reproduction checks (a re-run must match the saved forecast), error analysis, importance analysis, and tests with 100% line coverage.
- **The results are honest but narrow.** The tuned Random Forest beats the baselines on one 84-day validation window (MAE 4.40 vs 6.91 for seasonal naive). That is one series and one validation period, so it supports "better than the baselines here", not "a good general forecaster". `lag_28` carries about 78% of the model's importance, which suggests the model leans heavily on a strong four-week pattern in this data.
- **The interface is a thin layer on the same code.** The Streamlit app forecasts a new CSV and compares saved runs; it does not contain separate logic.

## Objectives

- Load and validate historical time series data.
- Explore value trends, weekly patterns, and autocorrelation.
- Prepare time series data for machine learning.
- Build baseline and machine learning forecasting models.
- Perform time series cross-validation.
- Optimize model hyperparameters.
- Implement recursive multi-step forecasting.
- Evaluate models using regression metrics.
- Visualize forecasts and residuals.
- Save trained models and preprocessing components.
- Compare several saved forecasts visually.
- Flag days where the forecast error is unexpectedly large.

## Dataset

The project uses two CSV datasets stored in `data/raw/`:

| Dataset | File | Observations | Period |
|---|---|---:|---|
| Training | `dataset_E_train.csv` | 336 | 2024-01-01 to 2024-12-01 |
| Validation/Test | `dataset_E_val.csv` | 84 | 2024-12-02 to 2025-02-23 |

### Dataset Columns

| Column | Description |
|---|---|
| `date` | Daily observation date, with no missing days |
| `value` | Numerical target variable |
| `feature_1` | Numerical feature with values between 0 and 1 |
| `feature_2` | Numerical feature containing positive and negative values |

### Descriptive Statistics

| Statistic | Training | Validation/Test |
|---|---:|---:|
| Minimum `value` | 32.238 | 52.694 |
| Maximum `value` | 88.207 | 90.805 |
| Mean `value` | ~62.7 | 72.9465 |
| `feature_1` range | 0.0065–0.9997 | 0.0098–0.9911 |
| `feature_2` range | -2.7048–2.6847 | -2.2452–2.9818 |

Both datasets contain no missing values. The validation/test dataset contains 84 consecutive daily observations.

### Observed Data Patterns

- **Upward trend:** Value generally increases over the observed period.
- **Weekly seasonality:** A recurring 7-day pattern is visible, with higher values around Tuesday and Wednesday and lower values during weekends.
- **Missing values:** No missing values were found in either dataset.

The additional numerical features were explored during data analysis. They were excluded from the forecasting models because their future availability at prediction time was not established.

## Exploratory Data Analysis

The exploratory analysis investigates:

- Value distribution and descriptive statistics.
- Long-term trend.
- Weekly patterns.
- Autocorrelation at different time lags.
- Missing values and duplicate observations.
- Relationships between additional numerical features and value.

## Methodology

### 1. Data Validation

The data validation process checks:

- Missing values.
- Duplicate dates.
- Chronological ordering.
- Daily frequency.
- Invalid numerical values.

### 2. Feature Engineering

The feature-based forecasting pipeline creates eight features:

- `day_of_week`
- `day_of_month`
- `month`
- `day_of_year`
- `is_weekend`
- `lag_1`
- `lag_7`
- `lag_28`

Calendar features represent temporal information, while lag features provide historical value information.

### 3. Forecasting Approaches

The project implements the following methods.

**Baseline models**
- Naive Forecast.
- Seasonal Naive Forecast.
- Moving Average Forecast.

**Machine learning models**
- Random Forest Regressor.
- Gradient Boosting Regressor.

**Sliding-window approach**
- A separate Random Forest model trained using the previous 28 value observations as input.
- StandardScaler fitted on training windows and reused during prediction.
- `scripts/train_windowed_old.py` preserves an experimental earlier version using `n_estimators=200`, `max_depth=10`, and `min_samples_leaf=4`; it achieved approximately 4.92 validation MAE and is retained for historical comparison.

### 4. Hyperparameter Optimization

The feature-based Random Forest model was optimized using a custom time series cross-validation procedure with recursive multi-step forecasting.

Selected parameters:

| Parameter | Value |
|---|---:|
| `n_estimators` | 200 |
| `max_depth` | 10 |
| `min_samples_leaf` | 4 |
| `random_state` | 42 |

These parameters were selected for the feature-based model and are not claimed to be optimal for the sliding-window model.

### 5. Model Evaluation

The following regression metrics are used:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Mean Absolute Percentage Error (MAPE).

Time series cross-validation uses three expanding-window folds with 28-day validation periods.

An ablation study investigates the contribution of different feature groups.

## Results

### Feature-Based Model Comparison

Results on the 84-observation validation period:

| Model | MAE | RMSE | MAPE (%) |
|---|---:|---:|---:|
| Tuned Random Forest | **4.3956** | **5.2570** | **5.9518** |
| Random Forest | 4.9439 | 5.8521 | 6.6700 |
| Seasonal Naive | 6.9080 | 8.7175 | 9.7326 |
| Moving Average | 7.4685 | 8.8132 | 10.6861 |
| Naive | 8.1551 | 9.8479 | 10.8726 |

The tuned feature-based Random Forest achieved the lowest validation error among these models.

### Sliding-Window Model Evaluation

The separate 28-observation sliding-window Random Forest was evaluated on the same validation period.

| Model | MAE | RMSE | MAPE (%) |
|---|---:|---:|---:|
| Windowed Random Forest | 5.2039 | 6.2644 | 7.0259 |
| Seasonal Naive | 6.9080 | 8.7175 | 9.7326 |
| Moving Average | 7.4685 | 8.8132 | 10.6861 |
| Naive | 8.1551 | 9.8479 | 10.8726 |

The sliding-window model outperformed the baseline methods, but did not outperform the tuned feature-based Random Forest.

### Time Series Cross-Validation

The tuned feature-based Random Forest achieved an average MAE of approximately **4.0116** during hyperparameter tuning.

The original Random Forest achieved an average MAE of approximately **4.1398** in the corresponding cross-validation comparison.

### Feature Importance

The most influential feature in the tuned feature-based Random Forest was `lag_28`, with approximately 77.70% feature importance.

This suggests that value observed 28 days earlier was particularly informative for this model.

## Future Forecasting

The project supports recursive multi-step forecasting.

At each prediction step, the model uses historical observations and, where applicable, its own previous predictions to generate the next forecast.

The sliding-window forecast uses the most recent 28 observations as input.

Generated forecasts and evaluation results are stored in `artifacts/metrics/`.

## Saved Model Artifacts

Trained models and preprocessing components are stored in `artifacts/models/`.

| Artifact | Description |
|---|---|
| `random_forest.joblib` | Original Random Forest model used for evaluation comparisons |
| `random_forest_tuned.joblib` | Tuned feature-based Random Forest model |
| `random_forest_windowed.joblib` | Random Forest model trained on 28-observation sliding windows |
| `window_scaler.joblib` | StandardScaler fitted on training windows and reused during prediction |

The feature-based model is saved by `scripts/train.py`.
The sliding-window model and its fitted scaler are saved by `scripts/train_windowed.py`.

To recreate the tuned feature-based model and the sliding-window model, run `python scripts/train.py` and `python scripts/train_windowed.py`. The original `random_forest.joblib` artifact is retained as a baseline for model comparisons and is loaded by `scripts/evaluate.py`.

The training scripts save the resulting artifacts in `artifacts/models/`.
The saved models and scaler are loaded by the corresponding evaluation and prediction scripts.

## Visualizations

The project includes visualizations for:

- Historical value patterns.
- Weekly seasonality.
- Autocorrelation.
- Relationships between additional numerical features and value.
- Actual vs. predicted value.
- Residual analysis.
- Feature importance.
- Future value forecasts.

Figures are stored in `reports/figures/`.

## Project Structure

```text
time-series-project/
├── configs/
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── artifacts/
│   ├── metrics/
│   ├── models/
│   ├── runs/             # experiment runs (created by run_experiments.py)
│   ├── forecast_runs/    # forecasts of new files (app and forecast_file.py)
│   └── history/          # SQLite history of all runs
├── reports/
│   └── figures/
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── predict_future.py
│   ├── train_windowed.py
│   ├── train_windowed_old.py
│   ├── evaluate_windowed.py
│   ├── explore_data.py
│   ├── inspect_data.py
│   ├── compare_all_models.py
│   ├── compare_models.py
│   ├── compare_models_cv.py
│   ├── time_series_cv.py
│   ├── hyperparameter_tuning.py
│   ├── tune_windowed.py
│   ├── ablation.py
│   ├── plot_forecast.py
│   ├── run_experiments.py
│   ├── forecast_file.py
│   ├── export_run.py
│   ├── reproduce_run.py
│   └── make_sample_data.py
├── src/
│   └── ts_forecasting/
│       ├── data/
│       ├── evaluation/
│       ├── experiments/
│       ├── features/
│       ├── history/
│       ├── models/
│       ├── prediction/
│       ├── preprocessing/
│       ├── utils/
│       └── visualization/
├── tests/
├── app.py
├── README.md
├── requirements.txt
└── pyproject.toml
```

## Installation

Open the project folder:

```bash
cd time-series-project
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

The training and validation CSV files are already included in `data/raw/`.

## Usage

Train the feature-based Random Forest model:

```bash
python scripts/train.py
```

Evaluate the feature-based models:

```bash
python scripts/evaluate.py
```

Train the sliding-window model:

```bash
python scripts/train_windowed.py
```

Evaluate the sliding-window model:

```bash
python scripts/evaluate_windowed.py
```

Generate a future forecast:

```bash
python scripts/predict_future.py
```

### Experiments, new data, history

Run all configurations in `configs/experiments.yaml`. Each run gets its own folder in
`artifacts/runs/` (never overwritten) with `forecast.csv`, `metrics.json`,
`config.yaml`, `environment.json`, `error_analysis/` and `importance/` (model
importance, permutation importance and sensitivity of every input). Runs are also
recorded in the history database.

```bash
python scripts/run_experiments.py
```

Forecast a new CSV (`date, value, feature_1, feature_2`). The sample files in
`data/raw/new_sample_data*.csv` can be used. The last days of the file are used as a
backtest, so accuracy metrics are saved too. Window sizes other than 28 train a new
model on `dataset_E_train.csv`.

```bash
python scripts/forecast_file.py data/raw/new_sample_data.csv --horizon 28
python scripts/forecast_file.py data/raw/new_sample_data_2.csv --approach features
```

The same thing with an interface (pick a sample or upload a file, choose model,
horizon and window size, see the forecast, metrics and the run history):

```bash
pip install -e ".[app]"
streamlit run app.py
```

#### Comparing forecasts and unexpected errors

At the bottom of the app, **Compare forecasts** appears once at least two runs are in the history. Select two or more runs to see their forecasts on one chart (with the actual values, if a run has them), a table of their saved metrics, and, for runs that have actual values, a list of days with unexpected errors.

The same functions can be used from Python:

```python
from ts_forecasting.evaluation.anomaly import detect_error_anomalies, summarize_anomalies
from ts_forecasting.visualization.comparison import (
    load_run_forecast,
    plot_forecast_comparison,
)

a = load_run_forecast("artifacts/runs/<run folder>")
b = load_run_forecast("artifacts/runs/<other run folder>")
plot_forecast_comparison({"features": a, "windowed": b}).savefig("comparison.png")

flagged = detect_error_anomalies(a)          # needs date, actual, predicted_value
print(summarize_anomalies(flagged))
```

**How a day is flagged.** The error is `actual - predicted`. A day is flagged when its robust z-score, computed from the median and the median absolute deviation (MAD) of the errors, is larger than 3.5 in absolute value (the `threshold` argument). Median and MAD are used so that a few very large errors cannot hide by inflating the scale. At least 5 scored days are required. A direction is given for each flag: `under` means the model forecast too low, `over` too high. This finds days that are unusual *compared with the other errors of the same forecast*; it does not tell you why they happened, and a model that is wrong by a similar amount every day will show no anomalies.

On the saved 28-day tuned forecast against the validation data it flags no days.

Export a run as `csv`, `json` or `xlsx` and re-run a run from its saved configuration
(checks that the forecast is identical and warns if data or library versions changed).
Use `--runs artifacts/forecast_runs` for runs made from new files.

```bash
python scripts/export_run.py latest --format xlsx
python scripts/reproduce_run.py latest
```

Run the test suite:

```bash
pytest
```

Check code quality:

```bash
ruff check .
```

## Testing

The project verification process completed successfully:

- **291 tests passed.**
- **100% test coverage** (1028 statements, 0 missed).
- `ruff check .` reports no problems.

Besides tests for each module, two files check the core logic more closely:

- `tests/test_windowing_logic.py`: window counts for several sizes, every target sits right after its window (no look-ahead), consecutive windows shift by one day, the scaler uses training statistics only, and the recursive forecast feeds its own predictions back in and uses only the last `window_size` values.
- `tests/test_evaluation_logic.py`: metrics against hand-computed values, perfect forecasts, RMSE >= MAE, sensitivity to one large error, scaling and row-order invariance, and every rejection path of the prediction check.

`tests/test_anomaly.py` and `tests/test_comparison.py` cover the anomaly detection and the comparison plots; `tests/test_app.py` also drives the comparison section of the interface.

## Limitations

- The training dataset covers approximately one year of observations.
- Forecasting performance may change under different value patterns.
- Recursive forecasting can accumulate prediction errors over longer horizons.
- Validation results do not guarantee future forecasting performance.
- Additional numerical features require known future values before they can be safely incorporated into future predictions.
- The sliding-window model has not been shown to outperform the tuned feature-based model.

## Technologies

Python · Pandas · NumPy · Scikit-learn · Matplotlib · Joblib · Streamlit · Pytest · Ruff

## Keywords

Time Series Forecasting · Machine Learning · Regression

## Reusable snapshots, stability, batch processing and evidence

The following additions complete the reusable workflow around the existing forecasting pipeline.

### 1. Named model snapshots

Snapshots store the fitted estimator, optional preprocessing scaler, settings, and user-supplied metadata together. Names are validated and an existing snapshot is never silently overwritten.

```python
from ts_forecasting.snapshots.store import save_snapshot, load_snapshot, list_snapshots

save_snapshot(
    "rf-window-28",
    model=model,
    scaler=scaler,
    settings={"approach": "windowed", "window_size": 28, "horizon": 14},
    metadata={"dataset": "dataset_E_train.csv", "notes": "baseline run"},
)
snapshot = load_snapshot("rf-window-28")
model = snapshot["model"]
scaler = snapshot["scaler"]
print(snapshot["settings"], snapshot["metadata"])
print(list_snapshots())
```

The default location is `artifacts/snapshots/`; pass `root=` to use another directory.

### 2. Stability across data splits

`ts_forecasting.evaluation.stability.summarize_split_metrics` aggregates scored splits and reports mean MAE plus its standard deviation by default. It also returns per-split metrics. Use `mae_spread="range"` or `"iqr"` when those measures are more appropriate. `evaluate_splits(config, splits)` fits the configured model independently on each `(train_dataframe, validation_dataframe)` pair and returns split results and a summary.

```python
from ts_forecasting.evaluation.stability import evaluate_splits
results, summary = evaluate_splits(config, [(train_a, val_a), (train_b, val_b)])
print(summary["MAE_mean"], summary["MAE_std"])
```

### 3. Batch forecasts

Process one CSV or every CSV in a folder. Each input receives its own forecast run folder and metrics.

```bash
python scripts/batch_forecast.py path/to/csv_folder --horizon 28
python scripts/batch_forecast.py path/to/csv_folder --recursive --approach features
```

The Python API is `run_batch(source, approach="windowed", horizon=28, window_size=28, root=".", recursive=False)` in `ts_forecasting.prediction.batch`.

### 4. Combined reports

Generate a Markdown or HTML report containing settings, evaluation metrics, and a forecast-versus-actual plot:

```bash
python scripts/build_report.py latest --format md
python scripts/build_report.py latest --format html --output reports/latest.html
```

Reports and plot assets are saved with the run by default.

### 5. Evidence bundle

Export a ZIP (or directory) with raw input when available, predictions, settings, metrics, report assets, and a SHA-256 manifest:

```bash
python scripts/export_evidence.py latest --output evidence.zip
python scripts/export_evidence.py latest --directory --output evidence_folder
```

The manifest records each included file's relative path, byte size, and SHA-256 digest. Evidence exports are created as new outputs and do not modify the source run.

### Added automated coverage

`tests/test_missing_features.py` covers snapshot round-tripping and name validation, split aggregation, independent batch outputs, report generation, and evidence ZIP contents/manifest.
