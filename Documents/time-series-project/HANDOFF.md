# Week 2 Handoff: all 10 tasks done

| Task | Where |
|---|---|
| 1. Multiple configurations, results saved | `configs/experiments.yaml`, `scripts/run_experiments.py`, `experiments/runner.py` |
| 2. Configurable horizons and window sizes | `horizon`, `window_size` in `experiments/config.py`; also in the app and `forecast_file.py` |
| 3. Error analysis | `evaluation/error_analysis.py` (saved in each run's `error_analysis/`) |
| 4. Forecast on new input files | `prediction/upload_forecast.py`, `scripts/forecast_file.py`, samples `data/raw/new_sample_data*.csv` (made by `scripts/make_sample_data.py`) |
| 5. Python interface | `app.py` (Streamlit): pick/upload data, model, horizon, window size; shows forecast, metrics, history |
| 6. Run history | `history/run_history.py` (SQLite, `artifacts/history/forecast_history.db`); filled by experiment runs and by new-file forecasts |
| 7. Importance / sensitivity | `evaluation/importance.py`, saved in each experiment run's `importance/` |
| 8. Export | `experiments/export.py`, `scripts/export_run.py` (csv, json, xlsx) |
| 9. No overwriting | `utils/paths.py`: run folders, export files and history ids are never reused |
| 10. Reproducibility | `experiments/reproduce.py`, `prediction/upload_forecast.py::reproduce_upload_run`, `scripts/reproduce_run.py` |

Checks: 223 tests pass, 100% coverage, `ruff check .` clean. `rf_features_h84` still gives the
README's MAE 4.3956.

## Commands

```bash
pip install -r requirements.txt && pip install -e .
python scripts/run_experiments.py
python scripts/forecast_file.py data/raw/new_sample_data.csv
streamlit run app.py
python scripts/export_run.py latest --format xlsx
python scripts/reproduce_run.py latest          # add --runs artifacts/forecast_runs for new-file runs
pytest
```

## How it fits together

- **Experiment run** (`artifacts/runs/<time>_<name>_<hash>/`): `forecast.csv`, `metrics.json`,
  `config.yaml`, `environment.json` (library versions, data hashes, full model parameters),
  `error_analysis/`, `importance/`.
- **New-file run** (`artifacts/forecast_runs/<time>_<id>/`): `input.csv` (the data that was
  used), `forecast.csv`, `metrics.json`, `config.json` (settings plus hashes of the input,
  the saved model or the training data, and library versions).
- Every run is one row in the history database: id, time, dataset, model, configuration,
  metrics, result path (always forward slashes).
- New files: the saved models are used (`windowed` with window 28, or the tuned `features`
  model). Another window size trains a new Random Forest on `dataset_E_train.csv`.
- Metrics for a new file come from a backtest: the model forecasts the last
  `min(horizon, rows - window)` days from the days before. Needs at least 7 such days,
  otherwise no metrics are saved.
- Reproducing a run recomputes it and compares every predicted value (tolerance 1e-9).
  It warns if the input, model file, training data or library versions changed.

## Known limits

- Lags are fixed at 1, 7, 28 for the `features` approach; `feature_1` and `feature_2` are not
  used by any model (future values are unknown).
- Importance and sensitivity are computed one step ahead on the training data, not on the
  recursive forecast. They exist for experiment runs only.
- New-file metrics are a backtest on the uploaded data itself, not on truly unseen days.
- Generated run folders and the history database are not in `.gitignore`; decide whether to
  commit them.
