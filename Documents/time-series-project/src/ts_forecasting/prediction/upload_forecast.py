"""Forecast a user-supplied CSV with a saved (or freshly trained) model."""
import json
import uuid
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from ts_forecasting.data.validation import validate_time_series
from ts_forecasting.evaluation.metrics import calculate_all_metrics
from ts_forecasting.experiments.config import RunConfig
from ts_forecasting.experiments.provenance import file_sha256, library_versions
from ts_forecasting.experiments.reproduce import (
    ReproductionReport,
    compare_forecasts,
    library_warnings,
)
from ts_forecasting.experiments.runner import fit_model, forecast_with
from ts_forecasting.history.run_history import DEFAULT_DB, PROJECT_ROOT, save_run
from ts_forecasting.utils.paths import create_unique_dir
from ts_forecasting.utils.reproducibility import set_global_seed

REQUIRED_COLUMNS = {"date", "value", "feature_1", "feature_2"}
REFERENCE_TRAIN = "data/raw/dataset_E_train.csv"
SAVED_WINDOW = 28
SAVED_MODELS = {  # approach -> (model file, scaler file)
    "windowed": ("random_forest_windowed.joblib", "window_scaler.joblib"),
    "features": ("random_forest_tuned.joblib", None),
}
MIN_BACKTEST_DAYS = 7
RUNS_DIR = "artifacts/forecast_runs"


def read_upload(source) -> pd.DataFrame:
    """Read, check and sort an uploaded CSV. Raises ValueError with a clear reason."""
    data = pd.read_csv(source)
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        missing = ", ".join(sorted(missing))
        raise ValueError(f"CSV is missing required columns: {missing}")
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    if data[["date", "value"]].isna().any().any():
        raise ValueError("The date/value columns contain invalid or missing values.")
    data = data.sort_values("date").reset_index(drop=True)
    validate_time_series(data)
    return data


def load_model(config: RunConfig, root=PROJECT_ROOT):
    """Return (model, scaler, source); source says where the model came from."""
    root = Path(root)
    saved = SAVED_MODELS[config.approach]
    if config.approach == "features" or config.window_size == SAVED_WINDOW:
        model_path = root / "artifacts/models" / saved[0]
        scaler = joblib.load(root / "artifacts/models" / saved[1]) if saved[1] else None
        source = {"model_file": f"artifacts/models/{saved[0]}",
                  "model_sha256": file_sha256(model_path)}
        return joblib.load(model_path), scaler, source

    reference = root / REFERENCE_TRAIN
    train = pd.read_csv(reference, parse_dates=["date"])
    model, scaler, _, _ = fit_model(config, train)
    source = {"trained_on": REFERENCE_TRAIN,
              "trained_on_sha256": file_sha256(reference)}
    return model, scaler, source


def backtest_metrics(config, model, scaler, data) -> dict:
    """Score the model on the last days of `data`, forecast from the days before."""
    needed = config.window_size if config.approach == "windowed" else SAVED_WINDOW
    days = min(config.horizon, len(data) - needed)
    if days < MIN_BACKTEST_DAYS:
        return {}
    past = data.iloc[:-days].reset_index(drop=True)
    predicted = forecast_with(replace(config, horizon=days), past, model, scaler)
    metrics = calculate_all_metrics(
        data["value"].tail(days).to_numpy(), predicted["predicted_value"].to_numpy()
    )
    return {"n_scored_days": days, **metrics}


def run_upload(data, dataset_name, approach="windowed", horizon=28, window_size=28,
               root=PROJECT_ROOT, record_history=True):
    """Forecast `data`, save everything in a new run folder, record it in history."""
    root = Path(root)
    config = RunConfig(name="upload", approach=approach, horizon=horizon,
                       window_size=window_size)
    config.validate()
    set_global_seed(config.seed)

    model, scaler, source = load_model(config, root)
    forecast = forecast_with(config, data, model, scaler)
    metrics = backtest_metrics(config, model, scaler, data)

    run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
    run_dir = create_unique_dir(root / RUNS_DIR, run_id)
    data.to_csv(run_dir / "input.csv", index=False)
    forecast.to_csv(run_dir / "forecast.csv", index=False)
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    saved_config = {
        "source": "upload", "dataset_name": dataset_name, **asdict(config), **source,
        "input_sha256": file_sha256(run_dir / "input.csv"),
        "libraries": library_versions(),
    }
    (run_dir / "config.json").write_text(
        json.dumps(saved_config, indent=2), encoding="utf-8")

    if record_history:
        save_run(root / DEFAULT_DB, run_id=run_dir.name, dataset_name=dataset_name,
                 model_name=f"random_forest ({approach})", configuration=saved_config,
                 metrics=metrics, result_path=run_dir / "forecast.csv")
    return run_dir, forecast, metrics


def reproduce_upload_run(run_dir, root=PROJECT_ROOT, tolerance=1e-9):
    """Recompute an upload run from its saved input and config and compare."""
    run_dir = Path(run_dir)
    saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    config = RunConfig(**{k: saved[k] for k in
                          ("name", "approach", "horizon", "window_size", "seed")})
    warnings = library_warnings(saved["libraries"])
    if file_sha256(run_dir / "input.csv") != saved["input_sha256"]:
        warnings.append("input.csv changed since the original run.")

    model, scaler, source = load_model(config, root)
    for key in ("model_sha256", "trained_on_sha256"):
        if key in saved and source[key] != saved[key]:
            warnings.append(f"{key} differs: the model or its training data changed.")

    data = pd.read_csv(run_dir / "input.csv", parse_dates=["date"])
    new = forecast_with(config, data, model, scaler)
    identical, max_diff = compare_forecasts(pd.read_csv(run_dir / "forecast.csv"), new,
                                            tolerance)
    return ReproductionReport(run_dir, None, identical, max_diff, warnings)
