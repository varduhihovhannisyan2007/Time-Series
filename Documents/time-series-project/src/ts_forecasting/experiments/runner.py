from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ts_forecasting.data.loader import load_dataset
from ts_forecasting.data.validation import validate_time_series
from ts_forecasting.evaluation.error_analysis import analyze_errors
from ts_forecasting.evaluation.importance import analyze_importance
from ts_forecasting.evaluation.metrics import calculate_all_metrics
from ts_forecasting.experiments.config import RunConfig
from ts_forecasting.experiments.provenance import collect_environment
from ts_forecasting.history.run_history import save_run
from ts_forecasting.models.sklearn_models import (
    create_gradient_boosting,
    create_random_forest,
)
from ts_forecasting.prediction.predictor import (
    predict_feature_based,
    predict_future,
)
from ts_forecasting.preprocessing.pipeline import (
    create_sliding_windows,
    fit_feature_scaler,
    prepare_training_data,
)
from ts_forecasting.utils.paths import create_unique_dir
from ts_forecasting.utils.reproducibility import set_global_seed

DEFAULT_OUT_ROOT = "artifacts/runs"


def build_model(config: RunConfig):
    factory = {
        "random_forest": create_random_forest,
        "gradient_boosting": create_gradient_boosting,
    }[config.model]
    return factory(**config.params)


def fit_model(config: RunConfig, train: pd.DataFrame):
    """Train the configured model; returns (model, scaler, X_train, y_train)."""
    if config.approach == "features":
        X_train, y_train = prepare_training_data(train)
        return build_model(config).fit(X_train, y_train), None, X_train, y_train

    X_raw, y_train = create_sliding_windows(
        train["value"], window_size=config.window_size
    )
    scaler, X_train = fit_feature_scaler(X_raw)
    return build_model(config).fit(X_train, y_train), scaler, X_train, y_train


def forecast_with(config: RunConfig, train: pd.DataFrame, model, scaler):
    """Forecast `config.horizon` days after the last date of `train`."""
    if config.approach == "features":
        future_dates = pd.date_range(
            start=train["date"].iloc[-1] + pd.Timedelta(days=1),
            periods=config.horizon,
            freq="D",
        )
        return predict_feature_based(model, train, future_dates)
    return predict_future(
        model, scaler, train, horizon=config.horizon, window_size=config.window_size
    )


def make_forecast(config: RunConfig, train: pd.DataFrame) -> pd.DataFrame:
    """Train on `train` and forecast `config.horizon` days after its last date."""
    model, scaler, _, _ = fit_model(config, train)
    return forecast_with(config, train, model, scaler)


def run_single(
    config: RunConfig,
    out_root: str | Path = DEFAULT_OUT_ROOT,
    history_db: str | Path | None = None,
) -> Path:
    """Run one configuration and save everything in its own new folder.

    If `history_db` is given, the run is also recorded in the history database.
    """
    config.validate()
    set_global_seed(config.seed)

    train = load_dataset(config.train_path)
    validate_time_series(train)
    val = load_dataset(config.val_path)

    model, scaler, X_train, y_train = fit_model(config, train)
    forecast = forecast_with(config, train, model, scaler)
    forecast["horizon_step"] = np.arange(1, len(forecast) + 1)

    actual = val.set_index("date")["value"]
    forecast["actual"] = forecast["date"].map(actual)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = create_unique_dir(
        out_root, f"{stamp}_{config.name}_{config.config_hash()}"
    )

    known = forecast.dropna(subset=["actual"])
    metrics = {"n_scored_days": int(len(known)), "horizon": config.horizon}
    if len(known):
        metrics.update(
            calculate_all_metrics(known["actual"], known["predicted_value"])
        )
        analyze_errors(known, run_dir / "error_analysis")

    forecast.to_csv(run_dir / "forecast.csv", index=False)
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, default=float), encoding="utf-8"
    )
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(asdict(config), sort_keys=False), encoding="utf-8"
    )
    (run_dir / "environment.json").write_text(
        json.dumps(collect_environment(config, model), indent=2), encoding="utf-8"
    )
    analyze_importance(model, X_train, y_train, run_dir / "importance", config.seed)

    if history_db is not None:
        save_run(
            history_db,
            run_id=run_dir.name,
            dataset_name=Path(config.train_path).name,
            model_name=f"{config.model} ({config.approach})",
            configuration={"source": "experiment", **asdict(config)},
            metrics=metrics,
            result_path=run_dir,
        )

    return run_dir


def run_all(
    configs: list[RunConfig],
    out_root: str | Path = DEFAULT_OUT_ROOT,
    history_db: str | Path | None = None,
) -> pd.DataFrame:
    """Run every configuration and return one summary table, best MAE first."""
    rows = []

    columns = ("MAE", "RMSE", "MAPE (%)", "n_scored_days")

    for config in configs:
        run_dir = run_single(config, out_root, history_db)
        window = config.window_size if config.approach == "windowed" else None
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        rows.append(
            {
                "run": run_dir.name,
                "name": config.name,
                "approach": config.approach,
                "model": config.model,
                "horizon": config.horizon,
                "window_size": window,
                **{k: metrics.get(k) for k in columns},
            }
        )

    summary = pd.DataFrame(rows).sort_values("MAE", na_position="last")
    return summary.reset_index(drop=True)
