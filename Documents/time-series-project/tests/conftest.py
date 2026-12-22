import shutil

import joblib
import numpy as np
import pandas as pd
import pytest

from ts_forecasting.experiments.config import RunConfig
from ts_forecasting.experiments.runner import fit_model
from ts_forecasting.prediction.upload_forecast import REFERENCE_TRAIN, SAVED_MODELS

SMALL_RF = {"n_estimators": 10, "max_depth": 3, "random_state": 0}


def make_series(days, start="2024-01-01", seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    return pd.DataFrame({
        "date": pd.date_range(start, periods=days, freq="D"),
        "value": 50 + 0.1 * t + 5 * np.sin(t * 2 * np.pi / 7)
        + rng.normal(0, 0.5, days),
        "feature_1": rng.uniform(0, 1, days),
        "feature_2": rng.normal(0, 1, days),
    })


@pytest.fixture
def data_files(tmp_path):
    """Train (100 days) and validation (20 days) CSV files."""
    full = make_series(120)
    train_path, val_path = tmp_path / "train.csv", tmp_path / "val.csv"
    full.iloc[:100].to_csv(train_path, index=False)
    full.iloc[100:].to_csv(val_path, index=False)
    return str(train_path), str(val_path)


@pytest.fixture
def make_config(data_files):
    def _make(**changes):
        values = {"name": "test", "horizon": 20, "window_size": 14,
                  "params": dict(SMALL_RF), "train_path": data_files[0],
                  "val_path": data_files[1]}
        return RunConfig(**{**values, **changes})
    return _make


@pytest.fixture
def mini_root(tmp_path, data_files):
    """A tiny project folder with saved models and reference data."""
    root = tmp_path / "project"
    (root / "data/raw").mkdir(parents=True)
    shutil.copy(data_files[0], root / REFERENCE_TRAIN)
    models = root / "artifacts/models"
    models.mkdir(parents=True)
    train = pd.read_csv(data_files[0], parse_dates=["date"])
    for approach, (model_file, scaler_file) in SAVED_MODELS.items():
        config = RunConfig(name="m", approach=approach, window_size=28,
                           params=dict(SMALL_RF))
        model, scaler, _, _ = fit_model(config, train)
        joblib.dump(model, models / model_file)
        if scaler_file:
            joblib.dump(scaler, models / scaler_file)
    return root
