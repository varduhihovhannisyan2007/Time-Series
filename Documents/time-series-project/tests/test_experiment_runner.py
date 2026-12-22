import json

import numpy as np
import pandas as pd
import pytest

from ts_forecasting.experiments.config import RunConfig, load_run_config
from ts_forecasting.experiments.runner import run_all, run_single

SMALL_RF = {"n_estimators": 10, "max_depth": 3, "random_state": 0}


@pytest.fixture
def data_files(tmp_path):
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=120, freq="D")
    values = 50 + 0.1 * np.arange(120) + 5 * np.sin(np.arange(120) * 2 * np.pi / 7)
    values = values + rng.normal(0, 0.5, 120)

    full = pd.DataFrame({"date": dates, "value": values})
    train_path = tmp_path / "train.csv"
    val_path = tmp_path / "val.csv"
    full.iloc[:100].to_csv(train_path, index=False)
    full.iloc[100:].to_csv(val_path, index=False)

    return str(train_path), str(val_path)


def make_config(data_files, **changes):
    train_path, val_path = data_files
    values = {
        "name": "test",
        "horizon": 20,
        "window_size": 14,
        "params": dict(SMALL_RF),
        "train_path": train_path,
        "val_path": val_path,
    }
    values.update(changes)
    return RunConfig(**values)


@pytest.mark.parametrize("approach", ["features", "windowed"])
def test_run_single_saves_all_outputs(tmp_path, data_files, approach):
    config = make_config(data_files, approach=approach)

    run_dir = run_single(config, tmp_path / "runs")

    for name in ("forecast.csv", "metrics.json", "config.yaml"):
        assert (run_dir / name).is_file()
    assert (run_dir / "error_analysis" / "worst_days.csv").is_file()

    forecast = pd.read_csv(run_dir / "forecast.csv")
    assert len(forecast) == 20
    assert forecast["horizon_step"].tolist() == list(range(1, 21))

    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["n_scored_days"] == 20
    assert metrics["MAE"] > 0


def test_gradient_boosting_run(tmp_path, data_files):
    config = make_config(
        data_files,
        approach="windowed",
        model="gradient_boosting",
        params={"n_estimators": 10, "random_state": 0},
    )

    assert (run_single(config, tmp_path / "runs") / "metrics.json").is_file()


def test_two_identical_runs_never_overwrite_each_other(tmp_path, data_files):
    config = make_config(data_files)

    first = run_single(config, tmp_path / "runs")
    second = run_single(config, tmp_path / "runs")

    assert first != second
    assert first.is_dir() and second.is_dir()


def test_saved_config_reproduces_the_same_forecast(tmp_path, data_files):
    config = make_config(data_files, approach="windowed")

    first = run_single(config, tmp_path / "runs")
    saved = load_run_config(first / "config.yaml")
    second = run_single(saved, tmp_path / "runs")

    pd.testing.assert_frame_equal(
        pd.read_csv(first / "forecast.csv"),
        pd.read_csv(second / "forecast.csv"),
    )


def test_horizon_longer_than_known_actuals_scores_only_known_days(
    tmp_path, data_files
):
    config = make_config(data_files, horizon=30)  # only 20 actual days exist

    run_dir = run_single(config, tmp_path / "runs")

    forecast = pd.read_csv(run_dir / "forecast.csv")
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert len(forecast) == 30
    assert forecast["actual"].isna().sum() == 10
    assert metrics["n_scored_days"] == 20


def test_run_without_any_actuals_has_no_error_metrics(tmp_path, data_files):
    train_path, val_path = data_files
    # validation file that starts far after the forecast period
    far = pd.DataFrame({"date": ["2030-01-01"], "value": [1.0]})
    far_path = tmp_path / "far.csv"
    far.to_csv(far_path, index=False)

    config = make_config(data_files, val_path=str(far_path))
    run_dir = run_single(config, tmp_path / "runs")

    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert "MAE" not in metrics
    assert not (run_dir / "error_analysis").exists()


def test_invalid_config_is_rejected_before_running(tmp_path, data_files):
    with pytest.raises(ValueError):
        run_single(make_config(data_files, horizon=0), tmp_path / "runs")


def test_run_all_returns_summary_sorted_by_mae(tmp_path, data_files):
    configs = [
        make_config(data_files, name="features_run", approach="features"),
        make_config(data_files, name="windowed_run", approach="windowed"),
    ]

    summary = run_all(configs, tmp_path / "runs")

    assert set(summary["name"]) == {"features_run", "windowed_run"}
    assert summary["MAE"].is_monotonic_increasing
    assert len(list((tmp_path / "runs").iterdir())) == 2


@pytest.mark.parametrize("approach", ["features", "windowed"])
def test_run_saves_importance_and_environment(tmp_path, data_files, approach):
    run_dir = run_single(make_config(data_files, approach=approach), tmp_path / "r")
    importance = pd.read_csv(run_dir / "importance" / "feature_importance.csv")
    assert (run_dir / "importance" / "feature_importance.png").is_file()
    assert (run_dir / "environment.json").is_file()
    assert len(importance) == (8 if approach == "features" else 14)


def test_runs_with_the_same_folder_name_do_not_collide(
    tmp_path, data_files, monkeypatch
):
    from datetime import datetime

    class FrozenClock:
        @staticmethod
        def now():
            return datetime(2030, 1, 1, 12, 0, 0, 1)

    monkeypatch.setattr("ts_forecasting.experiments.runner.datetime", FrozenClock)
    config = make_config(data_files)
    first = run_single(config, tmp_path / "runs")
    second = run_single(config, tmp_path / "runs")
    assert second.name == first.name + "_2"
    assert (first / "forecast.csv").is_file() and (second / "forecast.csv").is_file()


def test_runs_are_recorded_in_history_only_when_asked(tmp_path, data_files):
    from ts_forecasting.history.run_history import get_runs

    db = tmp_path / "history.db"
    config = make_config(data_files)

    run_single(config, tmp_path / "runs")
    assert get_runs(db) == []

    run_dir = run_single(config, tmp_path / "runs", history_db=db)
    run_all([config], tmp_path / "runs", history_db=db)

    runs = get_runs(db)
    assert len(runs) == 2
    assert any(r["run_id"] == run_dir.name for r in runs)
    first = next(r for r in runs if r["run_id"] == run_dir.name)
    assert first["configuration"]["source"] == "experiment"
    assert first["metrics"]["MAE"] > 0
