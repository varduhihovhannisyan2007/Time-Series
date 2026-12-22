import json

import pandas as pd
import pytest
from conftest import make_series

from ts_forecasting.experiments.config import RunConfig
from ts_forecasting.history.run_history import DEFAULT_DB, get_runs
from ts_forecasting.prediction.upload_forecast import (
    backtest_metrics,
    load_model,
    read_upload,
    reproduce_upload_run,
    run_upload,
)


def csv(tmp_path, frame, name="in.csv"):
    path = tmp_path / name
    frame.to_csv(path, index=False)
    return path


def test_read_upload_sorts_rows(tmp_path):
    shuffled = make_series(40).sample(frac=1, random_state=0)
    data = read_upload(csv(tmp_path, shuffled))
    assert data["date"].is_monotonic_increasing and len(data) == 40


@pytest.mark.parametrize("change, message", [
    (lambda d: d.drop(columns=["feature_1", "feature_2"]), "missing required columns"),
    (lambda d: d.assign(value=d["value"].where(d.index != 3)), "invalid or missing"),
    (lambda d: d.drop(index=5), "Unexpected time intervals"),
    (lambda d: pd.concat([d, d.head(2)]), "Duplicate dates"),
])
def test_read_upload_rejects_bad_files(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        read_upload(csv(tmp_path, change(make_series(40))))


def test_load_model_uses_saved_models_when_possible(mini_root):
    for approach in ("windowed", "features"):
        config = RunConfig(name="u", approach=approach, window_size=28)
        model, scaler, source = load_model(config, mini_root)
        assert source["model_sha256"] and (scaler is None) == (approach == "features")


def test_load_model_trains_when_window_size_is_not_the_saved_one(mini_root):
    config = RunConfig(name="u", approach="windowed", window_size=14)
    model, scaler, source = load_model(config, mini_root)
    assert model.n_features_in_ == 14 and scaler is not None
    assert source["trained_on"] and "model_sha256" not in source


def test_backtest_scores_the_last_days_only(mini_root):
    config = RunConfig(name="u", horizon=14)
    model, scaler, _ = load_model(config, mini_root)
    metrics = backtest_metrics(config, model, scaler, make_series(100, "2025-01-01"))
    assert metrics["n_scored_days"] == 14 and metrics["MAE"] > 0


def test_backtest_needs_enough_data(mini_root):
    config = RunConfig(name="u", horizon=14)
    model, scaler, _ = load_model(config, mini_root)
    assert backtest_metrics(config, model, scaler, make_series(33, "2025-01-01")) == {}


@pytest.mark.parametrize("approach, window", [("windowed", 28), ("features", 28),
                                              ("windowed", 14)])
def test_run_upload_saves_files_and_history(mini_root, approach, window):
    data = make_series(100, "2025-01-01")
    run_dir, forecast, metrics = run_upload(
        data, "mine.csv", approach, 14, window, root=mini_root
    )

    for name in ("input.csv", "forecast.csv", "metrics.json", "config.json"):
        assert (run_dir / name).is_file()
    assert len(forecast) == 14 and metrics["n_scored_days"] == 14
    saved = json.loads((run_dir / "config.json").read_text())
    assert saved["dataset_name"] == "mine.csv" and saved["input_sha256"]

    (row,) = get_runs(mini_root / DEFAULT_DB)
    assert row["run_id"] == run_dir.name and row["metrics"]["MAE"] > 0
    assert row["configuration"]["source"] == "upload"
    assert "\\" not in row["result_path"]


def test_run_without_backtest_has_empty_metrics_and_history_can_be_off(mini_root):
    _, _, metrics = run_upload(make_series(33), "s.csv", horizon=7, root=mini_root,
                               record_history=False)
    assert metrics == {}
    assert not (mini_root / DEFAULT_DB).exists()


def test_two_uploads_get_separate_folders(mini_root):
    data = make_series(60)
    a, _, _ = run_upload(data, "s.csv", root=mini_root)
    b, _, _ = run_upload(data, "s.csv", root=mini_root)
    assert a != b and a.is_dir() and b.is_dir()


def test_too_short_data_and_bad_settings_are_rejected(mini_root):
    with pytest.raises(ValueError, match="28 historical"):
        run_upload(make_series(10), "s.csv", root=mini_root)
    with pytest.raises(ValueError, match="horizon"):
        run_upload(make_series(60), "s.csv", horizon=0, root=mini_root)


@pytest.mark.parametrize("approach, window", [("windowed", 28), ("features", 28),
                                              ("windowed", 14)])
def test_upload_run_is_reproducible(mini_root, approach, window):
    run_dir, _, _ = run_upload(make_series(100), "s.csv", approach, 14, window,
                               root=mini_root)
    report = reproduce_upload_run(run_dir, mini_root)
    assert report.identical and report.max_abs_diff < 1e-9
    assert report.warnings == []


def test_reproduction_reports_changed_input_model_and_libraries(mini_root):
    run_dir, _, _ = run_upload(make_series(100), "s.csv", root=mini_root)

    input_path = run_dir / "input.csv"
    input_path.write_text(input_path.read_text() + "\n")
    config_path = run_dir / "config.json"
    saved = json.loads(config_path.read_text())
    saved["libraries"]["numpy"] = "0.0.1"
    saved["model_sha256"] = "0" * 64
    config_path.write_text(json.dumps(saved))

    warnings = " ".join(reproduce_upload_run(run_dir, mini_root).warnings)
    assert "input.csv changed" in warnings
    assert "numpy version changed" in warnings
    assert "model_sha256 differs" in warnings


def test_reproduction_reports_changed_reference_data(mini_root):
    run_dir, _, _ = run_upload(make_series(100), "s.csv", window_size=14,
                               root=mini_root)
    reference = mini_root / "data/raw/dataset_E_train.csv"
    reference.write_text(reference.read_text() + "\n")
    report = reproduce_upload_run(run_dir, mini_root)
    assert any("trained_on_sha256 differs" in w for w in report.warnings)
