import json
from pathlib import Path

import pandas as pd
import pytest

from ts_forecasting.experiments.provenance import file_sha256
from ts_forecasting.experiments.reproduce import compare_forecasts, reproduce_run
from ts_forecasting.experiments.runner import make_forecast, run_single

GB = {"n_estimators": 10, "random_state": 0}


@pytest.mark.parametrize("overrides", [
    {"approach": "features"},
    {"approach": "windowed"},
    {"approach": "windowed", "model": "gradient_boosting", "params": GB},
])
def test_run_is_reproduced_from_saved_config(tmp_path, make_config, overrides):
    original = run_single(make_config(**overrides), tmp_path / "runs")
    report = reproduce_run(original)
    assert report.identical
    assert report.max_abs_diff < 1e-10
    assert report.warnings == []
    assert report.new_dir != original and report.new_dir.parent == original.parent


def test_reproduction_never_modifies_original_and_can_use_other_root(
    tmp_path, make_config
):
    original = run_single(make_config(), tmp_path / "runs")
    before = (original / "forecast.csv").read_bytes()
    report = reproduce_run(original, out_root=tmp_path / "check")
    assert (original / "forecast.csv").read_bytes() == before
    assert report.new_dir.parent == tmp_path / "check"


def test_changed_data_is_reported_and_detected(tmp_path, make_config, data_files):
    original = run_single(make_config(), tmp_path / "runs")
    data = pd.read_csv(data_files[0])
    data.loc[data.index[-1], "value"] += 25
    data.to_csv(data_files[0], index=False)

    report = reproduce_run(original)

    assert not report.identical and report.max_abs_diff > 0
    assert any("train data file changed" in w for w in report.warnings)


def test_missing_data_file_fails_clearly(tmp_path, make_config, data_files):
    original = run_single(make_config(), tmp_path / "runs")
    Path(data_files[1]).unlink()
    with pytest.raises(FileNotFoundError):
        reproduce_run(original)


def test_library_change_and_missing_environment_file(tmp_path, make_config):
    original = run_single(make_config(), tmp_path / "runs")
    env_path = original / "environment.json"
    env = json.loads(env_path.read_text())
    env["libraries"]["scikit-learn"] = "0.0.1"
    env_path.write_text(json.dumps(env))
    assert any("scikit-learn version changed" in w
               for w in reproduce_run(original).warnings)

    env_path.unlink()
    report = reproduce_run(original)
    assert report.identical
    assert any("No environment.json" in w for w in report.warnings)


def test_compare_forecasts_detects_different_dates():
    a = pd.DataFrame({"date": ["2024-01-01"], "predicted_value": [1.0]})
    b = pd.DataFrame({"date": ["2024-01-02"], "predicted_value": [1.0]})
    assert compare_forecasts(a, b) == (False, float("inf"))
    assert compare_forecasts(a, a) == (True, 0.0)


def test_environment_file_records_data_and_resolved_params(tmp_path, make_config):
    config = make_config()
    run_dir = run_single(config, tmp_path / "r")
    env = json.loads((run_dir / "environment.json").read_text())
    assert env["data_sha256"]["train"] == file_sha256(config.train_path)
    assert env["model_params"]["n_estimators"] == 10
    assert "min_samples_split" in env["model_params"]  # default, not in the config
    assert {"numpy", "pandas", "scikit-learn"} <= set(env["libraries"])


def test_make_forecast_matches_saved_forecast(tmp_path, make_config):
    config = make_config(approach="features")
    run_dir = run_single(config, tmp_path / "runs")
    train = pd.read_csv(config.train_path, parse_dates=["date"])
    saved = pd.read_csv(run_dir / "forecast.csv")
    assert make_forecast(config, train)["predicted_value"].tolist() == pytest.approx(
        saved["predicted_value"].tolist()
    )
