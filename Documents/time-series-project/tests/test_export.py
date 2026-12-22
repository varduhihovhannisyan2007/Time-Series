import json

import pandas as pd
import pytest
from conftest import make_series

from ts_forecasting.experiments.export import export_run, resolve_run
from ts_forecasting.experiments.runner import run_single
from ts_forecasting.prediction.upload_forecast import run_upload


@pytest.fixture
def run_dir(tmp_path, make_config):
    return run_single(make_config(horizon=30), tmp_path / "runs")  # 10 days unscored


def test_csv_export_matches_forecast(run_dir):
    path = export_run(run_dir, "csv")
    expected = pd.read_csv(run_dir / "forecast.csv")
    pd.testing.assert_frame_equal(pd.read_csv(path), expected)
    assert path.parent == run_dir / "exports"


def test_json_export_has_everything_and_valid_nulls(run_dir):
    payload = json.loads(export_run(run_dir, "json").read_text())
    assert payload["run"] == run_dir.name
    assert payload["config"]["horizon"] == 30
    assert payload["metrics"]["n_scored_days"] == 20
    assert len(payload["forecast"]) == 30
    assert payload["forecast"][-1]["actual"] is None
    assert payload["importance"][0]["feature"]


def test_xlsx_export_has_one_sheet_per_part(run_dir):
    sheets = pd.read_excel(export_run(run_dir, "xlsx"), sheet_name=None)
    assert set(sheets) == {"forecast", "metrics", "config", "importance"}
    assert len(sheets["forecast"]) == 30


def test_export_without_importance_skips_that_part(run_dir):
    (run_dir / "importance" / "feature_importance.csv").unlink()
    payload = json.loads(export_run(run_dir, "json").read_text())
    sheets = pd.read_excel(export_run(run_dir, "xlsx"), sheet_name=None)
    assert "importance" not in payload and "importance" not in sheets


def test_upload_run_can_be_exported(mini_root):
    run_dir, _, _ = run_upload(make_series(100, "2025-01-01"), "x.csv", root=mini_root)
    payload = json.loads(export_run(run_dir, "json").read_text())
    assert payload["config"]["source"] == "upload"
    assert len(payload["forecast"]) == 28


def test_repeated_exports_never_overwrite(run_dir):
    first = export_run(run_dir, "csv")
    first.write_text("precious")
    second = export_run(run_dir, "csv")
    assert first != second and first.read_text() == "precious"


def test_export_to_custom_folder(run_dir, tmp_path):
    assert export_run(run_dir, "csv", tmp_path / "x").parent == tmp_path / "x"


def test_bad_inputs_are_rejected(run_dir, tmp_path):
    with pytest.raises(ValueError, match="Unsupported format"):
        export_run(run_dir, "pdf")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="forecast.csv"):
        export_run(tmp_path / "empty")


def test_resolve_run_by_path_name_and_latest(tmp_path, make_config):
    root = tmp_path / "runs"
    first = run_single(make_config(name="one"), root)
    second = run_single(make_config(name="two"), root)
    assert resolve_run(first, root) == first
    assert resolve_run(second.name, root) == second
    assert resolve_run("latest", root) == second


def test_resolve_run_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="No finished runs"):
        resolve_run("latest", tmp_path)
    with pytest.raises(FileNotFoundError, match="not found"):
        resolve_run("nope", tmp_path)
