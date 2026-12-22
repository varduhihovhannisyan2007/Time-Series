import shutil
from pathlib import Path

import pytest
from conftest import make_series

from ts_forecasting.history.run_history import DEFAULT_DB, get_runs

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture
def app(mini_root):
    """The real app, copied into the small test project."""
    make_series(100, "2025-01-01").to_csv(
        mini_root / "data/raw/new_sample_data.csv", index=False
    )
    shutil.copy(APP, mini_root / "app.py")
    return AppTest.from_file(str(mini_root / "app.py"), default_timeout=60).run()


def test_app_starts_without_errors(app):
    assert not app.exception
    assert [i.value for i in app.info] == ["No runs saved yet."]


def test_forecast_on_a_sample_file_shows_metrics_and_history(app, mini_root):
    app.number_input[0].set_value(14)
    app.button[0].click().run()

    assert not app.exception and not app.error
    assert "Forecast saved" in app.success[0].value
    assert [m.label for m in app.metric] == ["MAE", "RMSE", "MAPE (%)"]
    assert len(get_runs(mini_root / DEFAULT_DB)) == 1
    assert len(app.dataframe[-1].value) == 1  # the history table


def test_features_model_disables_window_size(app):
    app.selectbox[1].set_value("features").run()
    assert app.number_input[1].disabled


def test_uploaded_file_is_forecast(app, mini_root):
    app.radio[0].set_value("Upload CSV").run()
    csv = (mini_root / "data/raw/new_sample_data.csv").read_bytes()
    app.get("file_uploader")[0].upload("mine.csv", csv, "text/csv")
    app.run()
    app.button[0].click().run()
    assert "Forecast saved" in app.success[0].value
    assert get_runs(mini_root / DEFAULT_DB)[0]["dataset_name"] == "mine.csv"


@pytest.mark.parametrize("content, message", [
    (None, "Choose or upload"),
    (b"date,value\n2025-01-01,1\n", "missing required columns"),
    (b"", "No columns to parse"),
])
def test_bad_uploads_show_an_error_and_save_nothing(app, mini_root, content, message):
    app.radio[0].set_value("Upload CSV").run()
    if content is not None:
        app.get("file_uploader")[0].upload("bad.csv", content, "text/csv")
        app.run()
    app.button[0].click().run()
    assert message in app.error[0].value
    assert not app.success
    assert get_runs(mini_root / DEFAULT_DB) == []


def _make_two_runs(mini_root):
    from ts_forecasting.prediction.upload_forecast import read_upload, run_upload

    path = mini_root / "data/raw/new_sample_data.csv"
    for approach in ("windowed", "features"):
        run_upload(read_upload(path), "new_sample_data.csv", approach, 14,
                   root=mini_root)


def test_compare_section_needs_two_runs(app):
    assert not app.multiselect


def test_compare_section_overlays_selected_runs(app, mini_root):
    _make_two_runs(mini_root)
    app.run()

    assert len(app.multiselect) == 1
    run_ids = [r["run_id"] for r in get_runs(mini_root / DEFAULT_DB)]
    app.multiselect[0].set_value(run_ids).run()

    assert not app.exception and not app.warning
    assert len(app.dataframe) == 2  # history table and metrics of the compared runs


def test_compare_section_reports_errors_of_experiment_runs(app, mini_root, make_config):
    from ts_forecasting.experiments.runner import run_single

    db = mini_root / DEFAULT_DB
    for approach in ("features", "windowed"):
        run_single(make_config(name=approach, approach=approach, horizon=20),
                   mini_root / "artifacts/runs", db)
    app.run()
    run_ids = [r["run_id"] for r in get_runs(db)]
    app.multiselect[0].set_value(run_ids).run()

    assert not app.exception and not app.warning
    captions = [c.value for c in app.caption]
    assert sum("days have an unexpected error" in c for c in captions) == 2
