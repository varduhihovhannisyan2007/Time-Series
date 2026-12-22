import numpy as np
import pandas as pd
import pytest

from ts_forecasting.evaluation.anomaly import detect_error_anomalies
from ts_forecasting.visualization.comparison import (
    load_run_forecast,
    plot_error_anomalies,
    plot_forecast_comparison,
)


def frame(offset=0.0, actual=False, days=10):
    data = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=days, freq="D"),
        "predicted_value": np.arange(days) + offset,
    })
    if actual:
        data["actual"] = np.arange(days) + 1.0
    return data


def test_load_forecast_from_a_run_folder_and_from_a_file(tmp_path):
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    frame().to_csv(run / "forecast.csv", index=False)

    from_folder = load_run_forecast("runs/r1", tmp_path)
    from_file = load_run_forecast(run / "forecast.csv", tmp_path)

    assert len(from_folder) == 10
    pd.testing.assert_frame_equal(from_folder, from_file)
    assert pd.api.types.is_datetime64_any_dtype(from_folder["date"])


def test_load_forecast_reports_missing_and_wrong_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        load_run_forecast("nothing/here.csv", tmp_path)

    pd.DataFrame({"date": ["2025-01-01"], "x": [1]}).to_csv(
        tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="predicted_value"):
        load_run_forecast("bad.csv", tmp_path)


def test_comparison_plot_has_one_line_per_forecast():
    figure = plot_forecast_comparison({"a": frame(), "b": frame(1.0)})

    axes = figure.axes[0]
    assert [t.get_text() for t in axes.get_legend().get_texts()] == ["a", "b"]
    assert len(axes.lines) == 2


def test_comparison_plot_adds_the_actual_values_once():
    figure = plot_forecast_comparison(
        {"a": frame(actual=True), "b": frame(1.0, actual=True)})

    labels = [t.get_text() for t in figure.axes[0].get_legend().get_texts()]
    assert labels == ["a", "b", "Actual"]


def test_comparison_plot_skips_actual_without_scored_days():
    data = frame(actual=True)
    data["actual"] = np.nan

    figure = plot_forecast_comparison({"a": data, "b": frame()})

    assert len(figure.axes[0].lines) == 2


def test_comparison_needs_two_forecasts():
    with pytest.raises(ValueError, match="at least two"):
        plot_forecast_comparison({"a": frame()})


def test_anomaly_plot_marks_flagged_days():
    errors = [0.5, -0.4, 0.3, -0.6, 0.2, 0.4, -0.3, 30.0]
    data = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=8, freq="D"),
        "predicted_value": 50.0,
        "actual": 50.0 + np.array(errors),
    })
    flagged = detect_error_anomalies(data)

    figure = plot_error_anomalies(flagged, "model")

    points = figure.axes[0].collections[0].get_offsets()
    assert len(points) == 1
    assert figure.axes[0].get_title() == "model"


def test_anomaly_plot_without_flags_has_no_legend():
    data = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=8, freq="D"),
        "predicted_value": 50.0,
        "actual": 50.0 + np.array([0.5, -0.4, 0.3, -0.6, 0.2, 0.4, -0.3, 0.1]),
    })

    figure = plot_error_anomalies(detect_error_anomalies(data))

    assert figure.axes[0].get_legend() is None
