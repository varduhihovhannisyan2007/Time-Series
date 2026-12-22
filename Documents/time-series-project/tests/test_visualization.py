from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from ts_forecasting.visualization.plots import (
    plot_actual_vs_predicted,
    plot_feature_importance,
    plot_model_comparison,
    plot_multiple_model_residuals,
    plot_residual_analysis,
    plot_residual_autocorrelation,
)


@pytest.fixture
def sample_actual_data():
    return pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=4, freq="D"),
        "value": [100, 110, 105, 120],
    })


@pytest.fixture
def sample_predictions():
    return pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=4, freq="D"),
        "predicted_value": [98, 108, 107, 118],
    })


def test_plot_actual_vs_predicted_creates_file(
    sample_actual_data, sample_predictions, tmp_path
):
    save_path = tmp_path / "figures" / "actual_vs_predicted.png"

    plot_actual_vs_predicted(
        sample_actual_data,
        sample_predictions,
        save_path,
    )

    assert save_path.exists()
    assert save_path.stat().st_size > 0


def test_plot_actual_vs_predicted_raises_error_for_no_matching_dates(
    sample_actual_data, tmp_path
):
    predictions = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=4, freq="D"),
        "predicted_value": [98, 108, 107, 118],
    })

    save_path = tmp_path / "actual_vs_predicted.png"

    with pytest.raises(ValueError, match="No matching dates found"):
        plot_actual_vs_predicted(
            sample_actual_data,
            predictions,
            save_path,
        )


def test_plot_residual_analysis_creates_file(
    sample_actual_data, sample_predictions, tmp_path
):
    save_path = tmp_path / "figures" / "residual_analysis.png"

    plot_residual_analysis(
        sample_actual_data,
        sample_predictions,
        save_path,
    )

    assert save_path.exists()
    assert save_path.stat().st_size > 0


def test_plot_residual_analysis_raises_error_for_no_matching_dates(
    sample_actual_data, tmp_path
):
    predictions = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=4, freq="D"),
        "predicted_value": [98, 108, 107, 118],
    })

    save_path = tmp_path / "residual_analysis.png"

    with pytest.raises(ValueError, match="No matching dates found"):
        plot_residual_analysis(
            sample_actual_data,
            predictions,
            save_path,
        )


def test_plot_feature_importance_creates_file(tmp_path):
    model = SimpleNamespace(
        feature_importances_=[0.7, 0.2, 0.1]
    )
    feature_names = ["lag_1", "lag_7", "lag_28"]
    save_path = tmp_path / "figures" / "feature_importance.png"

    plot_feature_importance(
        model,
        feature_names,
        save_path,
    )

    assert save_path.exists()
    assert save_path.stat().st_size > 0



@pytest.fixture
def multiple_model_predictions():
    dates = pd.date_range("2025-01-01", periods=20, freq="D")

    return pd.DataFrame({
        "date": dates,
        "Feature-based Random Forest": range(100, 120),
        "Old Windowed Random Forest": range(99, 119),
        "Tuned Windowed Random Forest": range(101, 121),
    })


@pytest.fixture
def multiple_model_actual_data():
    return pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=20, freq="D"),
        "value": range(102, 122),
    })


def test_plot_model_comparison_creates_file(
    multiple_model_actual_data,
    multiple_model_predictions,
    tmp_path,
):
    save_path = tmp_path / "figures" / "model_comparison.png"

    plot_model_comparison(
        multiple_model_actual_data,
        multiple_model_predictions,
        save_path,
    )

    assert save_path.exists()
    assert save_path.stat().st_size > 0


def test_plot_model_comparison_raises_error_for_missing_column(
    multiple_model_actual_data,
    multiple_model_predictions,
    tmp_path,
):
    predictions = multiple_model_predictions.drop(
        columns=["Feature-based Random Forest"]
    )

    with pytest.raises(
        ValueError,
        match="Missing prediction column",
    ):
        plot_model_comparison(
            multiple_model_actual_data,
            predictions,
            tmp_path / "comparison.png",
        )


def test_plot_multiple_model_residuals_creates_file(
    multiple_model_actual_data,
    multiple_model_predictions,
    tmp_path,
):
    save_path = tmp_path / "figures" / "multiple_residuals.png"

    plot_multiple_model_residuals(
        multiple_model_actual_data,
        multiple_model_predictions,
        save_path,
    )

    assert save_path.exists()
    assert save_path.stat().st_size > 0


def test_plot_residual_autocorrelation_creates_file(
    multiple_model_actual_data,
    multiple_model_predictions,
    tmp_path,
):
    save_path = tmp_path / "figures" / "autocorrelation.png"

    plot_residual_autocorrelation(
        multiple_model_actual_data,
        multiple_model_predictions,
        save_path,
    )

    assert save_path.exists()
    assert save_path.stat().st_size > 0


def test_plot_residual_autocorrelation_raises_error_for_missing_column(
    multiple_model_actual_data,
    multiple_model_predictions,
    tmp_path,
):
    predictions = multiple_model_predictions.drop(
        columns=["Old Windowed Random Forest"]
    )

    with pytest.raises(
        ValueError,
        match="Missing prediction column",
    ):
        plot_residual_autocorrelation(
            multiple_model_actual_data,
            predictions,
            tmp_path / "autocorrelation.png",
        )

def test_plot_model_comparison_raises_error_for_no_matching_dates(
    multiple_model_actual_data,
    multiple_model_predictions,
    tmp_path,
):
    predictions = multiple_model_predictions.copy()
    predictions["date"] = pd.date_range(
        "2026-01-01", periods=20, freq="D"
    )

    with pytest.raises(ValueError, match="No matching dates found"):
        plot_model_comparison(
            multiple_model_actual_data,
            predictions,
            tmp_path / "comparison.png",
        )


def test_plot_multiple_model_residuals_raises_error_for_no_matching_dates(
    multiple_model_actual_data,
    multiple_model_predictions,
    tmp_path,
):
    predictions = multiple_model_predictions.copy()
    predictions["date"] = pd.date_range(
        "2026-01-01", periods=20, freq="D"
    )

    with pytest.raises(ValueError, match="No matching dates found"):
        plot_multiple_model_residuals(
            multiple_model_actual_data,
            predictions,
            tmp_path / "residuals.png",
        )


def test_plot_multiple_model_residuals_raises_error_for_missing_column(
    multiple_model_actual_data,
    multiple_model_predictions,
    tmp_path,
):
    predictions = multiple_model_predictions.drop(
        columns=["Feature-based Random Forest"]
    )

    with pytest.raises(
        ValueError,
        match="Missing prediction column: Feature-based Random Forest",
    ):
        plot_multiple_model_residuals(
            multiple_model_actual_data,
            predictions,
            tmp_path / "residuals.png",
        )


def test_plot_residual_autocorrelation_raises_error_for_no_matching_dates(
    multiple_model_actual_data,
    multiple_model_predictions,
    tmp_path,
):
    predictions = multiple_model_predictions.copy()
    predictions["date"] = pd.date_range(
        "2026-01-01", periods=20, freq="D"
    )

    with pytest.raises(ValueError, match="No matching dates found"):
        plot_residual_autocorrelation(
            multiple_model_actual_data,
            predictions,
            tmp_path / "autocorrelation.png",
        )
