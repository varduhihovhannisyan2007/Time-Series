import pandas as pd
import pytest

from ts_forecasting.evaluation.error_analysis import analyze_errors


def make_forecast():
    dates = pd.date_range("2025-01-06", periods=14, freq="D")  # starts Monday
    return pd.DataFrame(
        {
            "date": dates,
            "actual": [50.0] * 14,
            "predicted_value": [50.0] * 14,
            "horizon_step": range(1, 15),
        }
    )


def test_worst_day_and_bias_are_found(tmp_path):
    df = make_forecast()
    df.loc[3, "predicted_value"] = 40.0  # forecast too low by 10 on step 4

    result = analyze_errors(df, tmp_path, top_n=1)

    assert result["worst_days"]["horizon_step"].iloc[0] == 4
    assert result["worst_days"]["error"].iloc[0] == 10.0
    assert result["bias"] == pytest.approx(10.0 / 14)


def test_groups_and_files_are_created(tmp_path):
    result = analyze_errors(make_forecast(), tmp_path)

    assert list(result["by_weekday"].index) == [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    assert list(result["by_horizon_week"].index) == [1, 2]

    for name in (
        "worst_days.csv",
        "error_by_weekday.csv",
        "error_by_horizon_week.csv",
        "error_analysis.png",
    ):
        assert (tmp_path / name).is_file()


def test_missing_columns_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="Missing columns"):
        analyze_errors(make_forecast().drop(columns=["actual"]), tmp_path)


def test_empty_forecast_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        analyze_errors(make_forecast().iloc[0:0], tmp_path)
