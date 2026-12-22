
import numpy as np
import pandas as pd
import pytest

from ts_forecasting.prediction.predictor import (
    predict_feature_based,
    predict_future,
)


class MockModel:
    """Returns lag_1 + 1 to test recursive forecasting."""

    def predict(self, X):
        return X["lag_1"].to_numpy() + 1


class InvalidPredictionModel:
    """Returns an invalid prediction."""

    def predict(self, X):
        return np.array([np.nan])


@pytest.fixture
def historical_data():
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=28, freq="D"),
            "value": np.arange(1, 29, dtype=float),
        }
    )


def test_predict_feature_based_updates_lag_1_recursively(historical_data):
    future_dates = pd.date_range("2024-01-29", periods=3, freq="D")

    predictions = predict_feature_based(
        model=MockModel(),
        historical_data=historical_data,
        future_dates=future_dates,
    )

    assert predictions["predicted_value"].tolist() == [29.0, 30.0, 31.0]


def test_predict_feature_based_returns_correct_dates(historical_data):
    future_dates = pd.date_range("2024-01-29", periods=3, freq="D")

    predictions = predict_feature_based(
        MockModel(),
        historical_data,
        future_dates,
    )

    assert predictions["date"].tolist() == future_dates.tolist()


def test_predict_feature_based_does_not_modify_historical_data(historical_data):
    original_data = historical_data.copy()
    future_dates = pd.date_range("2024-01-29", periods=2, freq="D")

    predict_feature_based(MockModel(), historical_data, future_dates)

    pd.testing.assert_frame_equal(historical_data, original_data)


def test_predict_feature_based_rejects_missing_columns():
    data = pd.DataFrame({"date": ["2024-01-01"], "amount": [10]})

    with pytest.raises(ValueError, match="date.*value"):
        predict_feature_based(
            MockModel(),
            data,
            pd.date_range("2024-01-02", periods=1),
        )


def test_predict_feature_based_rejects_empty_data():
    data = pd.DataFrame(columns=["date", "value"])

    with pytest.raises(ValueError, match="cannot be empty"):
        predict_feature_based(
            MockModel(),
            data,
            pd.date_range("2024-01-02", periods=1),
        )


def test_predict_feature_based_rejects_insufficient_history():
    data = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=27, freq="D"),
            "value": range(1, 28),
        }
    )

    with pytest.raises(ValueError, match="At least 28"):
        predict_feature_based(
            MockModel(),
            data,
            pd.date_range("2024-01-28", periods=1),
        )


def test_predict_feature_based_rejects_duplicate_dates(historical_data):
    historical_data.loc[27, "date"] = historical_data.loc[26, "date"]

    with pytest.raises(ValueError, match="duplicate dates"):
        predict_feature_based(
            MockModel(),
            historical_data,
            pd.date_range("2024-01-29", periods=1),
        )


def test_predict_feature_based_rejects_unsorted_dates(historical_data):
    historical_data.loc[0, "date"], historical_data.loc[1, "date"] = (
        historical_data.loc[1, "date"],
        historical_data.loc[0, "date"],
    )

    with pytest.raises(ValueError, match="ascending order"):
        predict_feature_based(
            MockModel(),
            historical_data,
            pd.date_range("2024-01-29", periods=1),
        )


def test_predict_feature_based_rejects_invalid_values(historical_data):
    historical_data.loc[0, "value"] = np.nan

    with pytest.raises(ValueError, match="missing or invalid"):
        predict_feature_based(
            MockModel(),
            historical_data,
            pd.date_range("2024-01-29", periods=1),
        )

def test_predict_future_rejects_infinite_historical_values(
    windowed_historical_data,
):
    windowed_historical_data.loc[0, "value"] = np.inf

    with pytest.raises(ValueError, match="finite"):
        predict_future(
            MockWindowedModel(),
            MockScaler(),
            windowed_historical_data,
        )


def test_predict_future_rejects_non_finite_predictions(
    windowed_historical_data,
):
    with pytest.raises(ValueError, match="non-finite prediction"):
        predict_future(
            InvalidPredictionModel(),
            MockScaler(),
            windowed_historical_data,
            horizon=1,
        )


def test_predict_feature_based_rejects_non_finite_predictions(historical_data):
    with pytest.raises(ValueError, match="non-finite prediction"):
        predict_feature_based(
            InvalidPredictionModel(),
            historical_data,
            pd.date_range("2024-01-29", periods=1),
        )


def test_predict_feature_based_rejects_future_dates_not_starting_next_day(
    historical_data,
):
    future_dates = pd.date_range("2024-01-30", periods=2, freq="D")

    with pytest.raises(ValueError, match="start one day after"):
        predict_feature_based(
            MockModel(),
            historical_data,
            future_dates,
        )


def test_predict_feature_based_rejects_non_consecutive_future_dates(
    historical_data,
):
    future_dates = pd.to_datetime(["2024-01-29", "2024-01-31"])

    with pytest.raises(ValueError, match="consecutive daily"):
        predict_feature_based(
            MockModel(),
            historical_data,
            future_dates,
        )


def test_predict_feature_based_rejects_empty_future_dates(historical_data):
    with pytest.raises(ValueError, match="Future dates cannot be empty"):
        predict_feature_based(
            MockModel(),
            historical_data,
            [],
        )

# Windowed forecasting test helpers

class MockScaler:
    """Returns the input features unchanged."""

    def transform(self, X):
        return X.to_numpy()


class MockWindowedModel:
    """Predicts the most recent value plus one."""

    def predict(self, X):
        return X.iloc[:, -1].to_numpy() + 1


@pytest.fixture
def windowed_historical_data():
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=28, freq="D"),
            "value": np.arange(1, 29, dtype=float),
        }
    )


def test_predict_future_generates_recursive_forecasts(
    windowed_historical_data,
):
    predictions = predict_future(
        model=MockWindowedModel(),
        scaler=MockScaler(),
        historical_data=windowed_historical_data,
        horizon=3,
        window_size=28,
    )

    assert predictions["predicted_value"].tolist() == [29.0, 30.0, 31.0]


def test_predict_future_returns_correct_dates(windowed_historical_data):
    predictions = predict_future(
        model=MockWindowedModel(),
        scaler=MockScaler(),
        historical_data=windowed_historical_data,
        horizon=3,
        window_size=28,
    )

    expected_dates = pd.date_range("2024-01-29", periods=3, freq="D")

    assert predictions["date"].tolist() == expected_dates.tolist()


def test_predict_future_rejects_invalid_horizon(windowed_historical_data):
    with pytest.raises(ValueError, match="Horizon"):
        predict_future(
            MockWindowedModel(),
            MockScaler(),
            windowed_historical_data,
            horizon=0,
        )


def test_predict_future_rejects_invalid_window_size(windowed_historical_data):
    with pytest.raises(ValueError, match="Window size"):
        predict_future(
            MockWindowedModel(),
            MockScaler(),
            windowed_historical_data,
            window_size=0,
        )


def test_predict_future_rejects_insufficient_history():
    data = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=10, freq="D"),
            "value": np.arange(1, 11, dtype=float),
        }
    )

    with pytest.raises(ValueError, match="At least 28"):
        predict_future(
            MockWindowedModel(),
            MockScaler(),
            data,
            window_size=28,
        )


def test_predict_future_rejects_missing_columns():
    data = pd.DataFrame({"date": ["2024-01-01"], "amount": [10]})

    with pytest.raises(ValueError, match="date.*value"):
        predict_future(
            MockWindowedModel(),
            MockScaler(),
            data,
        )


def test_predict_future_rejects_empty_data():
    data = pd.DataFrame(columns=["date", "value"])

    with pytest.raises(ValueError, match="cannot be empty"):
        predict_future(
            MockWindowedModel(),
            MockScaler(),
            data,
        )


def test_predict_future_rejects_duplicate_dates(windowed_historical_data):
    windowed_historical_data.loc[27, "date"] = (
        windowed_historical_data.loc[26, "date"]
    )

    with pytest.raises(ValueError, match="duplicate dates"):
        predict_future(
            MockWindowedModel(),
            MockScaler(),
            windowed_historical_data,
        )


def test_predict_future_rejects_unsorted_dates(windowed_historical_data):
    windowed_historical_data.loc[0, "date"], windowed_historical_data.loc[1, "date"] = (
        windowed_historical_data.loc[1, "date"],
        windowed_historical_data.loc[0, "date"],
    )

    with pytest.raises(ValueError, match="ascending order"):
        predict_future(
            MockWindowedModel(),
            MockScaler(),
            windowed_historical_data,
        )


def test_predict_future_rejects_invalid_values(windowed_historical_data):
    windowed_historical_data.loc[0, "value"] = np.nan

    with pytest.raises(ValueError, match="missing or invalid"):
        predict_future(
            MockWindowedModel(),
            MockScaler(),
            windowed_historical_data,
        )


def test_predict_feature_based_rejects_infinite_historical_values(
    historical_data,
):
    historical_data.loc[0, "value"] = np.inf

    with pytest.raises(ValueError, match="must be finite"):
        predict_feature_based(
            MockModel(),
            historical_data,
            pd.date_range("2024-01-29", periods=1),
        )


def test_predict_feature_based_rejects_non_consecutive_historical_dates(
    historical_data,
):
    historical_data.loc[27, "date"] += pd.Timedelta(days=2)

    with pytest.raises(ValueError, match="consecutive daily"):
        predict_feature_based(
            MockModel(),
            historical_data,
            pd.date_range("2024-01-29", periods=1),
        )


def test_predict_feature_based_rejects_invalid_future_dates(
    historical_data,
):
    future_dates = ["2024-01-29", "invalid-date"]

    with pytest.raises(ValueError, match="invalid values"):
        predict_feature_based(
            MockModel(),
            historical_data,
            future_dates,
        )


def test_predict_feature_based_rejects_unsorted_future_dates(
    historical_data,
):
    future_dates = pd.to_datetime(["2024-01-30", "2024-01-29"])

    with pytest.raises(ValueError, match="ascending order"):
        predict_feature_based(
            MockModel(),
            historical_data,
            future_dates,
        )


def test_predict_feature_based_rejects_duplicate_future_dates(
    historical_data,
):
    future_dates = pd.to_datetime(["2024-01-29", "2024-01-29"])

    with pytest.raises(ValueError, match="duplicates"):
        predict_feature_based(
            MockModel(),
            historical_data,
            future_dates,
        )


def test_predict_future_rejects_non_consecutive_historical_dates():
    data = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=28, freq="D"),
            "value": np.arange(1, 29, dtype=float),
        }
    )

    data.loc[27, "date"] += pd.Timedelta(days=2)

    with pytest.raises(ValueError, match="consecutive daily"):
        predict_future(
            MockWindowedModel(),
            MockScaler(),
            data,
        )

