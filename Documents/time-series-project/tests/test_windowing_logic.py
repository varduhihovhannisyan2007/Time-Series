"""Behaviour of the sliding windows and the recursive forecast built on them."""
import numpy as np
import pandas as pd
import pytest

from ts_forecasting.prediction.predictor import predict_future
from ts_forecasting.preprocessing.pipeline import (
    create_sliding_windows,
    fit_feature_scaler,
    transform_features,
)


class LastValueModel:
    """Predicts the newest value of the window plus one (columns are oldest->newest)."""

    def predict(self, X):
        return np.asarray(X)[:, -1] + 1.0


class IdentityScaler:
    def transform(self, X):
        return np.asarray(X, dtype=float)


def make_history(n=40):
    return pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n, freq="D"),
        "value": np.arange(n, dtype=float),
    })


@pytest.mark.parametrize("n, size", [(10, 3), (29, 28), (60, 7), (8, 7), (100, 1)])
def test_window_count_is_length_minus_window_size(n, size):
    X, y = create_sliding_windows(list(range(n)), size)

    assert X.shape == (n - size, size)
    assert len(y) == n - size


@pytest.mark.parametrize("size", [1, 5, 14])
def test_every_target_follows_its_window(size):
    values = np.arange(100, 140)
    X, y = create_sliding_windows(values, size)

    for i in range(len(X)):
        assert X.iloc[i].tolist() == values[i : i + size].tolist()
        assert y.iloc[i] == values[i + size]


def test_target_is_never_inside_its_own_window():
    values = np.random.default_rng(1).normal(size=50)
    X, y = create_sliding_windows(values, 10)

    # Last window column is the day before the target: no look-ahead.
    assert (X.iloc[:, -1].to_numpy()[1:] == y.to_numpy()[:-1]).all()
    assert all(target not in row for target, row in zip(y, X.to_numpy(), strict=True))


def test_consecutive_windows_shift_by_one_day():
    X, _ = create_sliding_windows(list(range(20)), 5)

    for i in range(len(X) - 1):
        assert X.iloc[i + 1].tolist()[:-1] == X.iloc[i].tolist()[1:]


def test_windows_accept_numpy_arrays_and_series():
    values = np.arange(12.0)

    from_array, y_array = create_sliding_windows(values, 4)
    from_series, y_series = create_sliding_windows(pd.Series(values), 4)

    pd.testing.assert_frame_equal(from_array, from_series)
    pd.testing.assert_series_equal(y_array, y_series)


def test_windows_do_not_modify_the_input():
    values = list(range(15))
    copy = list(values)

    create_sliding_windows(values, 5)

    assert values == copy


def test_window_target_series_is_named_value_with_default_index():
    _, y = create_sliding_windows(list(range(10)), 3)

    assert y.name == "value"
    assert y.index.tolist() == list(range(7))


def test_scaler_uses_training_statistics_only():
    train = pd.DataFrame({"a": [0.0, 10.0, 20.0, 30.0]})
    scaler, _ = fit_feature_scaler(train)

    scaled = transform_features(scaler, pd.DataFrame({"a": [15.0, 100.0]}))

    # 15 is the training mean -> 0; the test data must not change the statistics.
    assert scaled["a"].iloc[0] == pytest.approx(0.0)
    assert scaled["a"].iloc[1] > 5
    assert scaler.mean_[0] == pytest.approx(15.0)


def test_transform_keeps_index_and_columns():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=[5, 6, 7])
    scaler, _ = fit_feature_scaler(X)

    out = transform_features(scaler, X.iloc[1:])

    assert out.index.tolist() == [6, 7]
    assert out.columns.tolist() == ["a"]


def test_recursive_forecast_feeds_predictions_back_into_the_window():
    forecast = predict_future(
        LastValueModel(), IdentityScaler(), make_history(40), horizon=5, window_size=7
    )

    # last observed value is 39 -> 40, 41, 42 ... each step uses the previous one
    assert forecast["predicted_value"].tolist() == [40.0, 41.0, 42.0, 43.0, 44.0]


def test_forecast_dates_continue_after_the_history():
    forecast = predict_future(
        LastValueModel(), IdentityScaler(), make_history(40), horizon=3, window_size=7
    )

    assert forecast["date"].tolist() == list(
        pd.date_range("2024-02-10", periods=3, freq="D")
    )


def test_forecast_only_uses_the_last_window_size_values():
    history = make_history(40)
    changed = history.copy()
    changed.loc[:20, "value"] = 9999.0  # far outside the last 7 days

    a = predict_future(LastValueModel(), IdentityScaler(), history, 4, 7)
    b = predict_future(LastValueModel(), IdentityScaler(), changed, 4, 7)

    pd.testing.assert_frame_equal(a, b)


def test_forecast_window_columns_match_training_columns():
    seen = []

    class Recorder:
        def predict(self, X):
            seen.append(X.columns.tolist())
            return np.zeros(len(X))

    predict_future(Recorder(), IdentityScaler(), make_history(30), 2, window_size=5)

    expected, _ = create_sliding_windows(list(range(10)), 5)
    assert seen[0] == expected.columns.tolist()


def test_history_shorter_than_window_is_rejected():
    with pytest.raises(ValueError, match="At least 10 historical observations"):
        predict_future(LastValueModel(), IdentityScaler(), make_history(9), 3, 10)


def test_nan_prediction_is_rejected():
    class Broken:
        def predict(self, X):
            return np.array([np.nan])

    with pytest.raises(ValueError, match="non-finite"):
        predict_future(Broken(), IdentityScaler(), make_history(30), 2, 7)
