import pandas as pd
import pytest

from ts_forecasting.preprocessing.pipeline import (
    create_sliding_windows,
    fit_feature_scaler,
    prepare_training_data,
    transform_features,
)


def test_prepare_training_data_shapes():
    dates = pd.date_range(start="2024-01-01", periods=35, freq="D")

    df = pd.DataFrame({"date": dates, "value": range(35)})

    X, y = prepare_training_data(df)

    assert X.shape == (7, 8)
    assert y.shape == (7,)


def test_prepare_training_data_feature_columns():
    dates = pd.date_range(start="2024-01-01", periods=35, freq="D")

    df = pd.DataFrame({"date": dates, "value": range(35)})

    X, y = prepare_training_data(df)

    expected_columns = [
        "day_of_week",
        "day_of_month",
        "month",
        "day_of_year",
        "is_weekend",
        "lag_1",
        "lag_7",
        "lag_28",
    ]

    assert X.columns.tolist() == expected_columns


def test_prepare_training_data_target_values():
    dates = pd.date_range(start="2024-01-01", periods=35, freq="D")

    df = pd.DataFrame({"date": dates, "value": range(35)})

    X, y = prepare_training_data(df)

    expected_y = df["value"].iloc[28:]

    assert y.tolist() == expected_y.tolist()


def test_prepare_training_data_has_no_missing_values():
    dates = pd.date_range(start="2024-01-01", periods=35, freq="D")

    df = pd.DataFrame({"date": dates, "value": range(35)})

    X, y = prepare_training_data(df)

    assert X.isna().sum().sum() == 0
    assert y.isna().sum() == 0


def test_create_sliding_windows_shapes():
    values = list(range(35))

    X, y = create_sliding_windows(values, window_size=28)

    assert X.shape == (7, 28)
    assert y.shape == (7,)


def test_create_sliding_windows_first_window():
    values = list(range(35))

    X, y = create_sliding_windows(values, window_size=28)

    assert X.iloc[0].tolist() == list(range(28))
    assert y.iloc[0] == 28


def test_create_sliding_windows_second_window():
    values = list(range(35))

    X, y = create_sliding_windows(values, window_size=28)

    assert X.iloc[1].tolist() == list(range(1, 29))
    assert y.iloc[1] == 29


def test_create_sliding_windows_column_names():
    values = list(range(30))

    X, y = create_sliding_windows(values, window_size=28)

    expected_columns = [f"lag_{i}" for i in range(28, 0, -1)]

    assert X.columns.tolist() == expected_columns


def test_create_sliding_windows_not_enough_data():
    import pytest

    values = list(range(28))

    with pytest.raises(ValueError):
        create_sliding_windows(values, window_size=28)


def test_fit_feature_scaler():
    import numpy as np

    X = pd.DataFrame(
        {
            "feature_1": [10, 20, 30, 40],
            "feature_2": [100, 200, 300, 400],
        }
    )

    scaler, X_scaled = fit_feature_scaler(X)

    assert np.allclose(X_scaled.mean(), 0)
    assert np.allclose(X_scaled.std(ddof=0), 1)
    assert scaler is not None


def test_transform_features_uses_fitted_scaler():
    X_train = pd.DataFrame({"feature": [10, 20, 30, 40]})
    X_new = pd.DataFrame({"feature": [50, 60]})

    scaler, _ = fit_feature_scaler(X_train)

    X_new_scaled = transform_features(scaler, X_new)

    expected = scaler.transform(X_new)

    assert X_new_scaled.shape == (2, 1)
    assert X_new_scaled.iloc[:, 0].tolist() == expected[:, 0].tolist()

@pytest.mark.parametrize(
    "window_size",
    [0, -1, 1.5, True, "28"],
)
def test_create_sliding_windows_invalid_window_size(window_size):
    values = list(range(35))

    with pytest.raises(
        ValueError,
        match="Window size must be a positive integer",
    ):
        create_sliding_windows(values, window_size=window_size)
