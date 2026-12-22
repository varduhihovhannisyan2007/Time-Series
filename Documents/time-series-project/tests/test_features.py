import pandas as pd

from ts_forecasting.features.time_features import create_time_features


def test_create_time_features():
    # Arrange: create sample input data
    df = pd.DataFrame({"date": ["2024-01-01", "2024-01-06", "2024-01-07"]})

    # Act: generate time features
    result = create_time_features(df)

    # Assert: check generated features
    expected_columns = [
        "day_of_week",
        "day_of_month",
        "month",
        "day_of_year",
        "is_weekend",
    ]

    for column in expected_columns:
        assert column in result.columns

    assert result["day_of_week"].tolist() == [0, 5, 6]
    assert result["day_of_month"].tolist() == [1, 6, 7]
    assert result["month"].tolist() == [1, 1, 1]
    assert result["is_weekend"].tolist() == [0, 1, 1]


def test_create_time_features_does_not_modify_original_data():
    df = pd.DataFrame({"date": ["2024-01-01"]})

    original_columns = df.columns.tolist()

    result = create_time_features(df)

    assert df.columns.tolist() == original_columns
    assert "day_of_week" in result.columns
