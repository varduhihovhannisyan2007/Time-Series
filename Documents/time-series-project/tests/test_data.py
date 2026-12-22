import pandas as pd
import pytest

from ts_forecasting.data.loader import load_dataset
from ts_forecasting.data.validation import validate_time_series

# --------------------------------------------------
# Helper function: create a valid sample dataset
# --------------------------------------------------


def create_valid_dataframe():
    return pd.DataFrame(
        {
            "date": pd.date_range(start="2024-01-01", periods=5, freq="D"),
            "value": [10, 20, 30, 40, 50],
            "feature_1": [1, 2, 3, 4, 5],
        }
    )


# --------------------------------------------------
# Tests for load_dataset()
# --------------------------------------------------


def test_load_dataset_successfully(tmp_path):
    dataframe = create_valid_dataframe()
    file_path = tmp_path / "sample.csv"

    dataframe.to_csv(file_path, index=False)

    loaded_data = load_dataset(file_path)

    assert len(loaded_data) == 5
    assert pd.api.types.is_datetime64_any_dtype(loaded_data["date"])
    assert loaded_data["value"].tolist() == [10, 20, 30, 40, 50]


def test_load_dataset_file_not_found(tmp_path):
    file_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        load_dataset(file_path)


def test_load_dataset_empty_file_with_headers(tmp_path):
    file_path = tmp_path / "empty.csv"
    file_path.write_text("date,value\n")

    with pytest.raises(ValueError, match="empty"):
        load_dataset(file_path)


def test_load_dataset_missing_date_column(tmp_path):
    dataframe = pd.DataFrame({"value": [10, 20, 30]})

    file_path = tmp_path / "no_date.csv"
    dataframe.to_csv(file_path, index=False)

    with pytest.raises(ValueError, match="date"):
        load_dataset(file_path)


def test_load_dataset_invalid_dates(tmp_path):
    dataframe = pd.DataFrame({"date": ["2024-01-01", "not-a-date"], "value": [10, 20]})

    file_path = tmp_path / "invalid_dates.csv"
    dataframe.to_csv(file_path, index=False)

    with pytest.raises(ValueError, match="Could not parse"):
        load_dataset(file_path)


def test_load_dataset_custom_date_column(tmp_path):
    dataframe = pd.DataFrame(
        {"timestamp": ["2024-01-01", "2024-01-02"], "value": [10, 20]}
    )

    file_path = tmp_path / "custom_date.csv"
    dataframe.to_csv(file_path, index=False)

    loaded_data = load_dataset(file_path, date_column="timestamp")

    assert pd.api.types.is_datetime64_any_dtype(loaded_data["timestamp"])


# --------------------------------------------------
# Tests for validate_time_series()
# --------------------------------------------------


def test_validate_time_series_success():
    dataframe = create_valid_dataframe()

    result = validate_time_series(dataframe)

    assert result["status"] == "valid"
    assert result["rows"] == 5
    assert result["columns"] == 3
    assert result["target_min"] == 10
    assert result["target_max"] == 50
    assert result["target_mean"] == 30


def test_validate_time_series_empty_dataframe():
    dataframe = pd.DataFrame()

    with pytest.raises(ValueError, match="empty"):
        validate_time_series(dataframe)


def test_validate_time_series_missing_required_column():
    dataframe = pd.DataFrame(
        {"date": pd.date_range(start="2024-01-01", periods=3, freq="D")}
    )

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_time_series(dataframe)


def test_validate_time_series_dates_must_be_datetime():
    dataframe = pd.DataFrame({"date": ["2024-01-01", "2024-01-02"], "value": [10, 20]})

    with pytest.raises(TypeError, match="datetime dtype"):
        validate_time_series(dataframe)


def test_validate_time_series_missing_dates():
    dataframe = create_valid_dataframe()
    dataframe.loc[2, "date"] = pd.NaT

    with pytest.raises(ValueError, match="Date column contains missing"):
        validate_time_series(dataframe)


def test_validate_time_series_duplicate_dates():
    dataframe = create_valid_dataframe()
    dataframe.loc[2, "date"] = dataframe.loc[1, "date"]

    with pytest.raises(ValueError, match="Duplicate dates"):
        validate_time_series(dataframe)


def test_validate_time_series_unsorted_dates():
    dataframe = create_valid_dataframe()
    dataframe = dataframe.iloc[::-1].reset_index(drop=True)

    with pytest.raises(ValueError, match="sorted"):
        validate_time_series(dataframe)


def test_validate_time_series_non_numeric_target():
    dataframe = create_valid_dataframe()
    dataframe["value"] = ["a", "b", "c", "d", "e"]

    with pytest.raises(TypeError, match="must be numeric"):
        validate_time_series(dataframe)


def test_validate_time_series_missing_target_values():
    dataframe = create_valid_dataframe()
    dataframe.loc[2, "value"] = float("nan")

    with pytest.raises(ValueError, match="Target column contains missing"):
        validate_time_series(dataframe)


def test_validate_time_series_infinite_target_values():
    dataframe = create_valid_dataframe()

    # FIX: Convert the target column to float before inserting infinity.
    dataframe["value"] = dataframe["value"].astype(float)

    dataframe.loc[2, "value"] = float("inf")

    with pytest.raises(ValueError, match="infinite"):
        validate_time_series(dataframe)


def test_validate_time_series_unexpected_frequency():
    dataframe = create_valid_dataframe()

    # FIX: Sorted and unique dates, but January 3 is missing.
    dataframe["date"] = pd.to_datetime(
        [
            "2024-01-01",
            "2024-01-02",
            "2024-01-04",
            "2024-01-05",
            "2024-01-06",
        ]
    )

    with pytest.raises(ValueError, match="Unexpected time intervals"):
        validate_time_series(dataframe)


def test_validate_time_series_without_frequency_check():
    dataframe = create_valid_dataframe()

    # FIX: Sorted and unique dates, but January 3 is missing.
    dataframe["date"] = pd.to_datetime(
        [
            "2024-01-01",
            "2024-01-02",
            "2024-01-04",
            "2024-01-05",
            "2024-01-06",
        ]
    )

    result = validate_time_series(dataframe, expected_frequency=None)

    assert result["status"] == "valid"
