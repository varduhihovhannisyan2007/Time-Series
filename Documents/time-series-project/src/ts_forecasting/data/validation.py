import numpy as np
import pandas as pd


def validate_time_series(
    dataframe: pd.DataFrame,
    date_column: str = "date",
    target_column: str = "value",
    expected_frequency: str | None = "D",
) -> dict:
    """
    Validate the structural integrity of a time-series dataset.

    Raises an exception when critical data-quality conditions fail.
    Returns a summary when validation succeeds.
    """

    if dataframe.empty:
        raise ValueError("The dataset is empty.")

    required_columns = [date_column, target_column]

    missing_columns = [
        column for column in required_columns if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    dates = dataframe[date_column]
    target = dataframe[target_column]

    if not pd.api.types.is_datetime64_any_dtype(dates):
        raise TypeError(f"Column '{date_column}' must have datetime dtype.")

    if dates.isna().any():
        raise ValueError("Date column contains missing values.")

    if not dates.is_unique:
        raise ValueError("Duplicate dates were detected.")

    if not dates.is_monotonic_increasing:
        raise ValueError("Dates must be sorted in ascending chronological order.")

    if not pd.api.types.is_numeric_dtype(target):
        raise TypeError(f"Target column '{target_column}' must be numeric.")

    if target.isna().any():
        raise ValueError("Target column contains missing values.")

    if not np.isfinite(target.to_numpy(dtype=float)).all():
        raise ValueError("Target column contains infinite or invalid values.")

    if expected_frequency is not None:
        expected_dates = pd.date_range(
            start=dates.iloc[0],
            periods=len(dates),
            freq=expected_frequency,
        )

        actual_dates = pd.DatetimeIndex(dates)

        if not actual_dates.equals(expected_dates):
            raise ValueError(
                "Unexpected time intervals detected. "
                f"Expected frequency: {expected_frequency}"
            )

    missing_values = dataframe.isna().sum().astype(int).to_dict()

    return {
        "status": "valid",
        "rows": len(dataframe),
        "columns": len(dataframe.columns),
        "date_start": str(dates.iloc[0]),
        "date_end": str(dates.iloc[-1]),
        "frequency": expected_frequency,
        "target_column": target_column,
        "target_min": float(target.min()),
        "target_max": float(target.max()),
        "target_mean": float(target.mean()),
        "missing_values": missing_values,
    }
