
import numpy as np
import pandas as pd

from ts_forecasting.features.time_features import create_time_features
from ts_forecasting.preprocessing.pipeline import FEATURE_COLUMNS


def predict_feature_based(model, historical_data, future_dates):
    """
    Generate recursive forecasts using calendar and lag features.

    The model must use the same eight features as during training.
    """

    # 1. Validate historical data
    required_columns = {"date", "value"}

    if not required_columns.issubset(historical_data.columns):
        raise ValueError(
            "Historical data must contain 'date' and 'value' columns."
        )

    if historical_data.empty:
        raise ValueError("Historical data cannot be empty.")

    data = historical_data[["date", "value"]].copy()

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["value"] = pd.to_numeric(data["value"], errors="coerce")

    if data["date"].isna().any() or data["value"].isna().any():
        raise ValueError("Historical data contains missing or invalid values.")

    if not np.isfinite(data["value"]).all():
        raise ValueError("Historical values must be finite.")

    if not data["date"].is_monotonic_increasing:
        raise ValueError("Historical dates must be sorted in ascending order.")

    if data["date"].duplicated().any():
        raise ValueError("Historical data contains duplicate dates.")

    if len(data) < 28:
        raise ValueError("At least 28 historical observations are required.")

    if not data["date"].diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("Historical data must contain consecutive daily dates.")

    # 2. Validate future dates
    future_dates = pd.DatetimeIndex(
        pd.to_datetime(future_dates, errors="coerce")
    )

    if len(future_dates) == 0:
        raise ValueError("Future dates cannot be empty.")

    if future_dates.isna().any():
        raise ValueError("Future dates contain invalid values.")

    if not future_dates.is_monotonic_increasing:
        raise ValueError("Future dates must be sorted in ascending order.")

    if future_dates.has_duplicates:
        raise ValueError("Future dates cannot contain duplicates.")

    last_historical_date = data["date"].iloc[-1]

    if future_dates[0] != last_historical_date + pd.Timedelta(days=1):
        raise ValueError(
            "Future dates must start one day after the historical data."
        )

    if not pd.Series(future_dates).diff().dropna().eq(
        pd.Timedelta(days=1)
    ).all():
        raise ValueError("Future dates must be consecutive daily dates.")

    # 3. Initialize historical values
    history = data["value"].tolist()

    predictions = []

    # 4. Generate predictions recursively
    for current_date in future_dates:

        # Create calendar features for the current date
        date_data = pd.DataFrame({"date": [current_date]})
        features = create_time_features(date_data)

        # Create lag features from historical values
        features["lag_1"] = history[-1]
        features["lag_7"] = history[-7]
        features["lag_28"] = history[-28]

        # Keep exactly the same feature order used during training
        X = features[FEATURE_COLUMNS]

        # Predict the next day's value
        prediction = float(model.predict(X)[0])

        if not np.isfinite(prediction):
            raise ValueError("Model produced a non-finite prediction.")

        predictions.append(prediction)

        # Add prediction to history for the next forecasting step
        history.append(prediction)

    # 5. Return forecast DataFrame
    return pd.DataFrame(
        {
            "date": future_dates,
            "predicted_value": predictions,
        }
    )


# EXISTING FUNCTION: Windowed forecasting
def predict_future(model, scaler, historical_data, horizon=28, window_size=28):
    """
    Generate recursive forecasts using a normalized sliding window.
    """

    # 1. Validate forecast horizon
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon <= 0:
        raise ValueError("Horizon must be a positive integer.")

    # 2. Validate window size
    if (
        not isinstance(window_size, int)
        or isinstance(window_size, bool)
        or window_size <= 0
    ):
        raise ValueError("Window size must be a positive integer.")

    # 3. Validate historical data
    required_columns = {"date", "value"}

    if not required_columns.issubset(historical_data.columns):
        raise ValueError("Historical data must contain 'date' and 'value' columns.")

    if historical_data.empty:
        raise ValueError("Historical data cannot be empty.")

    data = historical_data[["date", "value"]].copy()

    data["date"] = pd.to_datetime(data["date"])
    data["value"] = pd.to_numeric(data["value"], errors="coerce")

    if data["date"].isna().any() or data["value"].isna().any():
        raise ValueError("Historical data contains missing or invalid values.")
    # NEW: Reject infinite historical values
    if not np.isfinite(data["value"]).all():
        raise ValueError("Historical values must be finite.")

    if not data["date"].is_monotonic_increasing:
        raise ValueError("Historical dates must be sorted in ascending order.")

    if data["date"].duplicated().any():
        raise ValueError("Historical data contains duplicate dates.")

    if len(data) < window_size:
        raise ValueError(
            f"At least {window_size} historical observations are required."
        )

    if not data["date"].diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("Historical data must contain consecutive daily dates.")

    # 4. Initialize historical values
    history = data["value"].tolist()

    # 5. Generate future dates
    last_date = data["date"].iloc[-1]

    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=horizon,
        freq="D",
    )

    predictions = []

    # 6. Perform recursive forecasting
    for current_date in future_dates:
        # Use the most recent window_size historical values
        window = history[-window_size:]

        X = pd.DataFrame(
            [window],
            columns=[f"lag_{i}" for i in range(window_size, 0, -1)],
        )

        # Apply the scaler fitted during training
        X_scaled = pd.DataFrame(
            scaler.transform(X),
            columns=X.columns,
            index=X.index,
        )

        # Predict the next day's value
        prediction = float(model.predict(X_scaled)[0])

        # NEW: Reject non-finite predictions
        if not np.isfinite(prediction):
            raise ValueError("Model produced a non-finite prediction.")

        predictions.append(prediction)

        # Add prediction to history
        history.append(prediction)

    # 7. Return forecast DataFrame
    forecast = pd.DataFrame(
        {
            "date": future_dates,
            "predicted_value": predictions,
        }
    )

    return forecast

