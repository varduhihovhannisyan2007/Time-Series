from collections.abc import Sequence

import numpy as np

# ==========================================
# INPUT VALIDATION
# ==========================================


def validate_input(
    historical_values: Sequence[float],
    horizon: int,
) -> np.ndarray:
    """Validate historical values and forecast horizon."""

    values = np.asarray(historical_values, dtype=float)

    if values.ndim != 1:
        raise ValueError("Historical values must be one-dimensional.")

    if len(values) == 0:
        raise ValueError("Historical values cannot be empty.")

    if not np.isfinite(values).all():
        raise ValueError("Historical values contain NaN or infinite values.")

    if not isinstance(horizon, int) or isinstance(horizon, bool):
        raise TypeError("Forecast horizon must be an integer.")

    if horizon <= 0:
        raise ValueError("Forecast horizon must be greater than zero.")

    return values


# ==========================================
# 1. NAIVE FORECASTING
# ==========================================


def naive_forecast(
    historical_values: Sequence[float],
    horizon: int,
) -> np.ndarray:
    """
    Forecast future values using the last observed value.

    Every future prediction equals the last known observation.
    """

    values = validate_input(historical_values, horizon)

    last_value = values[-1]

    predictions = np.full(
        shape=horizon,
        fill_value=last_value,
        dtype=float,
    )

    return predictions


# ==========================================
# 2. SEASONAL NAIVE FORECASTING
# ==========================================


def seasonal_naive_forecast(
    historical_values: Sequence[float],
    horizon: int,
    seasonal_period: int = 7,
) -> np.ndarray:
    """
    Forecast future values by repeating the last observed season.

    For daily data with a seasonal period of 7,
    the weekly pattern is repeated.
    """

    values = validate_input(historical_values, horizon)

    if not isinstance(seasonal_period, int) or isinstance(seasonal_period, bool):
        raise TypeError("Seasonal period must be an integer.")

    if seasonal_period <= 0:
        raise ValueError("Seasonal period must be greater than zero.")

    if len(values) < seasonal_period:
        raise ValueError("Not enough historical observations for the seasonal period.")

    last_season = values[-seasonal_period:]

    repetitions = int(np.ceil(horizon / seasonal_period))

    predictions = np.tile(
        last_season,
        repetitions,
    )[:horizon]

    return predictions


# ==========================================
# 3. MOVING AVERAGE FORECASTING
# ==========================================


def moving_average_forecast(
    historical_values: Sequence[float],
    horizon: int,
    window: int = 7,
) -> np.ndarray:
    """
    Forecast future values using a rolling moving average.

    Each prediction is calculated from the latest window observations.
    Previous predictions are added to the history for the next step.
    """

    values = validate_input(historical_values, horizon)

    if not isinstance(window, int) or isinstance(window, bool):
        raise TypeError("Window must be an integer.")

    if window <= 0:
        raise ValueError("Window must be greater than zero.")

    if len(values) < window:
        raise ValueError("Not enough historical observations for the moving average.")

    history = list(values)

    predictions = []

    for _ in range(horizon):
        recent_values = history[-window:]

        prediction = float(np.mean(recent_values))

        predictions.append(prediction)

        history.append(prediction)

    return np.array(predictions, dtype=float)
