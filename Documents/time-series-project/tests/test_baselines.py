import numpy as np
import pytest

from ts_forecasting.models.baselines import (
    moving_average_forecast,
    naive_forecast,
    seasonal_naive_forecast,
    validate_input,
)

# ==========================================
# 1. INPUT VALIDATION TESTS
# ==========================================

def test_validate_input_returns_numpy_array():
    values = [10, 20, 30]

    result = validate_input(values, horizon=3)

    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, [10, 20, 30])


def test_validate_input_rejects_empty_values():
    with pytest.raises(ValueError, match="cannot be empty"):
        validate_input([], horizon=3)


def test_validate_input_rejects_two_dimensional_values():
    values = [[10, 20], [30, 40]]

    with pytest.raises(ValueError, match="one-dimensional"):
        validate_input(values, horizon=3)


@pytest.mark.parametrize("values", [
    [10, np.nan, 30],
    [10, np.inf, 30],
    [10, -np.inf, 30],
])
def test_validate_input_rejects_non_finite_values(values):
    with pytest.raises(ValueError, match="NaN or infinite"):
        validate_input(values, horizon=3)


@pytest.mark.parametrize("horizon", [2.5, "3", True])
def test_validate_input_rejects_non_integer_horizon(horizon):
    with pytest.raises(TypeError, match="must be an integer"):
        validate_input([10, 20, 30], horizon=horizon)


@pytest.mark.parametrize("horizon", [0, -1])
def test_validate_input_rejects_non_positive_horizon(horizon):
    with pytest.raises(ValueError, match="greater than zero"):
        validate_input([10, 20, 30], horizon=horizon)


# ==========================================
# 2. NAIVE FORECAST TESTS
# ==========================================

def test_naive_forecast_repeats_last_observation():
    result = naive_forecast([10, 20, 30], horizon=4)

    np.testing.assert_array_equal(result, [30, 30, 30, 30])


def test_naive_forecast_returns_float_array():
    result = naive_forecast([10, 20, 30], horizon=2)

    assert result.dtype == float


# ==========================================
# 3. SEASONAL NAIVE FORECAST TESTS
# ==========================================

def test_seasonal_naive_forecast_repeats_last_season():
    values = [10, 20, 30, 40, 50, 60, 70]

    result = seasonal_naive_forecast(
        values,
        horizon=10,
        seasonal_period=7,
    )

    expected = [10, 20, 30, 40, 50, 60, 70, 10, 20, 30]

    np.testing.assert_array_equal(result, expected)


def test_seasonal_naive_forecast_supports_shorter_horizon():
    values = [10, 20, 30, 40, 50, 60, 70]

    result = seasonal_naive_forecast(
        values,
        horizon=3,
        seasonal_period=7,
    )

    np.testing.assert_array_equal(result, [10, 20, 30])


@pytest.mark.parametrize("seasonal_period", [2.5, "7", True])
def test_seasonal_naive_rejects_non_integer_period(seasonal_period):
    with pytest.raises(TypeError, match="must be an integer"):
        seasonal_naive_forecast(
            [10, 20, 30, 40, 50, 60, 70],
            horizon=3,
            seasonal_period=seasonal_period,
        )


@pytest.mark.parametrize("seasonal_period", [0, -1])
def test_seasonal_naive_rejects_non_positive_period(seasonal_period):
    with pytest.raises(ValueError, match="greater than zero"):
        seasonal_naive_forecast(
            [10, 20, 30, 40, 50, 60, 70],
            horizon=3,
            seasonal_period=seasonal_period,
        )


def test_seasonal_naive_rejects_insufficient_history():
    with pytest.raises(ValueError, match="Not enough historical observations"):
        seasonal_naive_forecast(
            [10, 20, 30],
            horizon=3,
            seasonal_period=7,
        )


# ==========================================
# 4. MOVING AVERAGE FORECAST TESTS
# ==========================================

def test_moving_average_forecast_calculates_recursive_predictions():
    result = moving_average_forecast(
        [10, 20, 30],
        horizon=3,
        window=2,
    )

    expected = [25.0, 27.5, 26.25]

    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("window", [2.5, "7", True])
def test_moving_average_rejects_non_integer_window(window):
    with pytest.raises(TypeError, match="must be an integer"):
        moving_average_forecast(
            [10, 20, 30, 40],
            horizon=3,
            window=window,
        )


@pytest.mark.parametrize("window", [0, -1])
def test_moving_average_rejects_non_positive_window(window):
    with pytest.raises(ValueError, match="greater than zero"):
        moving_average_forecast(
            [10, 20, 30, 40],
            horizon=3,
            window=window,
        )


def test_moving_average_rejects_insufficient_history():
    with pytest.raises(ValueError, match="Not enough historical observations"):
        moving_average_forecast(
            [10, 20, 30],
            horizon=3,
            window=7,
        )


def test_moving_average_returns_float_array():
    result = moving_average_forecast(
        [10, 20, 30],
        horizon=2,
        window=2,
    )

    assert isinstance(result, np.ndarray)
    assert result.dtype == float
