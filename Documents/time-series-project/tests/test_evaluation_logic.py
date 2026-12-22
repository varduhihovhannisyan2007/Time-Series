"""Known-answer and invariant tests for the metrics and prediction checks."""
import numpy as np
import pandas as pd
import pytest

from ts_forecasting.evaluation.metrics import (
    calculate_all_metrics,
    calculate_mae,
    calculate_mape,
    calculate_rmse,
)
from ts_forecasting.evaluation.validation import validate_predictions

ACTUAL = np.array([100.0, 200.0, 50.0, 80.0])
PREDICTED = np.array([110.0, 180.0, 50.0, 100.0])  # errors: -10, 20, 0, -20


def test_metrics_known_values():
    assert calculate_mae(ACTUAL, PREDICTED) == pytest.approx(12.5)
    assert calculate_rmse(ACTUAL, PREDICTED) == pytest.approx(np.sqrt(225.0))
    # (10% + 10% + 0% + 25%) / 4
    assert calculate_mape(ACTUAL, PREDICTED) == pytest.approx(11.25)


def test_perfect_forecast_has_zero_error():
    metrics = calculate_all_metrics(ACTUAL, ACTUAL)

    assert metrics == {"MAE": 0.0, "RMSE": 0.0, "MAPE (%)": 0.0}


def test_rmse_is_never_smaller_than_mae():
    rng = np.random.default_rng(0)
    for _ in range(25):
        a = rng.uniform(10, 100, 30)
        p = a + rng.normal(0, 5, 30)
        assert calculate_rmse(a, p) >= calculate_mae(a, p) - 1e-12


def test_rmse_equals_mae_when_all_errors_have_the_same_size():
    a = np.array([10.0, 20.0, 30.0])

    assert calculate_rmse(a, a + 4) == pytest.approx(calculate_mae(a, a + 4))


def test_rmse_penalises_one_large_error_more_than_mae():
    a = np.full(10, 50.0)
    spread = a + 2.0                    # ten errors of 2
    spike = a.copy()
    spike[0] += 20.0                    # one error of 20 (same MAE)

    assert calculate_mae(a, spread) == pytest.approx(calculate_mae(a, spike))
    assert calculate_rmse(a, spike) > calculate_rmse(a, spread)


def test_over_and_under_forecasts_of_equal_size_score_the_same_mae_rmse():
    assert calculate_mae(ACTUAL, ACTUAL + 5) == calculate_mae(ACTUAL, ACTUAL - 5)
    assert calculate_rmse(ACTUAL, ACTUAL + 5) == calculate_rmse(ACTUAL, ACTUAL - 5)


def test_mape_is_a_percentage_of_the_actual_value():
    assert calculate_mape([200.0], [190.0]) == pytest.approx(5.0)
    # the same absolute error is a larger percentage of a smaller actual value
    assert calculate_mape([50.0], [40.0]) > calculate_mape([200.0], [190.0])


def test_mape_uses_the_size_of_negative_actual_values():
    assert calculate_mape([-100.0], [-90.0]) == pytest.approx(10.0)


def test_metrics_accept_lists_arrays_and_series():
    a, p = [1.0, 2.0, 4.0], [1.5, 2.0, 3.0]
    as_list = calculate_all_metrics(a, p)
    as_array = calculate_all_metrics(np.array(a), np.array(p))
    as_series = calculate_all_metrics(pd.Series(a), pd.Series(p))

    assert as_list == pytest.approx(as_array)
    assert as_list == pytest.approx(as_series)


def test_metrics_scale_with_the_data():
    a = np.array([10.0, 20.0, 30.0])
    p = np.array([12.0, 18.0, 33.0])

    base = calculate_all_metrics(a, p)
    scaled = calculate_all_metrics(a * 10, p * 10)

    assert scaled["MAE"] == pytest.approx(base["MAE"] * 10)
    assert scaled["RMSE"] == pytest.approx(base["RMSE"] * 10)
    assert scaled["MAPE (%)"] == pytest.approx(base["MAPE (%)"])


def test_metrics_do_not_depend_on_row_order():
    order = np.array([3, 0, 2, 1])

    assert calculate_all_metrics(ACTUAL[order], PREDICTED[order]) == pytest.approx(
        calculate_all_metrics(ACTUAL, PREDICTED)
    )


def test_validate_returns_observation_count():
    assert validate_predictions(ACTUAL, PREDICTED) == {
        "status": "valid", "observations": 4}


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_validate_rejects_non_finite_values_in_either_input(bad):
    with pytest.raises(ValueError, match="Actual"):
        validate_predictions([1.0, bad], [1.0, 2.0])
    with pytest.raises(ValueError, match="Predicted"):
        validate_predictions([1.0, 2.0], [1.0, bad])


def test_validate_rejects_text_values():
    with pytest.raises(TypeError, match="Actual"):
        validate_predictions(["a", "b"], [1.0, 2.0])
    with pytest.raises(TypeError, match="Predicted"):
        validate_predictions([1.0, 2.0], ["a", "b"])


def test_validate_rejects_two_dimensional_input_and_length_mismatch():
    with pytest.raises(ValueError, match="one-dimensional"):
        validate_predictions([[1.0, 2.0]], [[1.0, 2.0]])
    with pytest.raises(ValueError, match="same length"):
        validate_predictions([1.0, 2.0], [1.0])


def test_validate_runs_before_metrics_catch_bad_data():
    """The check passes exactly when the metrics can be computed."""
    for actual, predicted in [(ACTUAL, PREDICTED), (ACTUAL + 1, PREDICTED - 1)]:
        validate_predictions(actual, predicted)
        metrics = calculate_all_metrics(actual, predicted)
        assert np.isfinite(list(metrics.values())).all()
