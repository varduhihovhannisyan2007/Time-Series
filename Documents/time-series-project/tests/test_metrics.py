import pytest

from ts_forecasting.evaluation.metrics import (
    calculate_all_metrics,
    calculate_mae,
    calculate_mape,
    calculate_rmse,
)


def test_calculate_mae():
    y_true = [10, 20, 30]
    y_pred = [12, 18, 33]

    result = calculate_mae(y_true, y_pred)

    assert result == pytest.approx(2.3333333)


def test_calculate_rmse():
    y_true = [10, 20, 30]
    y_pred = [12, 18, 33]

    result = calculate_rmse(y_true, y_pred)

    # Correct value: sqrt(17 / 3)
    assert result == pytest.approx(2.38047614)


def test_calculate_mape():
    y_true = [100, 200, 300]
    y_pred = [90, 210, 330]

    result = calculate_mape(y_true, y_pred)

    # Correct value: (10 + 5 + 10) / 3
    assert result == pytest.approx(8.3333333)


def test_calculate_mape_with_zero_actual_value():
    y_true = [100, 0, 300]
    y_pred = [90, 10, 330]

    with pytest.raises(ValueError):
        calculate_mape(y_true, y_pred)


def test_calculate_all_metrics():
    y_true = [100, 200, 300]
    y_pred = [90, 210, 330]

    result = calculate_all_metrics(y_true, y_pred)

    assert result["MAE"] == pytest.approx(16.6666667)
    assert result["RMSE"] == pytest.approx(19.1485422)
    assert result["MAPE (%)"] == pytest.approx(8.3333333)
