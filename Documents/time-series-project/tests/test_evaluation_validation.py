import numpy as np
import pytest

from ts_forecasting.evaluation.validation import (
    validate_predictions,
)


def test_validate_predictions_success():
    y_true = [10, 20, 30]
    y_pred = [12, 18, 33]

    result = validate_predictions(y_true, y_pred)

    assert result["status"] == "valid"
    assert result["observations"] == 3


def test_validate_predictions_empty_values():
    with pytest.raises(ValueError):
        validate_predictions([], [])


def test_validate_predictions_different_lengths():
    y_true = [10, 20, 30]
    y_pred = [12, 18]

    with pytest.raises(ValueError):
        validate_predictions(y_true, y_pred)


def test_validate_predictions_non_numeric_values():
    y_true = ["10", "20", "30"]
    y_pred = [12, 18, 33]

    with pytest.raises(TypeError):
        validate_predictions(y_true, y_pred)


def test_validate_predictions_nan_values():
    y_true = [10, np.nan, 30]
    y_pred = [12, 18, 33]

    with pytest.raises(ValueError):
        validate_predictions(y_true, y_pred)


def test_validate_predictions_infinite_values():
    y_true = [10, 20, 30]
    y_pred = [12, np.inf, 33]

    with pytest.raises(ValueError):
        validate_predictions(y_true, y_pred)


def test_validate_predictions_two_dimensional_values():
    y_true = [[10], [20], [30]]
    y_pred = [[12], [18], [33]]

    with pytest.raises(ValueError):
        validate_predictions(y_true, y_pred)


def test_validate_predictions_non_numeric_predicted_values():
    y_true = [10, 20, 30]
    y_pred = ["12", "18", "33"]

    with pytest.raises(TypeError, match="Predicted values must be numeric"):
        validate_predictions(y_true, y_pred)