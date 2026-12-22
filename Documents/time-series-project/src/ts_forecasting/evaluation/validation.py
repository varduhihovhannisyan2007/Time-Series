import numpy as np


def validate_predictions(y_true, y_pred):
    """
    Validate actual and predicted values before model evaluation.
    """

    actual = np.asarray(y_true)
    predicted = np.asarray(y_pred)

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Actual and predicted values must be one-dimensional.")

    if len(actual) == 0 or len(predicted) == 0:
        raise ValueError("Actual and predicted values cannot be empty.")

    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted values must have the same length.")

    if not np.issubdtype(actual.dtype, np.number):
        raise TypeError("Actual values must be numeric.")

    if not np.issubdtype(predicted.dtype, np.number):
        raise TypeError("Predicted values must be numeric.")

    if not np.isfinite(actual).all():
        raise ValueError("Actual values contain NaN or infinite values.")

    if not np.isfinite(predicted).all():
        raise ValueError("Predicted values contain NaN or infinite values.")

    return {
        "status": "valid",
        "observations": len(actual),
    }
