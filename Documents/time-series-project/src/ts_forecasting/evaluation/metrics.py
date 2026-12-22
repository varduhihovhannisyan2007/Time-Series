import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
)


def calculate_mae(y_true, y_pred):
    """
    Calculate Mean Absolute Error.
    """
    return mean_absolute_error(y_true, y_pred)


def calculate_rmse(y_true, y_pred):
    """
    Calculate Root Mean Squared Error.
    """
    mse = mean_squared_error(y_true, y_pred)
    return np.sqrt(mse)


def calculate_mape(y_true, y_pred):
    """
    Calculate Mean Absolute Percentage Error.
    Returns the result as a percentage.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if np.any(y_true == 0):
        raise ValueError("MAPE cannot be calculated when actual values contain zero.")

    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def calculate_all_metrics(y_true, y_pred):
    """
    Calculate MAE, RMSE and MAPE together.
    """
    return {
        "MAE": calculate_mae(y_true, y_pred),
        "RMSE": calculate_rmse(y_true, y_pred),
        "MAPE (%)": calculate_mape(y_true, y_pred),
    }
