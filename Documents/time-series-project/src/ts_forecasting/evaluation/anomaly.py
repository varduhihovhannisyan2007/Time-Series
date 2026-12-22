"""Flag days where a forecast is off by more than its usual error."""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"date", "actual", "predicted_value"}
MIN_OBSERVATIONS = 5
DEFAULT_THRESHOLD = 3.5
# Makes the median absolute deviation comparable to a standard deviation
# for normally distributed errors.
MAD_SCALE = 0.6745


def detect_error_anomalies(
    forecast: pd.DataFrame,
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    """Return the forecast with error columns and an `is_anomaly` flag.

    The error is actual minus predicted. A day is flagged when its robust
    z-score (modified z-score based on the median and the median absolute
    deviation) is larger than `threshold` in absolute value. The median and
    MAD are used instead of the mean and standard deviation, so a few large
    errors cannot hide themselves by inflating the scale.

    Added columns: error, abs_error, robust_z, is_anomaly, direction
    ("under" if the model forecast too low, "over" if too high, "" otherwise).
    """
    missing = REQUIRED_COLUMNS - set(forecast.columns)
    if missing:
        raise ValueError(f"Missing columns for anomaly detection: {sorted(missing)}")

    if isinstance(threshold, bool) or not isinstance(threshold, int | float):
        raise ValueError("Threshold must be a positive number.")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Threshold must be a positive number.")

    data = forecast.dropna(subset=["actual", "predicted_value"]).copy()
    if len(data) < MIN_OBSERVATIONS:
        raise ValueError(
            f"At least {MIN_OBSERVATIONS} scored days are required "
            "for anomaly detection."
        )

    data["error"] = data["actual"] - data["predicted_value"]
    data["abs_error"] = data["error"].abs()

    center = data["error"].median()
    mad = (data["error"] - center).abs().median()

    if mad == 0:
        # More than half of the errors are identical: any other value is odd.
        deviation = data["error"] - center
        data["robust_z"] = np.where(deviation == 0, 0.0, np.sign(deviation) * np.inf)
    else:
        data["robust_z"] = MAD_SCALE * (data["error"] - center) / mad

    data["is_anomaly"] = data["robust_z"].abs() > threshold
    data["direction"] = np.where(
        data["is_anomaly"], np.where(data["error"] > 0, "under", "over"), ""
    )
    return data.reset_index(drop=True)


def summarize_anomalies(flagged: pd.DataFrame) -> dict:
    """Short summary of a result from `detect_error_anomalies`."""
    anomalies = flagged[flagged["is_anomaly"]]
    return {
        "n_days": int(len(flagged)),
        "n_anomalies": int(len(anomalies)),
        "share": float(len(anomalies) / len(flagged)),
        "dates": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in anomalies["date"]],
    }
