from __future__ import annotations

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

WEEKDAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def analyze_errors(
    forecast: pd.DataFrame,
    out_dir: str | Path,
    top_n: int = 10,
) -> dict:
    """
    Show where a forecast deviates most from the actual values.

    The input needs the columns: date, actual, predicted_value, horizon_step.
    The error is actual minus predicted, so a positive error means the
    model forecast too low.
    """

    required = {"date", "actual", "predicted_value", "horizon_step"}
    missing = required - set(forecast.columns)
    if missing:
        raise ValueError(f"Missing columns for error analysis: {sorted(missing)}")

    if forecast.empty:
        raise ValueError("Cannot analyze errors of an empty forecast.")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    data = forecast.copy()
    data["error"] = data["actual"] - data["predicted_value"]
    data["abs_error"] = data["error"].abs()
    data["pct_error"] = data["abs_error"] / data["actual"].abs() * 100
    data["weekday"] = pd.to_datetime(data["date"]).dt.day_name()
    data["horizon_week"] = (data["horizon_step"] - 1) // 7 + 1

    worst_days = data.nlargest(top_n, "abs_error")

    by_weekday = data.groupby("weekday")[["abs_error", "error"]].mean()
    by_weekday = by_weekday.reindex([d for d in WEEKDAYS if d in by_weekday.index])

    by_horizon_week = data.groupby("horizon_week")[["abs_error", "error"]].mean()

    worst_days.to_csv(out / "worst_days.csv", index=False)
    by_weekday.to_csv(out / "error_by_weekday.csv")
    by_horizon_week.to_csv(out / "error_by_horizon_week.csv")

    figure = Figure(figsize=(15, 4))
    axes = figure.subplots(1, 3)

    axes[0].plot(pd.to_datetime(data["date"]), data["error"])
    axes[0].axhline(0, color="gray")
    axes[0].set_title("Error over time (actual - predicted)")
    axes[0].tick_params(axis="x", rotation=30)

    by_weekday["abs_error"].plot.bar(ax=axes[1], title="MAE by weekday")
    by_horizon_week["abs_error"].plot.bar(ax=axes[2], title="MAE by horizon week")

    figure.tight_layout()
    figure.savefig(out / "error_analysis.png", dpi=120)

    return {
        "worst_days": worst_days,
        "by_weekday": by_weekday,
        "by_horizon_week": by_horizon_week,
        "bias": float(data["error"].mean()),
    }
