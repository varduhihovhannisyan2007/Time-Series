"""Overlay several saved forecasts in one figure."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from ts_forecasting.history.run_history import PROJECT_ROOT


def load_run_forecast(result_path, root=PROJECT_ROOT) -> pd.DataFrame:
    """Read the forecast of a history entry (a run folder or a forecast.csv)."""
    path = Path(result_path)
    if not path.is_absolute():
        path = Path(root) / path
    if path.is_dir():
        path = path / "forecast.csv"
    if not path.exists():
        raise FileNotFoundError(f"Forecast file not found: {path}")
    forecast = pd.read_csv(path, parse_dates=["date"])
    if not {"date", "predicted_value"} <= set(forecast.columns):
        raise ValueError(f"{path} has no date/predicted_value columns.")
    return forecast


def plot_forecast_comparison(forecasts: dict[str, pd.DataFrame]) -> Figure:
    """Draw every forecast as one line; add the actual values if any run has them.

    `forecasts` maps a label to a frame with `date` and `predicted_value`
    (and optionally `actual`).
    """
    if len(forecasts) < 2:
        raise ValueError("Select at least two forecasts to compare.")

    figure = Figure(figsize=(11, 4.5))
    axes = figure.subplots()

    actual = None
    for label, forecast in forecasts.items():
        axes.plot(pd.to_datetime(forecast["date"]), forecast["predicted_value"],
                  label=label, linewidth=1.5)
        if actual is None and "actual" in forecast.columns:
            known = forecast.dropna(subset=["actual"])
            if len(known):
                actual = known

    if actual is not None:
        axes.plot(pd.to_datetime(actual["date"]), actual["actual"], color="black",
                  linestyle="--", linewidth=1.5, label="Actual")

    axes.set_title("Forecast comparison")
    axes.set_xlabel("Date")
    axes.set_ylabel("Value")
    axes.legend(fontsize=8)
    axes.grid(alpha=0.3)
    axes.tick_params(axis="x", rotation=30)
    figure.tight_layout()
    return figure


def plot_error_anomalies(
    flagged: pd.DataFrame, title: str = "Forecast errors"
) -> Figure:
    """Error over time with flagged days marked (output of detect_error_anomalies)."""
    figure = Figure(figsize=(11, 3.5))
    axes = figure.subplots()
    dates = pd.to_datetime(flagged["date"])
    axes.plot(dates, flagged["error"], color="tab:blue", linewidth=1.2)
    axes.axhline(0, color="gray")
    hits = flagged[flagged["is_anomaly"]]
    axes.scatter(pd.to_datetime(hits["date"]), hits["error"], color="red", zorder=3,
                 label="Unexpected error")
    axes.set_title(title)
    axes.set_ylabel("Actual - predicted")
    axes.tick_params(axis="x", rotation=30)
    if len(hits):
        axes.legend(fontsize=8)
    figure.tight_layout()
    return figure
