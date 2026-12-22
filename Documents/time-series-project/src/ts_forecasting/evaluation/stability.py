"""Aggregate forecast accuracy across independent data splits."""
from __future__ import annotations
import numpy as np
import pandas as pd
from ts_forecasting.evaluation.metrics import calculate_all_metrics

def summarize_split_metrics(split_results, mae_spread="std"):
    """Summarize iterable of {split, actual, predicted} records or metric mappings.

    Reports mean and spread (standard deviation by default) for MAE, RMSE and MAPE.
    """
    if mae_spread not in {"std", "range", "iqr"}:
        raise ValueError("mae_spread must be 'std', 'range' or 'iqr'.")
    rows = []
    for i, item in enumerate(split_results):
        if "actual" in item and "predicted" in item:
            metrics = calculate_all_metrics(item["actual"], item["predicted"])
        elif "metrics" in item:
            metrics = item["metrics"]
        else:
            metrics = item
        row = {"split": item.get("split", f"split_{i + 1}")}
        row.update({k: float(metrics[k]) for k in ("MAE", "RMSE", "MAPE (%)") if k in metrics})
        rows.append(row)
    if not rows:
        raise ValueError("At least one split result is required.")
    frame = pd.DataFrame(rows)
    if "MAE" not in frame:
        raise ValueError("Each split must provide MAE or actual/predicted values.")
    values = frame["MAE"].to_numpy(dtype=float)
    spread = (float(np.std(values, ddof=1)) if len(values) > 1 else 0.0) if mae_spread == "std" else (
        float(np.ptp(values)) if mae_spread == "range" else float(np.percentile(values, 75) - np.percentile(values, 25)))
    summary = {"n_splits": len(frame), "MAE_mean": float(np.mean(values)),
               "MAE_std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
               "MAE_spread": spread, "MAE_spread_method": mae_spread}
    for metric in ("RMSE", "MAPE (%)"):
        if metric in frame:
            summary[f"{metric}_mean"] = float(frame[metric].mean())
            summary[f"{metric}_std"] = float(frame[metric].std(ddof=1)) if len(frame) > 1 else 0.0
    return frame, summary

def evaluate_splits(config, splits):
    """Fit and score config on (train, validation) pairs; returns per-split results and summary."""
    from ts_forecasting.experiments.runner import fit_model, forecast_with
    results = []
    for index, (train, validation) in enumerate(splits, 1):
        model, scaler, _, _ = fit_model(config, train)
        forecast = forecast_with(config, train, model, scaler)
        actual = validation.set_index("date")["value"].reindex(forecast["date"])
        valid = actual.notna()
        if not valid.any():
            raise ValueError(f"Split {index} has no validation dates overlapping the forecast horizon.")
        results.append({"split": f"split_{index}", "actual": actual[valid].to_numpy(),
                        "predicted": forecast.loc[valid, "predicted_value"].to_numpy()})
    _, summary = summarize_split_metrics(results)
    return results, summary
