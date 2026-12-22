
from pathlib import Path

import joblib
import pandas as pd

from ts_forecasting.data.loader import load_dataset
from ts_forecasting.evaluation.metrics import calculate_all_metrics
from ts_forecasting.evaluation.validation import validate_predictions
from ts_forecasting.models.baselines import (
    moving_average_forecast,
    naive_forecast,
    seasonal_naive_forecast,
)
from ts_forecasting.prediction.predictor import (
    predict_feature_based,
    predict_future,
)
from ts_forecasting.visualization.plots import (
    plot_model_comparison,
    plot_multiple_model_residuals,
    plot_residual_autocorrelation,  # NEW
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_train.csv"
VAL_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_val.csv"

MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"
METRICS_DIR = PROJECT_ROOT / "artifacts" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

FEATURE_MODEL_PATH = MODEL_DIR / "random_forest_tuned.joblib"

OLD_WINDOWED_MODEL_PATH = MODEL_DIR / "random_forest_windowed_old.joblib"
OLD_WINDOWED_SCALER_PATH = MODEL_DIR / "window_scaler_old.joblib"

NEW_WINDOWED_MODEL_PATH = MODEL_DIR / "random_forest_windowed.joblib"
NEW_WINDOWED_SCALER_PATH = MODEL_DIR / "window_scaler.joblib"







def evaluate_predictions(actual, predicted):
    validate_predictions(actual, predicted)
    return calculate_all_metrics(actual, predicted)


def main():

    # 1. Load datasets
    train = load_dataset(TRAIN_PATH)
    val = load_dataset(VAL_PATH)

    historical_values = train["value"].tolist()
    actual_values = val["value"].to_numpy()
    future_dates = val["date"].tolist()

    horizon = len(val)

    print("Datasets loaded successfully.")
    print(f"Training observations: {len(train)}")
    print(f"Validation observations: {horizon}")

    # 2. Load all three Random Forest models
    feature_model = joblib.load(FEATURE_MODEL_PATH)

    old_windowed_model = joblib.load(OLD_WINDOWED_MODEL_PATH)
    old_windowed_scaler = joblib.load(OLD_WINDOWED_SCALER_PATH)

    new_windowed_model = joblib.load(NEW_WINDOWED_MODEL_PATH)
    new_windowed_scaler = joblib.load(NEW_WINDOWED_SCALER_PATH)

    print("\nAll three Random Forest models loaded successfully.")

    # 3. Generate predictions
    predictions = {}

    # Use the shared forecasting function
    feature_predictions = predict_feature_based(
        model=feature_model,
        historical_data=train,
        future_dates=future_dates,
    )

    predictions["Feature-based Random Forest"] = (
        feature_predictions["predicted_value"].tolist()
   )

    predictions["Old Windowed Random Forest"] = predict_future(
        old_windowed_model,
        old_windowed_scaler,
        train,
        horizon=horizon,
        window_size=28,
    )["predicted_value"].tolist()

    predictions["Tuned Windowed Random Forest"] = predict_future(
        new_windowed_model,
        new_windowed_scaler,
        train,
        horizon=horizon,
        window_size=28,
    )["predicted_value"].tolist()

    # 4. Generate baseline predictions
    predictions["Naive"] = naive_forecast(historical_values, horizon)

    predictions["Seasonal Naive"] = seasonal_naive_forecast(
        historical_values,
        horizon,
        seasonal_period=7,
    )

    predictions["Moving Average"] = moving_average_forecast(
        historical_values,
        horizon,
        window=7,
    )

    # 5. Calculate evaluation metrics
    results = []

    for model_name, predicted_values in predictions.items():

        metrics = evaluate_predictions(actual_values, predicted_values)

        results.append(
            {
                "Model": model_name,
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "MAPE (%)": metrics["MAPE (%)"],
            }
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="MAE",
    ).reset_index(drop=True)

    # 6. Display comparison
    print("\n" + "=" * 75)
    print("FINAL COMPARISON OF ALL FORECASTING MODELS")
    print("=" * 75)

    print(results_df.to_string(index=False))

    # 7. Save evaluation metrics
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    results_path = METRICS_DIR / "all_models_comparison.csv"

    results_df.to_csv(results_path, index=False)

    print(f"\nComparison results saved to: {results_path}")

    
    # 8. Save predictions from all six forecasting models
    predictions_df = pd.DataFrame(
        {
            "date": val["date"].to_numpy(),
            **predictions,
        }
    )

    predictions_path = METRICS_DIR / "all_models_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)

    print(f"All model predictions saved to: {predictions_path}")

        # 12. Analyze feature-based model errors by weekday

    weekday_analysis = pd.DataFrame(
        {
            "date": pd.to_datetime(val["date"]),
            "actual": val["value"].to_numpy(),
            "predicted": predictions["Feature-based Random Forest"],
        }
    )

    weekday_analysis["residual"] = (
        weekday_analysis["actual"] - weekday_analysis["predicted"]
    )

    weekday_analysis["weekday"] = (
        weekday_analysis["date"].dt.day_name()
    )

    weekday_results = (
        weekday_analysis.groupby("weekday")
        .agg(
            Mean_Residual=("residual", "mean"),
            MAE=("residual", lambda x: x.abs().mean()),
            Count=("residual", "count"),
        )
        .reindex(
            [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ]
        )
    )

    print("\nFeature-based Random Forest: Weekday Error Analysis")
    print("=" * 65)
    print(weekday_results.round(4).to_string())
        


        # 13. Analyze feature-based model errors by month

    monthly_analysis = pd.DataFrame(
        {
            "date": pd.to_datetime(val["date"]),
            "actual": val["value"].to_numpy(),
            "predicted": predictions["Feature-based Random Forest"],
        }
    )

    monthly_analysis["residual"] = (
        monthly_analysis["actual"] - monthly_analysis["predicted"]
    )

    monthly_analysis["month"] = (
        monthly_analysis["date"].dt.month_name()
    )

    monthly_results = (
        monthly_analysis.groupby("month")
        .agg(
            Mean_Residual=("residual", "mean"),
            MAE=("residual", lambda x: x.abs().mean()),
            Count=("residual", "count"),
        )
    )

    print("\nFeature-based Random Forest: Monthly Error Analysis")
    print("=" * 65)
    print(monthly_results.round(4).to_string())
        # 14. Analyze model errors by value level

    value_analysis = pd.DataFrame(
        {
            "date": pd.to_datetime(val["date"]),
            "actual": val["value"].to_numpy(),
            "predicted": predictions["Feature-based Random Forest"],
        }
    )

    value_analysis["residual"] = (
        value_analysis["actual"] - value_analysis["predicted"]
    )

    value_analysis["value_level"] = pd.qcut(
        value_analysis["actual"],
        q=3,
        labels=["Low Value", "Medium Value", "High Value"],
    )

    value_results = (
        value_analysis.groupby("value_level", observed=False)
        .agg(
            Mean_Residual=("residual", "mean"),
            MAE=("residual", lambda x: x.abs().mean()),
            Mean_Actual=("actual", "mean"),
            Mean_Predicted=("predicted", "mean"),
            Count=("residual", "count"),
        )
    )

    print("\nFeature-based Random Forest: Value Level Error Analysis")
    print("=" * 75)
    print(value_results.round(4).to_string())
        # 15. Analyze prediction errors based on daily value changes

    change_analysis = pd.DataFrame(
        {
            "date": pd.to_datetime(val["date"]),
            "actual": actual_values,
            "predicted": predictions["Feature-based Random Forest"],
        }
    )

    # Include the final training observation as the previous day's value
    previous_actual = [
        historical_values[-1],
        *actual_values[:-1],
    ]

    change_analysis["daily_value_change"] = (
        change_analysis["actual"] - previous_actual
    )

    # Magnitude of daily value change, regardless of direction
    change_analysis["absolute_value_change"] = (
        change_analysis["daily_value_change"].abs()
    )

    change_analysis["residual"] = (
        change_analysis["actual"] - change_analysis["predicted"]
    )
 
    change_analysis["absolute_error"] = (
        change_analysis["residual"].abs()
    )

    print("\nDaily Value Change and Prediction Error Analysis")
    print("=" * 75)

    
    # Display daily value changes and prediction errors
    display_columns = [
        "date",
        "daily_value_change",
        "actual",
        "predicted",
        "absolute_error",
    ]

    display_df = change_analysis[display_columns].copy()

    numeric_columns = display_df.select_dtypes(include="number").columns
    display_df[numeric_columns] = display_df[numeric_columns].round(4)

    print(display_df.to_string(index=False))


    change_correlation = change_analysis[
        ["daily_value_change", "absolute_error"]
    ].corr().iloc[0, 1]

    print(
        "\nCorrelation between daily value change and absolute error:",
        round(change_correlation, 4),
    )
        # Correlation between absolute value change and absolute prediction error
    absolute_change_correlation = change_analysis[
        ["absolute_value_change", "absolute_error"]
    ].corr().iloc[0, 1]

    print(
        "\nCorrelation between absolute value change and absolute prediction error:",
        round(absolute_change_correlation, 4),
    )
        # Analyze prediction errors on increasing and decreasing value days

    increase_days = change_analysis[
        change_analysis["daily_value_change"] > 0
    ]

    decrease_days = change_analysis[
        change_analysis["daily_value_change"] < 0
    ]

    increase_mae = increase_days["absolute_error"].mean()
    decrease_mae = decrease_days["absolute_error"].mean()

    print("\nPrediction Error by Value Change Direction")
    print("=" * 75)

    print(f"Value increase days: {len(increase_days)}")
    print(f"MAE on increase days: {increase_mae:.4f}")

    print(f"\nValue decrease days: {len(decrease_days)}")
    print(f"MAE on decrease days: {decrease_mae:.4f}")

        # Analyze the largest 25% of daily value changes

    sharp_change_threshold = change_analysis[
        "absolute_value_change"
    ].quantile(0.75)

    sharp_increases = change_analysis[
        (change_analysis["daily_value_change"] > 0)
        & (
            change_analysis["absolute_value_change"]
            >= sharp_change_threshold
        )
    ]

    sharp_decreases = change_analysis[
        (change_analysis["daily_value_change"] < 0)
        & (
            change_analysis["absolute_value_change"]
            >= sharp_change_threshold
        )
    ]

    print("\nPrediction Error on Sharp Value Changes")
    print("=" * 75)

    print(
        f"Threshold for sharp changes: "
        f"{sharp_change_threshold:.4f}"
    )

    print("\nSharp increases:")
    print(f"Number of days: {len(sharp_increases)}")
    print(
        f"MAE: {sharp_increases['absolute_error'].mean():.4f}"
    )
    print(
        f"Mean residual: {sharp_increases['residual'].mean():.4f}"
    )

    print("\nSharp decreases:")
    print(f"Number of days: {len(sharp_decreases)}")
    print(
        f"MAE: {sharp_decreases['absolute_error'].mean():.4f}"
    )
    print(
        f"Mean residual: {sharp_decreases['residual'].mean():.4f}"
    )

        # Analyze sharp value changes by weekday

    sharp_changes = pd.concat(
        [
            sharp_increases.assign(change_type="Sharp Increase"),
            sharp_decreases.assign(change_type="Sharp Decrease"),
        ]
    ).copy()

    sharp_changes["weekday"] = (
        pd.to_datetime(sharp_changes["date"]).dt.day_name()
    )

    weekday_analysis = sharp_changes.groupby(
        ["change_type", "weekday"]
    ).agg(
        Count=("absolute_error", "count"),
        MAE=("absolute_error", "mean"),
        Mean_Residual=("residual", "mean"),
    ).round(4)

    print("\nSharp Value Changes: Error Analysis by Weekday")
    print("=" * 75)
    print(weekday_analysis.to_string())


    # 9. Create comparison plot
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plot_model_comparison(
        actual_data=val,
        predictions=predictions_df,
        save_path=FIGURES_DIR / "all_models_comparison.png",
    )

    # 10. Compare residuals from all three Random Forest models
    plot_multiple_model_residuals(
        actual_data=val,
        predictions=predictions_df,
        save_path=FIGURES_DIR / "all_models_residual_analysis.png",
    )

    # 11. Analyze residual autocorrelation
    plot_residual_autocorrelation(
        actual_data=val,
        predictions=predictions_df,
        save_path=FIGURES_DIR / "residual_autocorrelation.png",
    )
    

    print("\nAll model comparisons completed successfully.")

    # 10. Identify the best model
    best_model = results_df.iloc[0]

    print("\nBest model according to validation MAE:")
    print(best_model.to_string())


if __name__ == "__main__":
    main()

