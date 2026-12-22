from pathlib import Path

import joblib
import pandas as pd

from ts_forecasting.data.loader import load_dataset
from ts_forecasting.evaluation.metrics import calculate_all_metrics
from ts_forecasting.models.baselines import moving_average_forecast
from ts_forecasting.prediction.predictor import predict_future
from ts_forecasting.visualization.plots import (
    plot_actual_vs_predicted,
    plot_residual_analysis,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_train.csv"
VAL_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_val.csv"

MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "random_forest_windowed.joblib"

SCALER_PATH = PROJECT_ROOT / "artifacts" / "models" / "window_scaler.joblib"

OUTPUT_PATH = PROJECT_ROOT / "artifacts" / "metrics" / "windowed_evaluation_results.csv"
FORECAST_PLOT_PATH = (
    PROJECT_ROOT / "reports" / "figures" / "windowed_actual_vs_predicted.png"
)

RESIDUAL_PLOT_PATH = (
    PROJECT_ROOT / "reports" / "figures" / "windowed_residual_analysis.png"
)


def main():
    # 1. Load datasets
    train_data = load_dataset(TRAIN_PATH)
    val_data = load_dataset(VAL_PATH)

    print("Training and validation datasets loaded successfully.")
    print(f"Training observations: {len(train_data)}")
    print(f"Validation observations: {len(val_data)}")

    # 2. Load trained model and scaler
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    print("\nWindowed Random Forest model loaded.")
    print("StandardScaler loaded.")

    # 3. Generate predictions for the full validation period
    forecast = predict_future(
        model=model,
        scaler=scaler,
        historical_data=train_data,
        horizon=len(val_data),
        window_size=28,
    )

    # 4. Extract actual and predicted values
    y_true = val_data["value"].reset_index(drop=True)
    y_pred = forecast["predicted_value"].reset_index(drop=True)

    # 5. Calculate model evaluation metrics
    model_metrics = calculate_all_metrics(y_true, y_pred)

    # 6. Calculate baseline predictions
    last_value = train_data["value"].iloc[-1]

    naive_predictions = [last_value] * len(val_data)

    seasonal_predictions = [
        train_data["value"].iloc[-7 + (i % 7)] for i in range(len(val_data))
    ]

    moving_average_predictions = moving_average_forecast(
        train_data["value"].tolist(), len(val_data), window=7
    )

    naive_metrics = calculate_all_metrics(y_true, naive_predictions)

    seasonal_metrics = calculate_all_metrics(y_true, seasonal_predictions)

    moving_average_metrics = calculate_all_metrics(y_true, moving_average_predictions)

    # 7. Create comparison table
    results = pd.DataFrame(
        [
            {"model": "Windowed Random Forest", **model_metrics},
            {"model": "Naive", **naive_metrics},
            {"model": "Seasonal Naive", **seasonal_metrics},
            {"model": "Moving Average", **moving_average_metrics},
        ]
    )

    # 8. Display results
    print("\n84-day validation results:")
    print(results.to_string(index=False))

    # 9. Save results
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)
    # 10. Generate validation plots
    plot_actual_vs_predicted(
        actual_data=val_data,
        predictions=forecast,
        save_path=FORECAST_PLOT_PATH,
    )

    plot_residual_analysis(
        actual_data=val_data,
        predictions=forecast,
        save_path=RESIDUAL_PLOT_PATH,
    )

    print(f"\nEvaluation results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
