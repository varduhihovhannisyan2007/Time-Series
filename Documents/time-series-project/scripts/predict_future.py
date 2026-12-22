from pathlib import Path

import joblib
import pandas as pd

from ts_forecasting.data.loader import load_dataset
from ts_forecasting.prediction.predictor import predict_future

# 1. Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_train.csv"
VAL_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_val.csv"

# NEW: Load the windowed model and its scaler
MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "random_forest_windowed.joblib"

SCALER_PATH = PROJECT_ROOT / "artifacts" / "models" / "window_scaler.joblib"

OUTPUT_PATH = PROJECT_ROOT / "artifacts" / "metrics" / "future_forecast_windowed.csv"


def main():

    # 2. Load historical data
    historical_data = pd.concat(
        [load_dataset(TRAIN_PATH), load_dataset(VAL_PATH)],
        ignore_index=True,
    )

    print("Historical data loaded successfully.")
    print(f"Historical observations: {len(historical_data)}")

    # 3. Load the trained model
    model = joblib.load(MODEL_PATH)

    # NEW: Load the fitted scaler
    scaler = joblib.load(SCALER_PATH)

    print("Windowed Random Forest model loaded successfully.")
    print("Preprocessing scaler loaded successfully.")

    # 4. Generate a 28-day forecast
    forecast = predict_future(
        model=model,
        scaler=scaler,
        historical_data=historical_data,
        horizon=28,
        window_size=28,
    )

    # 5. Save forecast results
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    forecast.to_csv(OUTPUT_PATH, index=False)

    # 6. Display results
    print("\nFuture value forecast:")
    print(forecast.to_string(index=False))

    print(f"\nForecast saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
