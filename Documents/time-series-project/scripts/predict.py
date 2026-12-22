from pathlib import Path

import joblib
import pandas as pd

from ts_forecasting.data.loader import load_dataset
from ts_forecasting.prediction.predictor import predict_feature_based

# 1. Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_train.csv"
VAL_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_val.csv"

# CHANGED: Use the tuned model trained by scripts/train.py
MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "random_forest_tuned.joblib"

PREDICTIONS_PATH = (
    PROJECT_ROOT / "artifacts" / "metrics" / "random_forest_predictions.csv"
)


# 2. Main function
def main():

    # Load training data
    train_data = load_dataset(TRAIN_PATH)

    # Load only dates from validation data
    validation_dates = pd.read_csv(
        VAL_PATH,
        usecols=["date"],
        parse_dates=["date"],
    )

    # Load trained model
    model = joblib.load(MODEL_PATH)

    print("Tuned Random Forest model loaded successfully.")

    # CHANGED: Use the shared, validated forecasting function
    results = predict_feature_based(
        model=model,
        historical_data=train_data,
        future_dates=validation_dates["date"],
    )

    # Save predictions
    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(PREDICTIONS_PATH, index=False)

    print("\nForecasting completed successfully.")
    print(f"Number of predictions: {len(results)}")
    print("\nFirst 10 predictions:")
    print(results.head(10))

    print(f"\nPredictions saved to: {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
