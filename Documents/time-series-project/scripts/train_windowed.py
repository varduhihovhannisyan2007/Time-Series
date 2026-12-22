
from pathlib import Path

import joblib

from ts_forecasting.data.loader import load_dataset
from ts_forecasting.data.validation import validate_time_series
from ts_forecasting.models.sklearn_models import create_random_forest
from ts_forecasting.preprocessing.pipeline import (
    create_sliding_windows,
    fit_feature_scaler,
)
from ts_forecasting.utils.reproducibility import set_global_seed

# 1. Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_train.csv"

MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / "random_forest_windowed.joblib"
)

SCALER_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / "window_scaler.joblib"
)


def main():

    # 2. Set reproducibility seed
    set_global_seed(42)

    # 3. Load training data
    train_data = load_dataset(TRAIN_PATH)

    print("Training dataset loaded successfully.")
    print(f"Number of observations: {len(train_data)}")

    # 4. Validate time series
    validation_result = validate_time_series(train_data)

    print("\nDataset validation:")
    print(validation_result)

    # 5. Create 28-day sliding windows
    X_train, y_train = create_sliding_windows(
        train_data["value"],
        window_size=28,
    )

    print("\nSliding windows created successfully.")
    print(f"X shape before normalization: {X_train.shape}")
    print(f"y shape: {y_train.shape}")

    # 6. Fit scaler using training data only
    scaler, X_train_scaled = fit_feature_scaler(X_train)

    print("\nFeature normalization completed.")
    print(f"X shape after normalization: {X_train_scaled.shape}")

    # 7. Create optimized Random Forest model
    # UPDATED: Best parameters from windowed hyperparameter tuning
    model = create_random_forest(
        n_estimators=100,
        max_depth=None,
        min_samples_leaf=1,
        random_state=42,
    )

    # 8. Train model
    model.fit(X_train_scaled, y_train)

    print("\nOptimized Windowed Random Forest model trained successfully.")

    # 9. Create model directory
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 10. Save model and scaler separately
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    print("\nOptimized model and preprocessing scaler saved successfully.")
    print(f"Model path: {MODEL_PATH}")
    print(f"Scaler path: {SCALER_PATH}")


if __name__ == "__main__":
    main()
