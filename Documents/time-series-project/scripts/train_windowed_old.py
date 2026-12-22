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

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_train.csv"

MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / "random_forest_windowed_old.joblib"
)

SCALER_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / "window_scaler_old.joblib"
)


def main():

    set_global_seed(42)

    train_data = load_dataset(TRAIN_PATH)

    print("Training dataset loaded successfully.")
    print(f"Number of observations: {len(train_data)}")

    validation_result = validate_time_series(train_data)

    print("\nDataset validation:")
    print(validation_result)

    X_train, y_train = create_sliding_windows(
        train_data["value"],
        window_size=28,
    )

    print("\nSliding windows created successfully.")
    print(f"X shape: {X_train.shape}")
    print(f"y shape: {y_train.shape}")

    scaler, X_train_scaled = fit_feature_scaler(X_train)

    print("\nFeature normalization completed.")

    # OLD PARAMETERS
    model = create_random_forest(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=4,
        random_state=42,
    )

    model.fit(X_train_scaled, y_train)

    print("\nOld Windowed Random Forest trained successfully.")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    print("\nOld model and scaler saved successfully.")
    print(f"Model: {MODEL_PATH}")
    print(f"Scaler: {SCALER_PATH}")


if __name__ == "__main__":
    main()
