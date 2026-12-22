from pathlib import Path

import joblib

from ts_forecasting.data.loader import load_dataset
from ts_forecasting.data.validation import validate_time_series
from ts_forecasting.models.sklearn_models import create_random_forest
from ts_forecasting.preprocessing.pipeline import prepare_training_data
from ts_forecasting.utils.reproducibility import set_global_seed

# 1. Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_train.csv"

# Tuned model will be saved separately
MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "random_forest_tuned.joblib"


def main():

    set_global_seed(42)

    # 2. Load training dataset
    train_data = load_dataset(TRAIN_PATH)

    print("Training dataset loaded successfully.")
    print(f"Number of rows: {len(train_data)}")

    # 3. Validate dataset
    validation_result = validate_time_series(train_data)

    print("\nDataset validation:")
    print(validation_result)

    # 4. Prepare features and target
    X_train, y_train = prepare_training_data(train_data)

    print("\nTraining data prepared.")
    print(f"X shape: {X_train.shape}")
    print(f"y shape: {y_train.shape}")

    # 5. Create optimized Random Forest model
    model = create_random_forest(
        n_estimators=200, max_depth=10, min_samples_leaf=4, random_state=42
    )

    # 6. Train the model
    model.fit(X_train, y_train)

    print("\nOptimized Random Forest model trained successfully.")

    # 7. Create directory for saving the model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 8. Save trained model
    joblib.dump(model, MODEL_PATH)

    print(f"\nOptimized model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
