
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)
from sklearn.model_selection import TimeSeriesSplit

from ts_forecasting.models.sklearn_models import create_random_forest
from ts_forecasting.prediction.predictor import predict_future
from ts_forecasting.preprocessing.pipeline import (
    create_sliding_windows,
    fit_feature_scaler,
)

# 1. Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_train.csv"
OUTPUT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "metrics"
    / "windowed_hyperparameter_tuning_results.csv"
)

WINDOW_SIZE = 28
FORECAST_HORIZON = 28


# 2. Load training data
data = pd.read_csv(DATA_PATH, parse_dates=["date"])
data = data.sort_values("date").reset_index(drop=True)


# 3. Define hyperparameter values
n_estimators_values = [100, 200]
max_depth_values = [5, 10, None]
min_samples_leaf_values = [1, 2, 4]

parameter_combinations = list(
    product(
        n_estimators_values,
        max_depth_values,
        min_samples_leaf_values,
    )
)


# 4. Create time-series cross-validation
splitter = TimeSeriesSplit(
    n_splits=3,
    test_size=FORECAST_HORIZON,
)


# 5. Evaluate one parameter combination
def evaluate_parameters(parameters):
    fold_results = []

    for fold_number, (train_indices, val_indices) in enumerate(
        splitter.split(data),
        start=1,
    ):
        train_fold = data.iloc[train_indices].copy()
        val_fold = data.iloc[val_indices].copy()

        # Create sliding windows using training data only
        X_train, y_train = create_sliding_windows(
            train_fold["value"].to_numpy(),
            window_size=WINDOW_SIZE,
        )

        # Fit scaler only on training windows
        scaler, X_train_scaled = fit_feature_scaler(X_train)

        # Create and train Random Forest
        model = create_random_forest(**parameters)
        model.fit(X_train_scaled, y_train)

        # Generate recursive forecasts for validation period
        forecast = predict_future(
            model=model,
            scaler=scaler,
            historical_data=train_fold,
            horizon=len(val_fold),
            window_size=WINDOW_SIZE,
        )

        # Compare predictions with actual values
        actual = val_fold["value"].to_numpy()
        predicted = forecast["predicted_value"].to_numpy()

        # Calculate evaluation metrics
        mae = mean_absolute_error(actual, predicted)

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        mape = mean_absolute_percentage_error(
            actual,
            predicted,
        ) * 100

        fold_results.append(
            {
                "fold": fold_number,
                "MAE": mae,
                "RMSE": rmse,
                "MAPE": mape,
            }
        )

    # Calculate average metrics across folds
    results = pd.DataFrame(fold_results)

    return {
        "Mean_MAE": results["MAE"].mean(),
        "Mean_RMSE": results["RMSE"].mean(),
        "Mean_MAPE": results["MAPE"].mean(),
    }


# 6. Test every hyperparameter combination
all_results = []

total_combinations = len(parameter_combinations)

for combination_number, (
    n_estimators,
    max_depth,
    min_samples_leaf,
) in enumerate(parameter_combinations, start=1):

    parameters = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "random_state": 42,
    }

    print(
        f"Testing combination "
        f"{combination_number}/{total_combinations}: "
        f"{parameters}"
    )

    metrics = evaluate_parameters(parameters)

    all_results.append(
        {
            **parameters,
            **metrics,
        }
    )


# 7. Sort results by Mean MAE
results_df = pd.DataFrame(all_results)

results_df = results_df.sort_values(
    by="Mean_MAE",
    ascending=True,
).reset_index(drop=True)


# 8. Save results
OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False,
)


# 9. Display the best configuration
print("\nHyperparameter tuning completed.")

print("\nTop 5 parameter combinations:")
print(results_df.head(5).to_string(index=False))

best_result = results_df.iloc[0]

print("\nBest parameters:")
print(f"n_estimators: {best_result['n_estimators']}")
print(f"max_depth: {best_result['max_depth']}")
print(f"min_samples_leaf: {best_result['min_samples_leaf']}")

print(f"\nBest Mean MAE: {best_result['Mean_MAE']:.4f}")
print(f"Best Mean RMSE: {best_result['Mean_RMSE']:.4f}")
print(f"Best Mean MAPE: {best_result['Mean_MAPE']:.4f}%")

print(f"\nResults saved to: {OUTPUT_PATH}")
