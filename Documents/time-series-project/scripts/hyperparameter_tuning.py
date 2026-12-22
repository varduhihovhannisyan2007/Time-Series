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

from ts_forecasting.data.loader import load_dataset
from ts_forecasting.features.time_features import create_time_features
from ts_forecasting.models.sklearn_models import create_random_forest
from ts_forecasting.preprocessing.pipeline import prepare_training_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_train.csv"

RESULTS_PATH = (
    PROJECT_ROOT / "artifacts" / "metrics" / "hyperparameter_tuning_results.csv"
)


FEATURE_COLUMNS = [
    "day_of_week",
    "day_of_month",
    "month",
    "day_of_year",
    "is_weekend",
    "lag_1",
    "lag_7",
    "lag_28",
]


def predict_recursive(model, historical_values, future_dates):

    history = list(historical_values)
    predictions = []

    for current_date in future_dates:
        date_data = pd.DataFrame({"date": [current_date]})

        date_features = create_time_features(date_data)

        date_features["lag_1"] = history[-1]
        date_features["lag_7"] = history[-7]
        date_features["lag_28"] = history[-28]

        X = date_features[FEATURE_COLUMNS]

        prediction = model.predict(X)[0]

        predictions.append(prediction)
        history.append(prediction)

    return predictions


def evaluate_parameters(data, parameters, splitter):

    fold_results = []

    for train_indices, val_indices in splitter.split(data):
        train_fold = data.iloc[train_indices].copy()
        val_fold = data.iloc[val_indices].copy()

        X_train, y_train = prepare_training_data(train_fold)

        model = create_random_forest(**parameters)

        model.fit(X_train, y_train)

        predictions = predict_recursive(
            model, train_fold["value"].tolist(), val_fold["date"].tolist()
        )

        actual = val_fold["value"].to_numpy()

        mae = mean_absolute_error(actual, predictions)

        rmse = np.sqrt(mean_squared_error(actual, predictions))

        mape = mean_absolute_percentage_error(actual, predictions) * 100

        fold_results.append(
            {
                "MAE": mae,
                "RMSE": rmse,
                "MAPE (%)": mape,
            }
        )

    return {
        "Mean MAE": np.mean([r["MAE"] for r in fold_results]),
        "Mean RMSE": np.mean([r["RMSE"] for r in fold_results]),
        "Mean MAPE (%)": np.mean([r["MAPE (%)"] for r in fold_results]),
    }


def main():

    data = load_dataset(TRAIN_PATH)

    print("Dataset loaded successfully.")
    print(f"Total observations: {len(data)}")

    n_estimators_values = [100, 200]
    max_depth_values = [5, 10, None]
    min_samples_leaf_values = [1, 2, 4]

    parameter_combinations = list(
        product(n_estimators_values, max_depth_values, min_samples_leaf_values)
    )

    splitter = TimeSeriesSplit(n_splits=3, test_size=28)

    results = []

    print(f"\nTotal parameter combinations: {len(parameter_combinations)}")
    print("Starting hyperparameter tuning...\n")

    for number, (n_estimators, max_depth, min_samples_leaf) in enumerate(
        parameter_combinations, start=1
    ):
        parameters = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "random_state": 42,
        }

        metrics = evaluate_parameters(data, parameters, splitter)

        result = {
            **parameters,
            **metrics,
        }

        results.append(result)

        print(
            f"Combination {number}/{len(parameter_combinations)} | "
            f"MAE: {metrics['Mean MAE']:.4f} | "
            f"RMSE: {metrics['Mean RMSE']:.4f} | "
            f"MAPE: {metrics['Mean MAPE (%)']:.4f}%"
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(by="Mean MAE", ascending=True)

    print("\n" + "=" * 65)
    print("HYPERPARAMETER TUNING RESULTS")
    print("=" * 65)

    print(results_df.to_string(index=False))

    best_result = results_df.iloc[0]

    print("\nBEST PARAMETERS")
    print(f"n_estimators: {int(best_result['n_estimators'])}")
    print(f"max_depth: {best_result['max_depth']}")
    print(f"min_samples_leaf: {int(best_result['min_samples_leaf'])}")
    print(f"Mean MAE: {best_result['Mean MAE']:.4f}")
    print(f"Mean RMSE: {best_result['Mean RMSE']:.4f}")
    print(f"Mean MAPE: {best_result['Mean MAPE (%)']:.4f}%")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(RESULTS_PATH, index=False)

    print(f"\nResults saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()

