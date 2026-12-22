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
from ts_forecasting.models.sklearn_models import (
    create_gradient_boosting,
    create_random_forest,
)
from ts_forecasting.preprocessing.pipeline import prepare_training_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_train.csv"

RESULTS_PATH = PROJECT_ROOT / "artifacts" / "metrics" / "model_comparison_cv.csv"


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


def calculate_metrics(actual, predictions):

    mae = mean_absolute_error(actual, predictions)

    rmse = np.sqrt(mean_squared_error(actual, predictions))

    mape = mean_absolute_percentage_error(actual, predictions) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE (%)": mape,
    }


def main():

    data = load_dataset(TRAIN_PATH)

    print("Dataset loaded successfully.")
    print(f"Total observations: {len(data)}")

    splitter = TimeSeriesSplit(n_splits=3, test_size=28)

    model_factories = {
        "Random Forest": create_random_forest,
        "Gradient Boosting": create_gradient_boosting,
    }

    results = []

    for fold, (train_indices, val_indices) in enumerate(splitter.split(data), start=1):
        train_fold = data.iloc[train_indices].copy()
        val_fold = data.iloc[val_indices].copy()

        X_train, y_train = prepare_training_data(train_fold)

        historical_values = train_fold["value"].tolist()
        future_dates = val_fold["date"].tolist()

        actual_values = val_fold["value"].to_numpy()

        print("\n" + "=" * 55)
        print(f"FOLD {fold}")
        print("=" * 55)

        print(f"Training observations: {len(train_fold)}")
        print(f"Validation observations: {len(val_fold)}")

        for model_name, model_factory in model_factories.items():
            model = model_factory()

            model.fit(X_train, y_train)

            predictions = predict_recursive(model, historical_values, future_dates)

            metrics = calculate_metrics(actual_values, predictions)

            results.append(
                {
                    "Fold": fold,
                    "Model": model_name,
                    "Training observations": len(train_fold),
                    "Validation observations": len(val_fold),
                    **metrics,
                }
            )

            print(f"\n{model_name}")
            print(f"MAE: {metrics['MAE']:.4f}")
            print(f"RMSE: {metrics['RMSE']:.4f}")
            print(f"MAPE: {metrics['MAPE (%)']:.4f}%")

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 65)
    print("TIME SERIES CROSS-VALIDATION MODEL COMPARISON")
    print("=" * 65)

    print(results_df.to_string(index=False))

    print("\n" + "=" * 65)
    print("AVERAGE METRICS BY MODEL")
    print("=" * 65)

    average_results = (
        results_df.groupby("Model")[["MAE", "RMSE", "MAPE (%)"]]
        .mean()
        .sort_values("MAE")
    )

    print(average_results.to_string())

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(RESULTS_PATH, index=False)

    print(f"\nResults saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
