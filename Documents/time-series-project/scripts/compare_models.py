from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)

from ts_forecasting.data.loader import load_dataset
from ts_forecasting.features.time_features import create_time_features
from ts_forecasting.models.sklearn_models import (
    create_gradient_boosting,
    create_random_forest,
)
from ts_forecasting.preprocessing.pipeline import prepare_training_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_train.csv"
VAL_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_val.csv"

RESULTS_PATH = PROJECT_ROOT / "artifacts" / "metrics" / "model_comparison.csv"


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


def evaluate_model(model, X_train, y_train, train_data, val_data):

    model.fit(X_train, y_train)

    predictions = predict_recursive(
        model, train_data["value"].tolist(), val_data["date"].tolist()
    )

    actual = val_data["value"].to_numpy()

    mae = mean_absolute_error(actual, predictions)

    rmse = np.sqrt(mean_squared_error(actual, predictions))

    mape = mean_absolute_percentage_error(actual, predictions) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE (%)": mape,
    }


def main():

    train_data = load_dataset(TRAIN_PATH)
    val_data = load_dataset(VAL_PATH)

    X_train, y_train = prepare_training_data(train_data)

    print("Datasets loaded successfully.")
    print(f"Training observations: {len(train_data)}")
    print(f"Validation observations: {len(val_data)}")

    models = {
        "Random Forest": create_random_forest(),
        "Gradient Boosting": create_gradient_boosting(),
    }

    results = []

    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")

        metrics = evaluate_model(model, X_train, y_train, train_data, val_data)

        results.append({"Model": model_name, **metrics})

        print(f"MAE: {metrics['MAE']:.4f}")
        print(f"RMSE: {metrics['RMSE']:.4f}")
        print(f"MAPE: {metrics['MAPE (%)']:.4f}%")

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 55)
    print("MODEL COMPARISON RESULTS")
    print("=" * 55)

    print(results_df.to_string(index=False))

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(RESULTS_PATH, index=False)

    print(f"\nResults saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
