from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. Project paths

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_train.csv"
VAL_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_val.csv"

RESULTS_PATH = PROJECT_ROOT / "artifacts" / "metrics" / "ablation_results.csv"


# 2. Feature configurations

FEATURE_SETS = {
    "Model A - All Features": [
        "day_of_week",
        "day_of_month",
        "month",
        "day_of_year",
        "is_weekend",
        "lag_1",
        "lag_7",
        "lag_28",
    ],
    "Model B - Without lag_28": [
        "day_of_week",
        "day_of_month",
        "month",
        "day_of_year",
        "is_weekend",
        "lag_1",
        "lag_7",
    ],
    "Model C - Lag Features Only": [
        "lag_1",
        "lag_7",
        "lag_28",
    ],
}


# 3. Create time-based features


def create_features(data):
    result = data.copy()

    result["date"] = pd.to_datetime(result["date"])
    result["day_of_week"] = result["date"].dt.day_of_week
    result["day_of_month"] = result["date"].dt.day
    result["month"] = result["date"].dt.month
    result["day_of_year"] = result["date"].dt.day_of_year

    result["is_weekend"] = (result["day_of_week"] >= 5).astype(int)

    return result


# 4. Prepare training data


def prepare_training_data(train_data):

    data = create_features(train_data)

    data["lag_1"] = data["value"].shift(1)
    data["lag_7"] = data["value"].shift(7)
    data["lag_28"] = data["value"].shift(28)

    data = data.dropna().copy()

    return data


# 5. Create Random Forest model


def create_model():

    return RandomForestRegressor(
        n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
    )


# 6. Recursive forecasting


def predict_recursive(model, historical_values, future_dates, feature_columns):

    history = list(historical_values)
    predictions = []

    for current_date in future_dates:
        date_data = pd.DataFrame({"date": [current_date]})

        features = create_features(date_data)

        features["lag_1"] = history[-1]
        features["lag_7"] = history[-7]
        features["lag_28"] = history[-28]

        X = features[feature_columns]

        prediction = model.predict(X)[0]

        predictions.append(prediction)

        history.append(prediction)

    return predictions


# 7. Calculate evaluation metrics


def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = mean_squared_error(actual, predicted) ** 0.5

    mape = abs((actual - predicted) / actual).mean() * 100

    return mae, rmse, mape


# 8. Main experiment


def main():

    train_data = pd.read_csv(TRAIN_PATH, parse_dates=["date"])
    val_data = pd.read_csv(VAL_PATH, parse_dates=["date"])

    prepared_data = prepare_training_data(train_data)

    historical_values = train_data["value"].tolist()
    future_dates = val_data["date"].tolist()
    actual_values = val_data["value"]

    results = []

    for model_name, feature_columns in FEATURE_SETS.items():
        print(f"\nTraining {model_name}...")

        X_train = prepared_data[feature_columns]
        y_train = prepared_data["value"]

        model = create_model()

        model.fit(X_train, y_train)

        predictions = predict_recursive(
            model=model,
            historical_values=historical_values,
            future_dates=future_dates,
            feature_columns=feature_columns,
        )

        mae, rmse, mape = calculate_metrics(actual_values, pd.Series(predictions))

        results.append(
            {"Model": model_name, "MAE": mae, "RMSE": rmse, "MAPE (%)": mape}
        )

        print(f"MAE:  {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAPE: {mape:.4f}%")

    results_df = pd.DataFrame(results)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(RESULTS_PATH, index=False)

    print("\n" + "=" * 60)
    print("ABLATION STUDY RESULTS")
    print("=" * 60)

    print(results_df.to_string(index=False))

    print(f"\nResults saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
