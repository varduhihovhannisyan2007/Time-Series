from pathlib import Path

import joblib
import pandas as pd

from ts_forecasting.data.loader import load_dataset
from ts_forecasting.evaluation.metrics import calculate_all_metrics
from ts_forecasting.evaluation.validation import validate_predictions
from ts_forecasting.models.baselines import (
    moving_average_forecast,
    naive_forecast,
    seasonal_naive_forecast,
)
from ts_forecasting.prediction.predictor import predict_feature_based
from ts_forecasting.visualization.plots import (
    plot_actual_vs_predicted,
    plot_feature_importance,
    plot_residual_analysis,
)

# 1. Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_train.csv"
VAL_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_val.csv"

OLD_MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "random_forest.joblib"
TUNED_MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "random_forest_tuned.joblib"

FIGURES_PATH = PROJECT_ROOT / "reports" / "figures"


# 2. Calculate evaluation metrics
def calculate_metrics(actual, predicted):

    validate_predictions(actual, predicted)

    metrics = calculate_all_metrics(actual, predicted)

    return (
        metrics["MAE"],
        metrics["RMSE"],
        metrics["MAPE (%)"],
    )


# 3. Evaluate all models
def evaluate_models(train, val, old_model, tuned_model):

    historical_values = train["value"].tolist()
    actual_values = val["value"].to_numpy()

    horizon = len(val)
    future_dates = val["date"]

    # Generate predictions using the shared forecasting function
    old_predictions = predict_feature_based(
        model=old_model,
        historical_data=train,
        future_dates=future_dates,
    )

    tuned_predictions = predict_feature_based(
        model=tuned_model,
        historical_data=train,
        future_dates=future_dates,
    )

    # Extract prediction values
    old_rf_predictions = old_predictions["predicted_value"].to_numpy()
    tuned_rf_predictions = tuned_predictions["predicted_value"].to_numpy()

    # Generate baseline predictions
    predictions = {
        "Naive": naive_forecast(historical_values, horizon),
        "Seasonal Naive": seasonal_naive_forecast(
            historical_values,
            horizon,
            seasonal_period=7,
        ),
        "Moving Average": moving_average_forecast(
            historical_values,
            horizon,
            window=7,
        ),
        "Random Forest": old_rf_predictions,
        "Tuned Random Forest": tuned_rf_predictions,
    }

    results = []

    for model_name, predicted_values in predictions.items():

        mae, rmse, mape = calculate_metrics(
            actual_values,
            predicted_values,
        )

        results.append(
            {
                "Model": model_name,
                "MAE": mae,
                "RMSE": rmse,
                "MAPE (%)": mape,
            }
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="MAE"
    ).reset_index(drop=True)

    return results_df, old_rf_predictions, tuned_rf_predictions


# 4. Main function
def main():

    # Load datasets
    train = load_dataset(TRAIN_PATH)
    val = load_dataset(VAL_PATH)

    print("Training observations:", len(train))
    print("Validation observations:", len(val))

    # Load trained models
    old_model = joblib.load(OLD_MODEL_PATH)
    tuned_model = joblib.load(TUNED_MODEL_PATH)

    print("\nBoth Random Forest models loaded successfully.")

    # Evaluate models
    print("\nEvaluating all models...\n")

    results, old_predictions, tuned_predictions = evaluate_models(
        train,
        val,
        old_model,
        tuned_model,
    )

    print("=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)

    print(results.to_string(index=False))

    # Create prediction DataFrame for the tuned model
    tuned_predictions_df = pd.DataFrame(
        {
            "date": val["date"],
            "predicted_value": tuned_predictions,
        }
    )

    # Save comparison results
    metrics_path = (
        PROJECT_ROOT
        / "artifacts"
        / "metrics"
        / "final_model_comparison.csv"
    )

    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(metrics_path, index=False)

    print(f"\nComparison results saved to: {metrics_path}")

    # Create figures directory
    FIGURES_PATH.mkdir(parents=True, exist_ok=True)

    # Plot tuned model predictions
    plot_actual_vs_predicted(
        actual_data=val,
        predictions=tuned_predictions_df,
        save_path=FIGURES_PATH / "actual_vs_predicted_tuned.png",
    )

    plot_residual_analysis(
        actual_data=val,
        predictions=tuned_predictions_df,
        save_path=FIGURES_PATH / "residual_analysis_tuned.png",
    )

    plot_feature_importance(
        model=tuned_model,
        feature_names=tuned_model.feature_names_in_,
        save_path=FIGURES_PATH / "feature_importance_tuned.png",
    )

    print("\nTuned model visualizations saved successfully.")


if __name__ == "__main__":
    main()
