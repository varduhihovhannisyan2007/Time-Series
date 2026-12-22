from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from ts_forecasting.data.loader import load_dataset

# 1. Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_train.csv"

FORECAST_PATH = PROJECT_ROOT / "artifacts" / "metrics" / "future_forecast.csv"

OUTPUT_PATH = PROJECT_ROOT / "reports" / "figures" / "future_forecast.png"


def main():

    # 2. Load historical data
    historical_data = load_dataset(TRAIN_PATH)

    # 3. Load forecast results
    forecast_data = pd.read_csv(FORECAST_PATH)
    forecast_data["date"] = pd.to_datetime(forecast_data["date"])

    # 4. Create the figure
    plt.figure(figsize=(14, 6))

    # 5. Plot historical value
    plt.plot(
        historical_data["date"],
        historical_data["value"],
        label="Historical Value",
        linewidth=2,
    )

    # 6. Plot future predictions
    plt.plot(
        forecast_data["date"],
        forecast_data["predicted_value"],
        label="Forecasted Value",
        linestyle="--",
        linewidth=2,
    )

    # 7. Mark the beginning of the forecast period
    forecast_start = forecast_data["date"].iloc[0]

    plt.axvline(x=forecast_start, linestyle=":", linewidth=1.5, label="Forecast Start")

    # 8. Add chart information
    plt.title("Value Forecast: Historical Data and Future Predictions")
    plt.xlabel("Date")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    # 9. Save the figure
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")

    print(f"Forecast plot saved to: {OUTPUT_PATH}")

    plt.show()


if __name__ == "__main__":
    main()
