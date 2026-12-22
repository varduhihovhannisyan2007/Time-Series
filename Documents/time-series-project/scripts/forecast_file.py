import argparse
from pathlib import Path

from ts_forecasting.prediction.upload_forecast import read_upload, run_upload

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Forecast a new CSV file.")
    parser.add_argument("csv", help="File with date, value, feature_1, feature_2.")
    parser.add_argument("--approach", choices=["windowed", "features"],
                        default="windowed")
    parser.add_argument("--horizon", type=int, default=28)
    parser.add_argument("--window-size", type=int, default=28)
    args = parser.parse_args()

    data = read_upload(args.csv)
    run_dir, forecast, metrics = run_upload(
        data, Path(args.csv).name, args.approach, args.horizon, args.window_size
    )
    print(forecast.head(10).to_string(index=False))
    shown = {k: round(float(v), 3) for k, v in metrics.items()}
    print(f"\nBacktest metrics: {shown or 'not enough data'}")
    print(f"Saved in: {run_dir.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
