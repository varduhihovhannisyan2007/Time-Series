"""Batch forecast all CSV files in a folder or a single CSV."""
import argparse
from pathlib import Path
from ts_forecasting.prediction.batch import run_batch

def main():
    parser = argparse.ArgumentParser(description="Forecast one CSV or a folder of CSV files.")
    parser.add_argument("source", help="CSV file or folder containing CSV files")
    parser.add_argument("--approach", choices=["windowed", "features"], default="windowed")
    parser.add_argument("--horizon", type=int, default=28)
    parser.add_argument("--window-size", type=int, default=28)
    parser.add_argument("--recursive", action="store_true", help="Search nested folders too")
    parser.add_argument("--output-root", default=".")
    args = parser.parse_args()
    results = run_batch(args.source, args.approach, args.horizon, args.window_size,
                        args.output_root, args.recursive)
    for item in results:
        print(f"{item['file']}: {item['run_dir']} | metrics={item['metrics']}")
    print(f"Processed {len(results)} file(s).")

if __name__ == "__main__":
    main()
