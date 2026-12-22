"""Build a combined Markdown or HTML report for a saved run."""
import argparse
from ts_forecasting.experiments.export import resolve_run
from ts_forecasting.experiments.report import build_report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="Run folder, run ID, or latest")
    parser.add_argument("--root", default="artifacts/forecast_runs")
    parser.add_argument("--format", choices=["md", "html"], default="md")
    parser.add_argument("--output")
    args = parser.parse_args()
    path = build_report(resolve_run(args.run, args.root), args.format, args.output)
    print(path)

if __name__ == "__main__":
    main()
