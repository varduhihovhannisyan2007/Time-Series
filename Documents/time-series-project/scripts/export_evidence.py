"""Export a run as an evidence ZIP or directory."""
import argparse
from ts_forecasting.experiments.export import resolve_run
from ts_forecasting.experiments.evidence import export_evidence

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="Run folder, run ID, or latest")
    parser.add_argument("--root", default="artifacts/forecast_runs")
    parser.add_argument("--output", default="evidence.zip")
    parser.add_argument("--directory", action="store_true")
    args = parser.parse_args()
    result = export_evidence(resolve_run(args.run, args.root), args.output, not args.directory)
    print(result)

if __name__ == "__main__":
    main()
