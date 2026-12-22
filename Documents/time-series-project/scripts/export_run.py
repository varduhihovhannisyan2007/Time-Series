import argparse
from pathlib import Path

from ts_forecasting.experiments.export import FORMATS, export_run, resolve_run
from ts_forecasting.experiments.runner import DEFAULT_OUT_ROOT

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Export forecast results of a run.")
    parser.add_argument("run", nargs="?", default="latest",
                        help="Run folder, a name inside --runs, or 'latest'.")
    parser.add_argument("--format", choices=FORMATS, default="csv")
    parser.add_argument("--runs", default=str(PROJECT_ROOT / DEFAULT_OUT_ROOT),
                        help="Where to look (use artifacts/forecast_runs for uploads).")
    parser.add_argument("--out", default=None, help="Default: <run>/exports")
    args = parser.parse_args()

    run_dir = resolve_run(args.run, args.runs)
    print(f"Exported: {export_run(run_dir, args.format, args.out)}")


if __name__ == "__main__":
    main()
