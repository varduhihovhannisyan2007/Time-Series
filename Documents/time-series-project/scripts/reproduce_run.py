import argparse
import os
import sys
from pathlib import Path

from ts_forecasting.experiments.export import resolve_run
from ts_forecasting.experiments.reproduce import reproduce_run
from ts_forecasting.experiments.runner import DEFAULT_OUT_ROOT
from ts_forecasting.prediction.upload_forecast import reproduce_upload_run

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(
        description="Re-run a finished run from its saved config and compare."
    )
    parser.add_argument("run", nargs="?", default="latest",
                        help="Run folder, a name inside --runs, or 'latest'.")
    parser.add_argument("--runs", default=str(PROJECT_ROOT / DEFAULT_OUT_ROOT),
                        help="Where to look (use artifacts/forecast_runs for uploads).")
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)  # configs store paths relative to the project root
    run_dir = resolve_run(args.run, args.runs)
    if (run_dir / "config.json").is_file():
        report = reproduce_upload_run(run_dir)
    else:
        report = reproduce_run(run_dir)

    print(f"Original : {report.original_dir}")
    if report.new_dir:
        print(f"Re-run   : {report.new_dir}")
    print(f"Max abs difference in forecast: {report.max_abs_diff:.3e}")
    for warning in report.warnings:
        print(f"WARNING: {warning}")
    print("REPRODUCED" if report.identical else "NOT IDENTICAL")
    sys.exit(0 if report.identical else 1)


if __name__ == "__main__":
    main()
