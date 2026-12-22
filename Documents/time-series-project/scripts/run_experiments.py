import argparse
from pathlib import Path

from ts_forecasting.experiments.config import load_configs
from ts_forecasting.experiments.runner import DEFAULT_OUT_ROOT, run_all
from ts_forecasting.history.run_history import DEFAULT_DB

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Run several forecasting configs.")
    parser.add_argument(
        "--config", default=str(PROJECT_ROOT / "configs" / "experiments.yaml")
    )
    parser.add_argument("--out", default=str(PROJECT_ROOT / DEFAULT_OUT_ROOT))
    parser.add_argument("--history", default=str(PROJECT_ROOT / DEFAULT_DB),
                        help="History database (default: the project database).")
    args = parser.parse_args()

    summary = run_all(load_configs(args.config), args.out, args.history)

    print(summary.to_string(index=False))
    print(f"\nRun folders saved under: {args.out}")
    print(f"Recorded in history: {args.history}")


if __name__ == "__main__":
    main()
