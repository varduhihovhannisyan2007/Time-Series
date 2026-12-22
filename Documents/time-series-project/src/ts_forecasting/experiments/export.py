import json
from pathlib import Path

import pandas as pd
import yaml

from ts_forecasting.utils.paths import reserve_unique_file

FORMATS = ("csv", "json", "xlsx")


def resolve_run(run, root):
    """Run folder from a path, a folder name inside root, or 'latest'."""
    if Path(run).is_dir():
        return Path(run)
    root = Path(root)
    if str(run) == "latest":
        done = sorted(p for p in root.glob("*") if (p / "forecast.csv").is_file())
        if not done:
            raise FileNotFoundError(f"No finished runs found in {root}")
        return done[-1]
    if (root / run).is_dir():
        return root / run
    raise FileNotFoundError(f"Run folder not found: {run}")


def read_config(run_dir):
    """Config of an experiment run (config.yaml) or an upload run (config.json)."""
    yaml_path = Path(run_dir) / "config.yaml"
    if yaml_path.is_file():
        return yaml.safe_load(yaml_path.read_text("utf-8"))
    return json.loads((Path(run_dir) / "config.json").read_text("utf-8"))


def export_run(run_dir, fmt="csv", out_dir=None):
    """Export a finished run as csv, json or xlsx; never overwrites a file."""
    if fmt not in FORMATS:
        raise ValueError(f"Unsupported format {fmt!r}. Choose from {FORMATS}.")
    run_dir = Path(run_dir)
    if not (run_dir / "forecast.csv").is_file():
        raise FileNotFoundError(f"{run_dir} has no forecast.csv; not a finished run.")

    forecast = pd.read_csv(run_dir / "forecast.csv")
    metrics = json.loads((run_dir / "metrics.json").read_text("utf-8"))
    config = read_config(run_dir)
    importance_path = run_dir / "importance" / "feature_importance.csv"
    importance = pd.read_csv(importance_path) if importance_path.is_file() else None

    target = reserve_unique_file(
        Path(out_dir or run_dir / "exports") / f"{run_dir.name}.{fmt}"
    )
    if fmt == "csv":
        forecast.to_csv(target, index=False)
    elif fmt == "json":
        payload = {"run": run_dir.name, "config": config, "metrics": metrics,
                   "forecast": json.loads(forecast.to_json(orient="records"))}
        if importance is not None:
            payload["importance"] = json.loads(importance.to_json(orient="records"))
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    else:
        with pd.ExcelWriter(target, engine="openpyxl") as writer:
            forecast.to_excel(writer, sheet_name="forecast", index=False)
            pd.DataFrame(list(metrics.items()), columns=["metric", "value"]).to_excel(
                writer, sheet_name="metrics", index=False)
            pd.DataFrame(
                [(k, json.dumps(v)) for k, v in config.items()],
                columns=["setting", "value"],
            ).to_excel(writer, sheet_name="config", index=False)
            if importance is not None:
                importance.to_excel(writer, sheet_name="importance", index=False)
    return target
