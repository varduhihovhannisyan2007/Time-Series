import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ts_forecasting.experiments.config import load_run_config
from ts_forecasting.experiments.provenance import file_sha256, library_versions
from ts_forecasting.experiments.runner import run_single


@dataclass
class ReproductionReport:
    original_dir: Path
    new_dir: Path | None
    identical: bool
    max_abs_diff: float
    warnings: list[str] = field(default_factory=list)


def library_warnings(old_versions):
    return [
        f"{name} version changed: {old_versions.get(name)} -> {version}"
        for name, version in library_versions().items()
        if old_versions.get(name) != version
    ]


def compare_forecasts(old, new, tolerance=1e-9):
    """Return (identical, max absolute difference) of two forecast tables."""
    if not pd.to_datetime(old["date"]).reset_index(drop=True).equals(
        pd.to_datetime(new["date"]).reset_index(drop=True)
    ):
        return False, float("inf")
    diff = np.abs(old["predicted_value"].to_numpy() - new["predicted_value"].to_numpy())
    return bool(diff.max() <= tolerance), float(diff.max())


def _data_warnings(original, config):
    warnings = []
    for key, path in (("train", config.train_path), ("val", config.val_path)):
        if not Path(path).is_file():
            warnings.append(f"{key} data file is missing: {path}")
        elif file_sha256(path) != original["data_sha256"][key]:
            warnings.append(f"{key} data file changed since the original run.")
    return warnings


def reproduce_run(run_dir, out_root=None, tolerance=1e-9):
    """Re-run an experiment from its saved config into a NEW folder and compare."""
    run_dir = Path(run_dir)
    config = load_run_config(run_dir / "config.yaml")
    env_path = run_dir / "environment.json"
    if env_path.is_file():
        env = json.loads(env_path.read_text(encoding="utf-8"))
        warnings = _data_warnings(env, config) + library_warnings(env["libraries"])
    else:
        warnings = ["No environment.json: data and library versions unchecked."]

    new_dir = run_single(config, out_root or run_dir.parent)
    identical, max_diff = compare_forecasts(
        pd.read_csv(run_dir / "forecast.csv"),
        pd.read_csv(new_dir / "forecast.csv"),
        tolerance,
    )
    return ReproductionReport(run_dir, new_dir, identical, max_diff, warnings)
