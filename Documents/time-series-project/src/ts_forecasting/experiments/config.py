from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

APPROACHES = {"features", "windowed"}

ALLOWED_PARAMS = {
    "random_forest": {
        "n_estimators",
        "max_depth",
        "min_samples_leaf",
        "random_state",
    },
    "gradient_boosting": {
        "n_estimators",
        "learning_rate",
        "max_depth",
        "random_state",
    },
}


@dataclass
class RunConfig:
    """Everything needed to reproduce one forecasting run."""

    name: str
    approach: str = "features"
    model: str = "random_forest"
    horizon: int = 84
    window_size: int = 28
    params: dict = field(default_factory=dict)
    train_path: str = "data/raw/dataset_E_train.csv"
    val_path: str = "data/raw/dataset_E_val.csv"
    seed: int = 42

    def validate(self) -> None:
        if self.approach not in APPROACHES:
            raise ValueError(f"{self.name}: unknown approach {self.approach!r}")

        if self.model not in ALLOWED_PARAMS:
            raise ValueError(f"{self.name}: unknown model {self.model!r}")

        sizes = {"horizon": self.horizon, "window_size": self.window_size}
        for key, value in sizes.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{self.name}: {key} must be a positive integer")

        unknown = set(self.params) - ALLOWED_PARAMS[self.model]
        if unknown:
            raise ValueError(
                f"{self.name}: unsupported params for {self.model}: {sorted(unknown)}"
            )

    def config_hash(self) -> str:
        """Short fingerprint of the settings; the name is not part of it."""
        data = asdict(self)
        data.pop("name")
        payload = json.dumps(data, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:8]


def load_configs(path: str | Path) -> list[RunConfig]:
    """Read an experiments file and return validated run configurations."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    if not isinstance(raw, dict) or not raw.get("runs"):
        raise ValueError("The experiments file must contain a non-empty 'runs' list.")

    defaults = raw.get("defaults") or {}
    model_defaults = raw.get("model_defaults") or {}
    configs = []
    names = set()

    for run in raw["runs"]:
        merged = {**defaults, **run}
        model = merged.get("model", "random_forest")
        merged["params"] = {
            **(model_defaults.get(model) or {}),
            **(run.get("params") or {}),
        }

        config = RunConfig(**merged)
        config.validate()

        if config.name in names:
            raise ValueError(f"Duplicate run name: {config.name!r}")
        names.add(config.name)

        configs.append(config)

    return configs


def load_run_config(path: str | Path) -> RunConfig:
    """Read the config.yaml saved inside a finished run folder."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    config = RunConfig(**raw)
    config.validate()
    return config
