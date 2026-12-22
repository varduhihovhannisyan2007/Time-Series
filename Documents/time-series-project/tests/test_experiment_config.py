import pytest
import yaml

from ts_forecasting.experiments.config import (
    RunConfig,
    load_configs,
    load_run_config,
)


def write_yaml(path, data):
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_valid_config_passes_validation():
    RunConfig(name="ok", approach="windowed", window_size=14).validate()


@pytest.mark.parametrize(
    "changes",
    [
        {"approach": "magic"},
        {"model": "linear"},
        {"horizon": 0},
        {"window_size": -3},
        {"horizon": True},
        {"params": {"learning_rate": 0.1}},  # not a random forest setting
    ],
)
def test_invalid_config_is_rejected(changes):
    with pytest.raises(ValueError):
        RunConfig(name="bad", **changes).validate()


def test_config_hash_ignores_name_but_not_settings():
    a = RunConfig(name="a", horizon=28)
    b = RunConfig(name="b", horizon=28)
    c = RunConfig(name="a", horizon=84)

    assert a.config_hash() == b.config_hash()
    assert a.config_hash() != c.config_hash()


def test_load_configs_merges_defaults_per_model(tmp_path):
    path = write_yaml(
        tmp_path / "exp.yaml",
        {
            "defaults": {"seed": 7},
            "model_defaults": {
                "random_forest": {"n_estimators": 50},
                "gradient_boosting": {"learning_rate": 0.1},
            },
            "runs": [
                {"name": "rf", "params": {"max_depth": 3}},
                {"name": "gb", "model": "gradient_boosting"},
            ],
        },
    )

    rf, gb = load_configs(path)

    assert rf.seed == 7
    assert rf.params == {"n_estimators": 50, "max_depth": 3}
    assert gb.params == {"learning_rate": 0.1}


def test_load_configs_rejects_empty_runs(tmp_path):
    path = write_yaml(tmp_path / "exp.yaml", {"runs": []})

    with pytest.raises(ValueError, match="runs"):
        load_configs(path)


def test_load_configs_rejects_duplicate_names(tmp_path):
    path = write_yaml(
        tmp_path / "exp.yaml", {"runs": [{"name": "x"}, {"name": "x"}]}
    )

    with pytest.raises(ValueError, match="Duplicate"):
        load_configs(path)


def test_load_run_config_reads_a_saved_config(tmp_path):
    original = RunConfig(name="saved", horizon=10, window_size=7)
    path = write_yaml(tmp_path / "config.yaml", original.__dict__)

    assert load_run_config(path) == original
