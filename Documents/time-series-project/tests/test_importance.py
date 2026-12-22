import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from ts_forecasting.evaluation.importance import analyze_importance, sensitivity_table


@pytest.fixture
def toy():
    """y depends strongly on `signal`, weakly on `weak`, not on `noise`."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(300, 3)), columns=["signal", "weak", "noise"])
    y = 10 * X["signal"] + X["weak"] + rng.normal(0, 0.1, 300)
    return RandomForestRegressor(n_estimators=30, random_state=0).fit(X, y), X, y


def test_sensitivity_direction_and_size(toy):
    model, X, _ = toy
    before = X.copy()
    table = sensitivity_table(model, X)
    assert table.loc["signal", "sensitivity_mean_change"] > 0
    assert table.loc["signal", "sensitivity_mean_abs_change"] > (
        5 * table.loc["noise", "sensitivity_mean_abs_change"]
    )
    pd.testing.assert_frame_equal(X, before)


def test_analyze_importance_saves_ranked_table_and_figure(toy, tmp_path):
    model, X, y = toy
    table = analyze_importance(model, X, y, tmp_path / "imp", seed=0)

    saved = pd.read_csv(tmp_path / "imp" / "feature_importance.csv")
    assert (tmp_path / "imp" / "feature_importance.png").is_file()
    assert saved["feature"].tolist() == ["signal", "weak", "noise"]
    assert table["model_importance"].sum() == pytest.approx(1.0)


def test_analyze_importance_is_repeatable(toy, tmp_path):
    model, X, y = toy
    a = analyze_importance(model, X, y, tmp_path / "a", seed=3)
    b = analyze_importance(model, X, y, tmp_path / "b", seed=3)
    pd.testing.assert_frame_equal(a, b)


def test_analyze_importance_rejects_bad_input(toy, tmp_path):
    model, X, y = toy
    with pytest.raises(ValueError, match="without training data"):
        analyze_importance(model, X.iloc[0:0], y.iloc[0:0], tmp_path)
    with pytest.raises(ValueError, match="feature_importances_"):
        analyze_importance(LinearRegression().fit(X, y), X, y, tmp_path)
