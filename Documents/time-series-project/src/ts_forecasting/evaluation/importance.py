from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.inspection import permutation_importance


def sensitivity_table(model, X):
    """Forecast change when one input is raised by one standard deviation."""
    base = np.asarray(model.predict(X))
    rows = {}
    for column in X.columns:
        shifted = X.copy()
        shifted[column] = shifted[column] + X[column].std(ddof=0)
        delta = np.asarray(model.predict(shifted)) - base
        rows[column] = {
            "sensitivity_mean_change": float(delta.mean()),
            "sensitivity_mean_abs_change": float(np.abs(delta).mean()),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def analyze_importance(model, X, y, out_dir, seed=42):
    """Save and return model importance, permutation importance and sensitivity."""
    if X.empty:
        raise ValueError("Cannot analyze importance without training data.")
    if not hasattr(model, "feature_importances_"):
        raise ValueError("This model does not provide feature_importances_.")

    perm = permutation_importance(
        model, X, y, scoring="neg_mean_absolute_error", n_repeats=10,
        random_state=seed, n_jobs=1,
    )
    table = pd.concat(
        [
            pd.Series(model.feature_importances_, index=X.columns,
                      name="model_importance"),
            pd.Series(perm.importances_mean, index=X.columns,
                      name="permutation_mae_increase"),
            pd.Series(perm.importances_std, index=X.columns,
                      name="permutation_std"),
            sensitivity_table(model, X),
        ],
        axis=1,
    )
    table.index.name = "feature"
    table = table.sort_values("permutation_mae_increase", ascending=False)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "feature_importance.csv")

    figure = Figure(figsize=(15, max(3.0, 0.3 * len(table))))
    panels = ("model_importance", "permutation_mae_increase",
              "sensitivity_mean_abs_change")
    for axis, column in zip(figure.subplots(1, 3), panels, strict=True):
        table[column].iloc[::-1].plot.barh(ax=axis, title=column)
        axis.set_ylabel("")
    figure.tight_layout()
    figure.savefig(out / "feature_importance.png", dpi=120)
    return table
