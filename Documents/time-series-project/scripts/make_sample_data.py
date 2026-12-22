"""Create the extra sample files used to test forecasting on new data."""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "raw"


def make(path, start, days, base, trend, weekly, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    value = base + trend * t + weekly * np.sin(2 * np.pi * t / 7)
    pd.DataFrame({
        "date": pd.date_range(start, periods=days, freq="D"),
        "value": (value + rng.normal(0, 2, days)).round(3),
        "feature_1": rng.uniform(0, 1, days).round(4),
        "feature_2": rng.normal(0, 1, days).round(4),
    }).to_csv(path, index=False)


if __name__ == "__main__":
    make(OUT / "new_sample_data_2.csv", "2025-03-01", 150, 65, 0.05, 6, seed=2)
    make(OUT / "new_sample_data_3.csv", "2025-06-01", 60, 55, -0.1, 3, seed=3)
