from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

TRAIN_PATH = DATA_DIR / "dataset_E_train.csv"
VAL_PATH = DATA_DIR / "dataset_E_val.csv"


# ==========================================
# LOAD DATA
# ==========================================


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load training and validation datasets."""

    train = pd.read_csv(TRAIN_PATH, parse_dates=["date"])
    val = pd.read_csv(VAL_PATH, parse_dates=["date"])

    return train, val


# ==========================================
# TIME SERIES VISUALIZATION
# ==========================================


def plot_time_series(
    train: pd.DataFrame,
    val: pd.DataFrame,
) -> None:
    """Plot training and validation target values."""

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(
        train["date"],
        train["value"],
        label="Training data",
    )

    ax.plot(
        val["date"],
        val["value"],
        label="Validation data",
    )

    ax.axvline(
        val["date"].min(),
        linestyle="--",
        label="Validation starts",
    )

    ax.set_title("Daily Value Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Value")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "time_series.png", dpi=150)
    plt.close(fig)


# ==========================================
# WEEKLY SEASONALITY
# ==========================================


def plot_weekly_seasonality(train: pd.DataFrame) -> None:
    """Compare average value across weekdays."""

    weekdays = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]

    weekday_means = (
        train.groupby(train["date"].dt.day_name())["value"].mean().reindex(weekdays)
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    weekday_means.plot(kind="bar", ax=ax)

    ax.set_title("Average Value by Day of Week")
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Average Value")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "weekly_seasonality.png", dpi=150)
    plt.close(fig)


# ==========================================
# AUTOCORRELATION
# ==========================================


def plot_autocorrelation(train: pd.DataFrame) -> None:
    """Calculate and plot autocorrelation for the first 35 lags."""

    values = train["value"]

    lags = range(1, 36)

    correlations = [values.autocorr(lag=lag) for lag in lags]

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.bar(list(lags), correlations)

    ax.axhline(0, linestyle="--")

    ax.set_title("Autocorrelation of Daily Value")
    ax.set_xlabel("Lag (days)")
    ax.set_ylabel("Autocorrelation")
    ax.set_xticks(list(lags))
    ax.grid(axis="y")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "autocorrelation.png", dpi=150)
    plt.close(fig)


# ==========================================
# FEATURE ANALYSIS
# ==========================================


def analyze_features(train: pd.DataFrame) -> None:
    """Analyze relationships between features and value."""

    features = [
        "feature_1",
        "feature_2",
        "value",
    ]

    # Calculate Pearson correlation
    correlation_matrix = train[features].corr(method="pearson")

    print("\nFEATURE CORRELATION MATRIX:")
    print(correlation_matrix.round(3))

    print("\nCORRELATION WITH VALUE:")

    feature_correlations = (
        correlation_matrix["value"].drop("value").sort_values(ascending=False)
    )

    print(feature_correlations.round(3))

    # Feature descriptive statistics
    print("\nFEATURE STATISTICS:")
    print(train[["feature_1", "feature_2"]].describe().round(3))

    # Plot feature relationships with value
    for feature in ["feature_1", "feature_2"]:
        fig, ax = plt.subplots(figsize=(8, 5))

        ax.scatter(
            train[feature],
            train["value"],
            alpha=0.6,
        )

        ax.set_title(f"{feature} vs Value")
        ax.set_xlabel(feature)
        ax.set_ylabel("Value")
        ax.grid(True)

        fig.tight_layout()

        fig.savefig(
            FIGURES_DIR / f"{feature}_vs_value.png",
            dpi=150,
        )

        plt.close(fig)


# ==========================================
# MAIN EXPLORATORY DATA ANALYSIS
# ==========================================


def main() -> None:
    """Run exploratory data analysis."""

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    train, val = load_data()

    # Generate visualizations
    plot_time_series(train, val)
    plot_weekly_seasonality(train)
    plot_autocorrelation(train)

    # Weekly average value
    print("\nWEEKLY AVERAGE VALUE:")

    print(train.groupby(train["date"].dt.day_name())["value"].mean().round(3))

    # Autocorrelation values
    print("\nAUTOCORRELATION:")

    for lag in [1, 2, 3, 7, 14, 21, 28, 35]:
        print(f"Lag {lag}: {train['value'].autocorr(lag=lag):.3f}")

    # Linear trend using least squares
    print("\nTREND:")

    x = np.arange(len(train))
    y = train["value"].to_numpy()

    slope, intercept = np.polyfit(x, y, 1)

    print(f"Linear trend per day: {slope:.3f}")

    # Feature analysis
    analyze_features(train)

    print("\nExploratory analysis completed.")
    print(f"Figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
