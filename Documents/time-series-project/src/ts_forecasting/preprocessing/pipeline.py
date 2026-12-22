import pandas as pd
from sklearn.preprocessing import StandardScaler

from ts_forecasting.features.time_features import create_time_features

# Existing feature columns — retained for previous experiments
FEATURE_COLUMNS = [
    "day_of_week",
    "day_of_month",
    "month",
    "day_of_year",
    "is_weekend",
    "lag_1",
    "lag_7",
    "lag_28",
]


# Number of historical days used by the sliding window
WINDOW_SIZE = 28


def prepare_training_data(df):
    """
    Prepare training data with time and lag features.
    Existing function retained for compatibility.
    """

    data = create_time_features(df)

    data["lag_1"] = data["value"].shift(1)
    data["lag_7"] = data["value"].shift(7)
    data["lag_28"] = data["value"].shift(28)

    data = data.dropna().copy()

    X = data[FEATURE_COLUMNS]
    y = data["value"]

    return X, y


def create_sliding_windows(values, window_size=WINDOW_SIZE):
    """
    Create sequences of consecutive historical values.
    """

    if (
        not isinstance(window_size, int)
        or isinstance(window_size, bool)
        or window_size <= 0
    ):
        raise ValueError("Window size must be a positive integer.")

    values = list(values)

    if len(values) <= window_size:
        raise ValueError("Not enough observations to create sliding windows.")

    windows = []
    targets = []

    for i in range(window_size, len(values)):
        window = values[i - window_size : i]
        target = values[i]

        windows.append(window)
        targets.append(target)

    window_columns = [f"lag_{i}" for i in range(window_size, 0, -1)]

    X = pd.DataFrame(windows, columns=window_columns)
    y = pd.Series(targets, name="value")

    return X, y


# NEW: Fit the scaler using training data only
def fit_feature_scaler(X_train):
    """
    Fit StandardScaler on training features.
    """

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_train_scaled = pd.DataFrame(
        X_train_scaled,
        columns=X_train.columns,
        index=X_train.index,
    )

    return scaler, X_train_scaled


# NEW: Apply an already fitted scaler to new data
def transform_features(scaler, X):
    """
    Transform features using an already fitted scaler.
    """

    X_scaled = scaler.transform(X)

    X_scaled = pd.DataFrame(
        X_scaled,
        columns=X.columns,
        index=X.index,
    )

    return X_scaled
