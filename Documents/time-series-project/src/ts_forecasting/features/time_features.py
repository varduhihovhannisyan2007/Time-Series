import pandas as pd


def create_time_features(df):
    data = df.copy()

    data["date"] = pd.to_datetime(data["date"])

    # Extract calendar features
    data["day_of_week"] = data["date"].dt.day_of_week
    data["day_of_month"] = data["date"].dt.day
    data["month"] = data["date"].dt.month
    data["day_of_year"] = data["date"].dt.day_of_year

    # Identify weekends
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)

    return data
