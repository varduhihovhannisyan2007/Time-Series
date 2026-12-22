from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"

TRAIN_PATH = DATA_DIR / "dataset_E_train.csv"
VAL_PATH = DATA_DIR / "dataset_E_val.csv"


def inspect_dataset(file_path: Path, dataset_name: str) -> None:
    """Load and inspect a time-series dataset."""

    print(f"\n{'=' * 60}")
    print(f"{dataset_name} DATASET")
    print("=" * 60)

    df = pd.read_csv(file_path)

    # Convert date column from string to datetime
    df["date"] = pd.to_datetime(df["date"], errors="raise")

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nDataset shape:")
    print(df.shape)

    print("\nData types:")
    print(df.dtypes)

    print("\nDate range:")
    print("Start:", df["date"].min())
    print("End:", df["date"].max())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nDuplicate dates:")
    print(df["date"].duplicated().sum())

    # Check chronological order
    is_chronological = df["date"].is_monotonic_increasing
    print("\nChronological order:", is_chronological)

    # Check missing daily dates
    expected_dates = pd.date_range(
        start=df["date"].min(),
        end=df["date"].max(),
        freq="D",
    )

    missing_dates = expected_dates.difference(df["date"])

    print("\nExpected number of daily dates:", len(expected_dates))
    print("Actual number of rows:", len(df))
    print("Missing dates:", len(missing_dates))

    if len(missing_dates) > 0:
        print(missing_dates)

    print("\nTarget statistics:")
    print(df["value"].describe())


if __name__ == "__main__":
    inspect_dataset(TRAIN_PATH, "TRAIN")
    inspect_dataset(VAL_PATH, "VALIDATION")
