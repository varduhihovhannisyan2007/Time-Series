from pathlib import Path

import pandas as pd


def load_dataset(
    file_path: str | Path,
    date_column: str = "date",
) -> pd.DataFrame:
    """
    Load a CSV time-series dataset and parse its date column.

    Parameters
    ----------
    file_path:
        Path to the CSV file.
    date_column:
        Name of the column containing dates.

    Returns
    -------
    pd.DataFrame
        Loaded dataset with parsed datetime values.

    Raises
    ------
    FileNotFoundError:
        If the specified file does not exist.
    ValueError:
        If the dataset is empty or the date column is invalid.
    """

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Dataset file was not found: {path}")

    dataframe = pd.read_csv(path)

    if dataframe.empty:
        raise ValueError("The dataset is empty.")

    if date_column not in dataframe.columns:
        raise ValueError(f"Required date column '{date_column}' is missing.")

    try:
        dataframe[date_column] = pd.to_datetime(
            dataframe[date_column],
            errors="raise",
        )
    except (ValueError, TypeError) as error:
        raise ValueError(f"Could not parse column '{date_column}' as dates.") from error

    return dataframe
