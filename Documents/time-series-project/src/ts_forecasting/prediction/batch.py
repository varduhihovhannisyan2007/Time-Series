"""Batch forecast processing for files and folders."""
from pathlib import Path
from ts_forecasting.prediction.upload_forecast import read_upload, run_upload

def run_batch(source, approach="windowed", horizon=28, window_size=28, root=".", recursive=False):
    """Process one CSV, a sequence of CSVs, or every CSV in a folder.

    Returns one result dictionary per input file. Each run is stored separately.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        paths = sorted(path.rglob("*.csv") if recursive else path.glob("*.csv")) if path.is_dir() else [path]
    else:
        paths = [Path(p) for p in source]
    if not paths:
        raise FileNotFoundError(f"No CSV files found in {source}")
    results = []
    for path in paths:
        data = read_upload(path)
        run_dir, forecast, metrics = run_upload(data, path.name, approach, horizon,
                                                 window_size, root=root)
        results.append({"file": path, "run_dir": run_dir, "forecast": forecast, "metrics": metrics})
    return results
