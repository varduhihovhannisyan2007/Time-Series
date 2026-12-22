"""SQLite storage for forecast configurations, metrics and result locations."""
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB = "artifacts/history/forecast_history.db"


def _connect(db_path):
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute(
        """CREATE TABLE IF NOT EXISTS forecast_runs (
            run_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            dataset_name TEXT NOT NULL,
            model_name TEXT NOT NULL,
            configuration_json TEXT NOT NULL,
            metrics_json TEXT,
            result_path TEXT NOT NULL
        )"""
    )
    return connection


def portable_path(path):
    """Forward-slash path, relative to the project root when possible."""
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def save_run(db_path, *, run_id, dataset_name, model_name, configuration,
             metrics, result_path):
    created_at = datetime.now(UTC).isoformat(timespec="microseconds")
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            "INSERT INTO forecast_runs VALUES (?, ?, ?, ?, ?, ?, ?)",
            (run_id, created_at, dataset_name, model_name,
             json.dumps(configuration, sort_keys=True, default=str),
             json.dumps(metrics, sort_keys=True, default=float),
             portable_path(result_path)),
        )


def get_runs(db_path):
    with closing(_connect(db_path)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT * FROM forecast_runs ORDER BY created_at DESC"
        ).fetchall()
    runs = []
    for row in rows:
        item = dict(row)
        item["configuration"] = json.loads(item.pop("configuration_json"))
        item["metrics"] = json.loads(item.pop("metrics_json") or "{}")
        runs.append(item)
    return runs
