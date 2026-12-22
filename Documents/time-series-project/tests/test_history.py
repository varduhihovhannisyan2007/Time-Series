import sqlite3
from pathlib import Path

import pytest

from ts_forecasting.history.run_history import (
    PROJECT_ROOT,
    get_runs,
    portable_path,
    save_run,
)


def add(db, run_id, **extra):
    values = {"dataset_name": "d.csv", "model_name": "m",
              "configuration": {"horizon": 7}, "metrics": {"MAE": 1.5},
              "result_path": PROJECT_ROOT / "artifacts" / "x.csv", **extra}
    save_run(db, run_id=run_id, **values)


def test_saved_run_is_returned_with_decoded_json(tmp_path):
    db = tmp_path / "h" / "history.db"
    add(db, "r1")
    (run,) = get_runs(db)
    assert run["run_id"] == "r1"
    assert run["configuration"] == {"horizon": 7}
    assert run["metrics"] == {"MAE": 1.5}
    assert run["result_path"] == "artifacts/x.csv"


def test_runs_are_listed_newest_first(tmp_path):
    db = tmp_path / "history.db"
    for run_id in ("a", "b", "c"):
        add(db, run_id)
    assert [r["run_id"] for r in get_runs(db)] == ["c", "b", "a"]


def test_empty_history_is_an_empty_list(tmp_path):
    assert get_runs(tmp_path / "new.db") == []


def test_duplicate_run_id_is_rejected_not_overwritten(tmp_path):
    db = tmp_path / "history.db"
    add(db, "r1", metrics={"MAE": 1.0})
    with pytest.raises(sqlite3.IntegrityError):
        add(db, "r1", metrics={"MAE": 9.0})
    assert get_runs(db)[0]["metrics"] == {"MAE": 1.0}


def test_paths_are_stored_with_forward_slashes(tmp_path):
    assert portable_path(PROJECT_ROOT / "a" / "b.csv") == "a/b.csv"
    outside = portable_path(tmp_path / "b.csv")
    assert "\\" not in outside and outside.endswith("b.csv")
    assert Path(outside).is_absolute()


def test_database_file_is_released_after_use(tmp_path):
    db = tmp_path / "history.db"
    add(db, "r1")
    get_runs(db)
    db.unlink()  # fails on Windows if a connection were still open
    assert not db.exists()
