import json
import zipfile
import joblib
import pandas as pd
import pytest
from conftest import make_series
from ts_forecasting.snapshots.store import save_snapshot, load_snapshot, list_snapshots
from ts_forecasting.evaluation.stability import summarize_split_metrics
from ts_forecasting.prediction.batch import run_batch
from ts_forecasting.experiments.report import build_report
from ts_forecasting.experiments.evidence import export_evidence
from ts_forecasting.prediction.upload_forecast import run_upload

def test_named_snapshot_roundtrip(tmp_path):
    from sklearn.dummy import DummyRegressor
    model = DummyRegressor().fit([[1], [2]], [3, 4])
    save_snapshot("baseline", model, {"horizon": 14}, {"tag": "test"}, root=tmp_path)
    loaded = load_snapshot("baseline", tmp_path)
    assert loaded["settings"] == {"horizon": 14}
    assert loaded["metadata"]["tag"] == "test"
    assert loaded["model"].predict([[1]])[0] == model.predict([[1]])[0]
    assert list_snapshots(tmp_path) == ["baseline"]
    with pytest.raises(FileExistsError):
        save_snapshot("baseline", model, {}, root=tmp_path)
    with pytest.raises(ValueError):
        load_snapshot("../bad", tmp_path)

def test_stability_mean_and_spread():
    frame, summary = summarize_split_metrics([
        {"split": "a", "metrics": {"MAE": 1.0, "RMSE": 2.0}},
        {"split": "b", "metrics": {"MAE": 3.0, "RMSE": 4.0}},
    ])
    assert list(frame["split"]) == ["a", "b"]
    assert summary["MAE_mean"] == 2
    assert summary["MAE_spread"] == pytest.approx(2 ** .5)
    assert summary["n_splits"] == 2

def test_batch_folder_separate_runs(tmp_path, mini_root):
    folder = tmp_path / "inputs"
    folder.mkdir()
    make_series(80).to_csv(folder / "a.csv", index=False)
    make_series(90).to_csv(folder / "b.csv", index=False)
    results = run_batch(folder, horizon=7, root=mini_root)
    assert len(results) == 2
    assert results[0]["run_dir"] != results[1]["run_dir"]
    assert all((r["run_dir"] / "forecast.csv").is_file() for r in results)

def test_report_and_evidence_zip(tmp_path, mini_root):
    run_dir, _, _ = run_upload(make_series(90), "source.csv", horizon=7, root=mini_root)
    md = build_report(run_dir, "md")
    html = build_report(run_dir, "html")
    assert "Metrics" in md.read_text()
    assert "<html>" in html.read_text()
    bundle = export_evidence(run_dir, tmp_path / "evidence.zip")
    assert zipfile.is_zipfile(bundle)
    with zipfile.ZipFile(bundle) as archive:
        names = archive.namelist()
        assert {"input.csv", "forecast.csv", "metrics.json", "config.json",
                "report.md", "report_assets/forecast.png", "manifest.json"} <= set(names)
        manifest = json.loads(archive.read("manifest.json"))
        assert any(x["path"] == "forecast.csv" for x in manifest["files"])
