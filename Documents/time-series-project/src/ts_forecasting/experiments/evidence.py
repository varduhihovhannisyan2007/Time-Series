"""Create an auditable evidence directory or ZIP for a forecast run."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
from ts_forecasting.experiments.report import build_report

def export_evidence(run_dir, output, as_zip=True):
    run_dir, output = Path(run_dir), Path(output)
    required = ["forecast.csv", "metrics.json"]
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Run is missing required evidence: {', '.join(missing)}")
    stage = output.with_suffix("") if as_zip else output
    if stage.exists():
        raise FileExistsError(stage)
    stage.mkdir(parents=True)
    candidates = ["input.csv", "forecast.csv", "metrics.json", "config.json",
                  "config.yaml", "environment.json"]
    for name in candidates:
        source = run_dir / name
        if source.is_file():
            shutil.copy2(source, stage / name)
    build_report(run_dir, "md")
    report_source = run_dir / "report.md"
    if report_source.is_file():
        shutil.copy2(report_source, stage / "report.md")
    for folder in ("report_assets", "error_analysis", "importance"):
        source = run_dir / folder
        if source.is_dir():
            shutil.copytree(source, stage / folder)
    entries = []
    for path in sorted(p for p in stage.rglob("*") if p.is_file()):
        entries.append({"path": path.relative_to(stage).as_posix(),
                        "size_bytes": path.stat().st_size,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest = {"run_id": run_dir.name, "files": entries}
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not as_zip:
        return stage
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(p for p in stage.rglob("*") if p.is_file()):
            archive.write(path, path.relative_to(stage).as_posix())
    shutil.rmtree(stage)
    return output
