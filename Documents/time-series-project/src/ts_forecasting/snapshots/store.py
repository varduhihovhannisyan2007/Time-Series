"""Named, portable model snapshots with settings and provenance metadata."""
from __future__ import annotations
import json
import re
from datetime import datetime, timezone
from pathlib import Path
import joblib

_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")

def _snapshot_dir(root, name):
    if not isinstance(name, str) or not _SAFE.fullmatch(name) or name in {".", ".."}:
        raise ValueError("Snapshot name must be 1-80 safe letters, digits, dots, underscores or hyphens.")
    return Path(root) / name

def save_snapshot(name, model, settings, metadata=None, scaler=None, root="artifacts/snapshots"):
    """Save model, optional scaler, settings and metadata under a stable name."""
    target = _snapshot_dir(root, name)
    target.mkdir(parents=True, exist_ok=False)
    try:
        joblib.dump({"model": model, "scaler": scaler}, target / "model.joblib")
        payload = {"name": name, "settings": settings, "metadata": metadata or {},
                   "created_at": datetime.now(timezone.utc).isoformat(),
                   "has_scaler": scaler is not None}
        (target / "snapshot.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    except Exception:
        import shutil
        shutil.rmtree(target, ignore_errors=True)
        raise
    return target

def load_snapshot(name, root="artifacts/snapshots"):
    """Load a named snapshot and return model, scaler, settings and metadata."""
    target = _snapshot_dir(root, name)
    manifest = target / "snapshot.json"
    artifact = target / "model.joblib"
    if not manifest.is_file() or not artifact.is_file():
        raise FileNotFoundError(f"Snapshot {name!r} is incomplete or does not exist.")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    objects = joblib.load(artifact)
    return {"model": objects["model"], "scaler": objects.get("scaler"),
            "settings": payload["settings"], "metadata": payload.get("metadata", {}),
            "created_at": payload.get("created_at"), "path": target}

def list_snapshots(root="artifacts/snapshots"):
    root = Path(root)
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir()
                  if p.is_dir() and (p / "snapshot.json").is_file() and (p / "model.joblib").is_file())
