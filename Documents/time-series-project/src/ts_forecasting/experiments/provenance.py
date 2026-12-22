import hashlib
import json
import platform
import sys
from importlib import metadata

LIBRARIES = ("numpy", "pandas", "scikit-learn", "PyYAML", "joblib")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def library_versions():
    return {name: metadata.version(name) for name in LIBRARIES}


def collect_environment(config, model):
    """Library versions, input data hashes and the full model parameters."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "libraries": library_versions(),
        "data_sha256": {
            "train": file_sha256(config.train_path),
            "val": file_sha256(config.val_path),
        },
        "model_params": json.loads(json.dumps(model.get_params(), default=str)),
    }
