"""Serialization, hashing, and reproducibility helpers."""
import hashlib
import json
import os
import platform
import sys
from typing import Any, Dict
import joblib
import pandas as pd


def save_artifact(obj: Any, filepath: str) -> None:
    directory = os.path.dirname(filepath)
    if directory:
        os.makedirs(directory, exist_ok=True)
    if filepath.endswith(".json"):
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=_json_default)
    elif filepath.endswith(".csv"):
        if not isinstance(obj, pd.DataFrame):
            obj = pd.DataFrame(obj)
        obj.to_csv(filepath, index=False)
    else:
        joblib.dump(obj, filepath)


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def load_artifact(filepath: str) -> Any:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Artifact not found at {filepath}")
    if filepath.endswith(".json"):
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    if filepath.endswith(".csv"):
        return pd.read_csv(filepath)
    return joblib.load(filepath)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def environment_versions() -> Dict[str, str]:
    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod_name in ["numpy", "pandas", "sklearn", "scipy", "joblib", "matplotlib", "seaborn"]:
        try:
            mod = __import__(mod_name)
            versions[mod_name] = getattr(mod, "__version__", "unknown")
        except Exception:
            versions[mod_name] = "not-installed"
    try:
        import streamlit
        versions["streamlit"] = streamlit.__version__
    except Exception:
        versions["streamlit"] = "not-installed-in-build-environment"
    return versions
