"""Shared filesystem rules for all IRIS runtime entry points."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import re


PROJECT_ROOT = Path(__file__).resolve().parent


def project_path(value: str | Path) -> Path:
    """Resolve relative input/configuration paths from IRIS, never from cwd."""
    path = Path(value).expanduser()
    if (path.drive or path.root) and not path.is_absolute():
        raise ValueError(f"Use an IRIS-relative or fully absolute path: {value}")
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def output_parent(value: str | Path | None = None) -> Path:
    """Confine generated runtime artifacts to the project's singular output/ tree."""
    root = project_path("output")
    path = project_path(value) if value is not None else root
    if path != root and root not in path.parents:
        raise ValueError(f"Output must be inside {root}: {path}")
    return path


def create_run_dir(model_name: str, parent: str | Path | None = None) -> Path:
    """Create output/<UTC timestamp>_<model>, retaining microseconds for uniqueness."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", model_name):
        raise ValueError(f"Invalid model name for an output directory: {model_name}")
    base = output_parent(parent)
    base.mkdir(parents=True, exist_ok=True)
    for attempt in range(100):
        stamp = (datetime.now(timezone.utc) + timedelta(microseconds=attempt)).strftime("%Y%m%dT%H%M%S.%fZ")
        path = base / f"{stamp}_{model_name}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue
    raise FileExistsError(f"Could not allocate a unique output directory for {model_name}")
