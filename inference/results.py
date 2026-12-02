"""Image identity, run context and atomic machine-readable results."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import iris_paths
from tools import IRISError, RunLogger
from tools.errors import json_value, utc_timestamp
from tools.log_save import checked_output_file


def canonical(path: Path) -> Path:
    value = str(path)
    if os.name == "nt" and value.startswith("\\\\?\\UNC\\"):
        return Path("\\\\" + value[8:])
    if os.name == "nt" and value.startswith("\\\\?\\"):
        return Path(value[4:])
    return path


def resource_path(value: str | Path) -> Path:
    """Runtime assets and source must resolve within the active project."""
    root = canonical(iris_paths.project_path("."))
    path = canonical(iris_paths.project_path(value))
    if path == root or root not in path.parents or "model_temp" in {part.casefold() for part in path.relative_to(root).parts}:
        raise IRISError("RESOURCE_OUTSIDE_PROJECT", "Runtime resources must be in a formal directory inside IRIS.",
                        stage="preflight", details={"path": str(path), "project_root": str(root)})
    return path


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return data


def write_json(path: Path, data: Any) -> None:
    path = checked_output_file(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(json_value(data), stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@dataclass
class RunContext:
    config: dict
    manifest: dict
    mode: str
    device: str
    log: RunLogger
    result: dict
    original_image: Path | None = None
    model_image: Path | None = None

    @property
    def run_dir(self) -> Path:
        return self.log.run_dir

    @property
    def auto_dir(self) -> Path:
        return self.run_dir / "automorph"

    def artifact(self, path: Path) -> str:
        path = canonical(path.resolve())
        if self.run_dir not in path.parents:
            raise ValueError(f"Artifact escaped run: {path}")
        return path.relative_to(self.run_dir).as_posix()

    def warn(self, stage: str, message: str, **details) -> None:
        self.result["warnings"].append({"stage": stage, "message": message, "details": json_value(details)})
        self.log.warning(message, stage=stage, details=details)

    def save(self) -> None:
        self.result["updated_at"] = utc_timestamp()
        write_json(self.run_dir / "result.json", self.result)


def prepare_input(ctx: RunContext, image_path: str | Path) -> dict:
    from PIL import Image
    source = canonical(iris_paths.project_path(image_path))
    if not source.is_file():
        raise IRISError("INPUT_NOT_FOUND", "The input image was not found.", stage="input", details={"path": source})
    if source.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
        raise IRISError("INPUT_UNSUPPORTED", "Select one standard colour fundus image.", stage="input",
                        details={"path": source, "suffix": source.suffix})
    folder = ctx.run_dir / "input"
    folder.mkdir()
    original = folder / ("original" + source.suffix.lower())
    before = file_hash(source)
    shutil.copyfile(source, original)
    if file_hash(original) != before or file_hash(source) != before:
        raise IRISError("INPUT_CHANGED", "The input image changed while being copied; select it again.", stage="input")
    try:
        with Image.open(original) as image:
            image.verify()
        with Image.open(original) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Select one image frame; multi-page/animated files are not supported")
            if image.width < 16 or image.height < 16 or image.mode in {"1", "L", "I", "F", "I;16"}:
                raise ValueError("Expected a colour image at least 16x16 pixels")
            size, original_mode = list(image.size), image.mode
            work = ctx.auto_dir / "images/image.png"
            work.parent.mkdir(parents=True)
            image.convert("RGB").save(work)
    except Exception as cause:
        raise IRISError("INPUT_INVALID", "The file could not be read as a valid colour fundus image.", stage="input",
                        details={"path": source}) from cause
    ctx.original_image, ctx.model_image = original, work
    return {"image_id": before[:24], "sha256": before, "source_name": source.name,
            "source_path": str(source), "size_wh": size, "source_mode": original_mode,
            "original_copy": ctx.artifact(original), "automorph_input": ctx.artifact(work),
            "eye": "unknown", "input_scope": "ordinary colour fundus photograph"}
