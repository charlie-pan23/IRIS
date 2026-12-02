"""Run-local compatibility snapshot for the official AutoMorph implementation.

The official repository and its weights are read-only inputs. Every transformed
source file has an untouched counterpart and a hash in the run's provenance log.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import shutil

from .weights import resolve_weights_root, stage_weights


SNAPSHOT_VERSION = 2
SOURCE_DIRS = (
    "M0_Preprocess", "M1_Retinal_Image_quality_EyePACS", "M2_Vessel_seg",
    "M2_Artery_vein", "M2_lwnet_disc_cup", "M3_feature_zone",
    "M3_feature_whole_pic",
)
EXTENSIONS = {".py", ".cfg", ".config", ".json", ".ini", ".txt", ".md"}


def _environment_int(name: str) -> ast.expr:
    return ast.parse(f"int(__import__('os').environ[{name!r}])", mode="eval").body


class RuntimeTransform(ast.NodeTransformer):
    """Small, explicit changes needed by the original fixed inference scripts."""

    def __init__(self, relative: Path, source: Path, weights_root: Path):
        self.relative = relative
        self.source = source
        self.weights_root = weights_root
        self.changes: set[str] = set()

    def _weight_path(self, value: str, formatting: bool = False) -> str | None:
        prefixes = {
            "./Saved_model/": stage_weights(self.weights_root, "M2_Vessel_seg") / "Saved_model",
            "./ALL-AV/": stage_weights(self.weights_root, "M2_Artery_vein") / "ALL-AV",
            "./experiments/wnet_All_three_1024_disc_cup/": (
                stage_weights(self.weights_root, "M2_lwnet_disc_cup") / "experiments" / "wnet_All_three_1024_disc_cup"
            ),
            "./{}/{}/{}/": stage_weights(self.weights_root, "M1_Retinal_Image_quality_EyePACS"),
        }
        for prefix, base in prefixes.items():
            if value.startswith(prefix):
                suffix = value[len(prefix):]
                if prefix == "./{}/{}/{}/":
                    suffix = "{}/{}/{}/" + suffix
                self.changes.add("absolute_official_weight_paths")
                base_text = base.as_posix()
                if formatting:
                    base_text = base_text.replace("{", "{{").replace("}", "}}")
                return base_text + "/" + suffix
        return None

    def visit_Constant(self, node: ast.Constant):
        if isinstance(node.value, str):
            replacement = self._weight_path(node.value)
            if replacement is not None:
                return ast.copy_location(ast.Constant(replacement), node)
        return node

    def visit_Call(self, node: ast.Call):
        if (isinstance(node.func, ast.Attribute) and node.func.attr == "format"
                and isinstance(node.func.value, ast.Constant) and isinstance(node.func.value.value, str)):
            replacement = self._weight_path(node.func.value.value, formatting=True)
            if replacement is not None:
                node.func.value = ast.copy_location(ast.Constant(replacement), node.func.value)
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute):
            name = node.func.attr
            owner = node.func.value
            if isinstance(owner, ast.Name) and owner.id == "torch" and name == "device":
                self.changes.add("explicit_device")
                node.args = [ast.parse("__import__('os').environ['IRIS_DEVICE']", mode="eval").body]
                node.keywords = []
            if isinstance(owner, ast.Name) and owner.id == "EfficientNet" and name == "from_pretrained":
                self.changes.add("offline_efficientnet_initialization")
                node.func.attr = "from_name"
            if isinstance(owner, ast.Name) and owner.id == "F" and name == "_is_pil_image":
                self.changes.add("public_pillow_type_check")
                return ast.copy_location(
                    ast.Call(func=ast.Name(id="isinstance", ctx=ast.Load()),
                             args=[node.args[0], ast.Attribute(value=ast.Name(id="Image", ctx=ast.Load()), attr="Image", ctx=ast.Load())], keywords=[]), node)
        if isinstance(node.func, ast.Name) and node.func.id == "DataLoader":
            self.changes.add("configurable_dataloader")
            found_workers = False
            for keyword in node.keywords:
                if keyword.arg == "num_workers":
                    keyword.value = _environment_int("IRIS_WORKERS")
                    found_workers = True
                if keyword.arg == "batch_size" and isinstance(keyword.value, ast.Constant):
                    keyword.value = _environment_int("IRIS_BATCH_SIZE")
            if not found_workers:
                node.keywords.append(ast.keyword(arg="num_workers", value=_environment_int("IRIS_WORKERS")))
        return node

    def visit_For(self, node: ast.For):
        self.generic_visit(node)
        if isinstance(node.target, ast.Name) and node.target.id == "filename":
            # Windows glob emits backslashes, but Retipy splits '_skeleton/'.
            self.changes.add("portable_glob_paths")
            statement = ast.parse("filename = filename.replace(chr(92), '/')").body[0]
            node.body.insert(0, ast.copy_location(statement, node))
        return node


def transform_source(text: str, relative: Path, source: Path, weights_root: Path) -> tuple[str, list[str]]:
    text = text.replace("\r\n", "\n")
    extra: list[str] = []
    if relative.name == "paired_transforms_tv04.py":
        old = (
            "import pkg_resources\nimport distutils.version\n"
            "TORCHVISION_VERSION = distutils.version.LooseVersion(pkg_resources.require('torchvision')[0].version)"
        )
        new = (
            "from importlib.metadata import version as distribution_version\n"
            "from packaging.version import Version\n"
            "TORCHVISION_VERSION = Version(distribution_version('torchvision').split('+')[0])"
        )
        if old in text:
            text = text.replace(old, new).replace("distutils.version.LooseVersion", "Version")
            extra.append("python312_version_metadata")
    tree = ast.parse(text, filename=relative.as_posix())
    transformer = RuntimeTransform(relative, source, weights_root)
    tree = transformer.visit(tree)
    ast.fix_missing_locations(tree)
    # Retain the original notices visibly, in addition to the untouched file.
    notices = [line for line in text.splitlines() if line.lstrip().startswith("#")]
    header = "# AutoMorph run-local compatibility snapshot. Original source is in upstream_originals.\n"
    if notices:
        header += "\n".join(notices) + "\n"
    return header + ast.unparse(tree) + "\n", sorted(transformer.changes | set(extra))


def prepare_snapshot(source: Path, run_dir: Path, weights_root: Path) -> Path:
    """Copy code/configuration only, never duplicate or modify model weights."""
    source = source.resolve()
    weights_root = resolve_weights_root(weights_root)
    run_dir = run_dir.resolve()
    if run_dir == source or run_dir.is_relative_to(source):
        raise ValueError("Run directory must be separate from the official AutoMorph repository")
    if not (source / "run.sh").is_file():
        raise FileNotFoundError(f"AutoMorph run.sh not found: {source}")
    runtime = run_dir / ".runtime"
    destination = runtime / "upstream"
    untouched = runtime / "upstream_originals"
    entries = []
    candidates: list[Path] = []
    for dirname in SOURCE_DIRS:
        base = source / dirname
        if not base.is_dir():
            raise FileNotFoundError(f"AutoMorph module is missing: {base}")
        for directory, directories, files in os.walk(base):
            directories[:] = [d for d in directories if d not in {"__pycache__", ".git", ".ipynb_checkpoints"}]
            for filename in files:
                candidate = Path(directory) / filename
                if candidate.suffix.lower() in EXTENSIONS or filename.upper().startswith("LICENSE"):
                    candidates.append(candidate)
    for filename in ("LICENSE", "README.md", "LOCAL.md", "DOCKER.md", "requirement.txt"):
        candidate = source / filename
        if candidate.is_file():
            candidates.append(candidate)
    for path in sorted(candidates):
        relative = path.relative_to(source)
        raw = path.read_bytes()
        original_path = untouched / relative
        target = destination / relative
        original_path.parent.mkdir(parents=True, exist_ok=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        original_path.write_bytes(raw)
        if path.suffix.lower() == ".py":
            patched, changes = transform_source(raw.decode("utf-8-sig"), relative, source, weights_root)
            target.write_text(patched, encoding="utf-8")
        else:
            target.write_bytes(raw)
            changes = []
        entries.append({"path": relative.as_posix(), "sha256": hashlib.sha256(raw).hexdigest(),
                        "runtime_sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "changes": changes})
    manifest = {"snapshot_version": SNAPSHOT_VERSION, "source": source.as_posix(),
                "weights_root": weights_root.as_posix(), "files": entries,
                "checkpoint_loading": "Local official .pth files only; weights_only=False for legacy checkpoints"}
    runtime.mkdir(parents=True, exist_ok=True)
    (runtime / "provenance.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return destination


def install_checkpoint_compatibility(weights_root: Path) -> None:
    """Allow legacy checkpoints only from the centralized IRIS weights tree."""
    import torch

    original_load = torch.load
    trusted = resolve_weights_root(weights_root)

    def local_checkpoint_load(file, *args, **kwargs):
        if not isinstance(file, (str, os.PathLike)):
            raise ValueError("Legacy checkpoint loading requires a local file path")
        checkpoint = Path(file).resolve()
        if not checkpoint.is_relative_to(trusted) or checkpoint.suffix.lower() != ".pth":
            raise ValueError(f"Checkpoint outside the selected IRIS weights directory: {checkpoint}")
        kwargs["weights_only"] = False
        return original_load(file, *args, **kwargs)

    torch.load = local_checkpoint_load


def merge_features(run_dir: Path) -> None:
    """Match upstream csv_merge semantics while preserving intermediate results."""
    import pandas as pd

    columns = ["Name", "Disc_height", "Disc_width", "Cup_height", "Cup_width", "CDR_vertical", "CDR_horizontal"]
    base = run_dir / "Results" / "M3"
    for kind, prefix in (("Disc_centred", "Disc"), ("Macular_centred", "Macular")):
        folder = base / kind
        whole = pd.read_csv(folder / f"{prefix}_Measurement.csv")
        zone_b = pd.read_csv(folder / f"{prefix}_Zone_B_Measurement.csv")
        zone_c = pd.read_csv(folder / f"{prefix}_Zone_C_Measurement.csv")
        zones = zone_b.merge(zone_c, how="outer", on=columns, suffixes=("_zone_b", "_zone_c"))
        merged = whole.merge(zones, how="outer", on=columns)
        merged.replace(-1, "").to_csv(base / f"{prefix}_Features.csv", index=False)
