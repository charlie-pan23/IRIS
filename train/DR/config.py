"""Validate experiment settings and resolve every relative path from IRIS."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from iris_paths import PROJECT_ROOT, project_path as _iris_project_path

DEFAULT_CONFIG = PROJECT_ROOT / "train" / "DR" / "train.json"
PARTITIONS = ("train", "val", "test", "ood_test", "unused")
MODES = ("sequential", "reverse", "random")


def project_path(value: str | Path, root: Path = PROJECT_ROOT) -> Path:
    """Resolve a path against the project root, never the working directory."""
    if root == PROJECT_ROOT:
        return _iris_project_path(value)
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _ratio(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"{name} must be a number between zero and one.")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite number between zero and one.")
    return float(value)


def validate_config(raw: dict) -> dict:
    cfg = copy.deepcopy(raw)
    cfg.setdefault("experiment", "dr")
    cfg.setdefault("note", "")
    cfg.setdefault("seed", 42)
    if not isinstance(cfg["seed"], int) or not 0 <= cfg["seed"] < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32).")
    data = cfg.setdefault("data", {})
    data.setdefault("manifest", "datasets/FundusDG_ready/manifest.json")
    data.setdefault("sampling", "random")
    data.setdefault("split", {"train": 0.7, "val": 0.2, "test": 0.1})
    data.setdefault("verify_images", True)
    if data["sampling"] not in MODES:
        raise ValueError(f"sampling must be one of {MODES}.")
    if not isinstance(data.get("datasets"), dict) or not data["datasets"]:
        raise ValueError("data.datasets must contain at least one dataset.")
    for domain, spec in data["datasets"].items():
        if not isinstance(spec, dict):
            raise ValueError(f"Dataset settings must be an object: {domain}")
        spec.setdefault("fraction", 1.0)
        spec["fraction"] = _ratio(spec["fraction"], f"{domain}.fraction")
        spec.setdefault("role", "source")
        spec.setdefault("sampling", data["sampling"])
        if spec["sampling"] not in MODES:
            raise ValueError(f"Unknown sampling mode for {domain}.")
        if spec["role"] not in ("source", "ood_test"):
            raise ValueError(f"Unknown dataset role for {domain}.")
        split = spec.setdefault("split", copy.deepcopy(data["split"]))
        if set(split) != {"train", "val", "test"}:
            raise ValueError(f"{domain}.split must contain train, val and test.")
        for key in split:
            split[key] = _ratio(split[key], f"{domain}.split.{key}")
        if not math.isclose(sum(split.values()), 1.0, abs_tol=1e-9):
            raise ValueError(f"{domain}.split must sum to one.")
    model = cfg.setdefault("model", {})
    model.setdefault("algorithm", "GDRNet")
    model.setdefault("backbone", "resnet50")
    model.setdefault("initialization", "imagenet")
    if model["algorithm"] not in ("GDRNet", "ERM"):
        raise ValueError("Supported algorithms: GDRNet, ERM.")
    if model["backbone"] not in ("resnet18", "resnet50", "resnet101"):
        raise ValueError("Unsupported backbone.")
    if model["initialization"] not in ("imagenet", "random"):
        raise ValueError("initialization must be imagenet or random.")
    training = cfg.setdefault("training", {})
    defaults = {"epochs": 100, "batch_size": 8, "learning_rate": 0.001,
                "momentum": 0.9, "weight_decay": 0.0005, "device": "auto",
                "num_workers": 0, "validation_interval": 1, "log_every_steps": 10,
                "monitor_interval_seconds": 5.0, "deterministic": True}
    for key, value in defaults.items():
        training.setdefault(key, value)
    for key in ("epochs", "batch_size", "validation_interval", "log_every_steps"):
        if isinstance(training[key], bool) or not isinstance(training[key], int) or training[key] < 1:
            raise ValueError(f"training.{key} must be a positive integer.")
    if not isinstance(training["num_workers"], int) or training["num_workers"] < 0:
        raise ValueError("num_workers must be a nonnegative integer.")
    for key in ("learning_rate", "weight_decay", "momentum", "monitor_interval_seconds"):
        value = training[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid training.{key}.")
    if training["learning_rate"] <= 0 or not 0 < training["momentum"] < 1:
        raise ValueError("SGD requires a positive learning rate and momentum in (0, 1).")
    if training["monitor_interval_seconds"] <= 0:
        raise ValueError("monitor_interval_seconds must be positive.")
    prep = cfg.setdefault("preprocessing", {})
    prep.setdefault("resize", 256)
    prep.setdefault("crop", 224)
    prep.setdefault("mean", [0.485, 0.456, 0.406])
    prep.setdefault("std", [0.229, 0.224, 0.225])
    prep.setdefault("input_stage", "prepared_fundus")
    if prep["input_stage"] != "prepared_fundus":
        raise ValueError("This training module expects existing prepared fundus images.")
    if prep["resize"] != 256 or prep["crop"] != 224:
        raise ValueError("The reused FundusAug implementation requires resize=256 and crop=224.")
    if len(prep["mean"]) != 3 or len(prep["std"]) != 3 or min(prep["std"]) <= 0:
        raise ValueError("Invalid RGB normalization parameters.")
    method = cfg.setdefault("gdrnet", {})
    for key, value in {"beta": 0.5, "temperature": 0.1, "scaling_factor": 4.0,
                       "augmentation_probability": 0.5}.items():
        method.setdefault(key, value)
    for key in ("temperature", "scaling_factor"):
        if not math.isfinite(method[key]) or method[key] <= 0:
            raise ValueError(f"gdrnet.{key} must be positive.")
    _ratio(method["beta"], "gdrnet.beta")
    _ratio(method["augmentation_probability"], "gdrnet.augmentation_probability")
    cfg["records_dir"] = "output"
    return cfg


def load_config(path: str | Path = DEFAULT_CONFIG, root: Path = PROJECT_ROOT) -> dict:
    path = project_path(path, root)
    with path.open(encoding="utf-8-sig") as handle:
        return validate_config(json.load(handle))
