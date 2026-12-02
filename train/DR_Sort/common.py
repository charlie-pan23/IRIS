"""Configuration, fixed-root paths, atomic artifacts, and runtime metadata."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import tempfile

import iris_paths

CLASSES = {"nodr": 0, "mild_npdr": 1, "moderate_npdr": 2, "severe_npdr": 3, "pdr": 4}
DEFAULT_DOMAINS = ("APTOS", "DDR", "DEEPDR", "FGADR", "MESSIDOR")
PARTITIONS = ("train", "val", "test", "ood_test", "unused")


def resolve_path(value):
    """Resolve runtime paths using the shared IRIS root, independently of cwd."""
    return iris_paths.project_path(value)


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def atomic_npy(path, array):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            np.save(stream, array, allow_pickle=False)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def atomic_torch_save(path, data):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(data, stream)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def vector_root(cfg):
    result = resolve_path(cfg["data"]["vectors_dir"])
    boundary = resolve_path("datasets")
    if result == boundary or boundary not in result.parents:
        raise ValueError(f"Vector caches must be beneath the IRIS datasets directory: {result}")
    return result


def new_run(cfg, kind):
    base = iris_paths.output_parent(cfg["output_dir"])
    boundary = resolve_path("output/DR_Sort")
    if base != boundary and boundary not in base.parents:
        raise ValueError(f"DR_Sort artifacts must be inside {boundary}")
    return iris_paths.create_run_dir(f"DR_Sort_{kind}", base)


def _positive_int(value, name, allow_zero=False):
    if type(value) is not int or value < (0 if allow_zero else 1):
        raise ValueError(f"{name} must be {'nonnegative' if allow_zero else 'positive'} integer")


def _number(value, name, minimum=0, strict=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < minimum or (strict and value == minimum):
        raise ValueError(f"{name} is out of range")


def validate_config(raw):
    cfg = copy.deepcopy(raw)
    cfg.setdefault("schema_version", 1)
    if cfg["schema_version"] != 1:
        raise ValueError("Unsupported configuration schema")
    cfg.setdefault("experiment", "retfound_dinov2_linear5")
    cfg.setdefault("note", "")
    cfg.setdefault("seed", 20261129)
    _positive_int(cfg["seed"], "seed", allow_zero=True)
    if cfg["seed"] >= 2**32:
        raise ValueError("seed must be below 2**32")
    cfg.setdefault("output_dir", "output/DR_Sort")
    data = cfg.setdefault("data", {})
    data.setdefault("manifest", "datasets/FundusDG_ready/manifest.json")
    data.setdefault("vectors_dir", "datasets/FundusDG_ready/vectors")
    data.setdefault("exclude_ids", [])
    data.setdefault("verify_image_hashes", True)
    if not isinstance(data["verify_image_hashes"], bool):
        raise ValueError("data.verify_image_hashes must be boolean")
    if not isinstance(data["exclude_ids"], list) or any(not isinstance(x, str) for x in data["exclude_ids"]):
        raise ValueError("data.exclude_ids must be an array of sample IDs")
    if not isinstance(data.get("datasets"), dict) or not data["datasets"]:
        raise ValueError("data.datasets must contain selected datasets")
    for domain, spec in data["datasets"].items():
        if not isinstance(domain, str) or not domain or Path(domain).name != domain or any(x in domain for x in ("/", "\\", ":")):
            raise ValueError("Dataset names must be single directory names")
        if not isinstance(spec, dict):
            raise ValueError(f"Dataset settings must be an object: {domain}")
        spec.setdefault("fraction", 1.0)
        _number(spec["fraction"], f"{domain}.fraction")
        if spec["fraction"] > 1:
            raise ValueError("Dataset fractions must be between zero and one")
        spec.setdefault("sampling", "random")
        if spec["sampling"] not in ("random", "sequential", "reverse"):
            raise ValueError(f"Unsupported sampling: {domain}")
        spec.setdefault("role", "source")
        if spec["role"] not in ("source", "ood_test"):
            raise ValueError(f"Unsupported role: {domain}")
        split = spec.setdefault("split", {"train": 0.7, "val": 0.2, "test": 0.1})
        if set(split) != {"train", "val", "test"}:
            raise ValueError(f"{domain}.split must contain train, val and test")
        for name, value in split.items():
            _number(value, f"{domain}.split.{name}")
        if not math.isclose(sum(split.values()), 1.0, abs_tol=1e-9):
            raise ValueError(f"{domain}.split must sum to one")
    if not any(spec["fraction"] > 0 for spec in data["datasets"].values()):
        raise ValueError("At least one dataset fraction must be positive")
    extraction = cfg.setdefault("extraction", {})
    for name, value in {"weights": "weights/DR/RETFound_dinov2_meh.pth", "image_size": 224,
                        "device": "auto", "precision": "fp32", "batch_size": 8, "cpu_threads": 8}.items():
        extraction.setdefault(name, value)
    if extraction["image_size"] != 224:
        raise ValueError("The first linear-probe baseline fixes the input size at 224")
    if extraction["precision"] not in ("fp32", "fp16", "bf16"):
        raise ValueError("Unsupported extraction precision")
    for key in ("batch_size", "cpu_threads"):
        _positive_int(extraction[key], f"extraction.{key}")
    training = cfg.setdefault("training", {})
    defaults = {"device": "auto", "cpu_threads": 8, "epochs": 50, "batch_size": 256,
                "learning_rate": 0.001, "weight_decay": 0.001, "patience": 10,
                "standardize": True, "balance": "domain_class", "min_delta": 0.0}
    for name, value in defaults.items():
        training.setdefault(name, value)
    for key in ("cpu_threads", "epochs", "batch_size", "patience"):
        _positive_int(training[key], f"training.{key}")
    _number(training["learning_rate"], "training.learning_rate", strict=True)
    _number(training["weight_decay"], "training.weight_decay")
    _number(training["min_delta"], "training.min_delta")
    if training["balance"] not in ("none", "class", "domain_class"):
        raise ValueError("training.balance must be none, class or domain_class")
    if not isinstance(training["standardize"], bool):
        raise ValueError("training.standardize must be boolean")
    vector_root(cfg)
    base = iris_paths.output_parent(cfg["output_dir"])
    boundary = resolve_path("output/DR_Sort")
    if base != boundary and boundary not in base.parents:
        raise ValueError("output_dir must be inside output/DR_Sort")
    return cfg


def load_config(path=None):
    path = resolve_path(path or "train/DR_Sort/config.json")
    with path.open(encoding="utf-8-sig") as stream:
        return validate_config(json.load(stream))


def select_device(value):
    import torch
    if value == "auto":
        value = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type == "cpu" and device.index is None:
        return device
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError(f"Unavailable or unsupported device: {value}")
    index = 0 if device.index is None else device.index
    if index < 0 or index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device index is out of range: {index}")
    return torch.device("cuda", index)


def setup_torch(device, cpu_threads):
    import torch
    torch.set_num_threads(cpu_threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def seed_everything(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def environment_info():
    import torch
    return {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "cwd": str(Path.cwd()), "project_root": str(resolve_path(".")),
            "packages": {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "timm", "numpy", "Pillow", "scikit-learn", "matplotlib")},
            "cuda_runtime": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
            "cuda_devices": [{"index": i, "name": torch.cuda.get_device_name(i),
                              "total_memory": torch.cuda.get_device_properties(i).total_memory}
                             for i in range(torch.cuda.device_count())]}
