"""Validate class-level, restartable RETFound feature matrices."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np

from .common import file_hash, resolve_path, vector_root


FEATURE_DIMENSION = 1024
CACHE_SCHEMA = 1


def object_hash(value: object) -> str:
    """Hash a canonical JSON description without platform-specific formatting."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def expected_signature(cfg: dict) -> dict:
    """Identify the exact encoder and feature calculation, without loading it."""
    from model_temp.RETFound_dinov2_meh import model as encoder

    settings = cfg["extraction"]
    size = settings["image_size"]
    if size != 224:
        raise ValueError("DR_Sort currently fixes RETFound feature extraction at 224 pixels.")
    weights = resolve_path(settings["weights"])
    if not weights.is_file():
        raise FileNotFoundError(weights)
    precision = settings["precision"]
    if precision not in ("fp32", "fp16", "bf16"):
        raise ValueError("Feature precision must be fp32, fp16 or bf16.")
    payload = {
        "schema_version": CACHE_SCHEMA,
        "model_name": "RETFound_dinov2_meh",
        "architecture": encoder.ARCHITECTURE,
        "weights_sha256": file_hash(weights),
        "encoder_code_sha256": file_hash(Path(encoder.__file__)),
        "extraction_code_sha256": file_hash(Path(__file__).with_name("prepare.py")),
        "cache_code_sha256": file_hash(Path(__file__)),
        "library_versions": {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "timm", "Pillow")},
        "feature_dimension": FEATURE_DIMENSION,
        "pooling": "forward_head(forward_features(image), pre_logits=True): normalized CLS",
        "preprocessing": {"rgb": True, "resize_short_edge": 256, "center_crop": size,
                          "interpolation": "bicubic", "mean": list(encoder.MEAN), "std": list(encoder.STD)},
        "compute_precision": precision,
        "stored_dtype": "float32",
        "tf32": False,
        "backbone_mode": "eval; all parameters frozen",
    }
    return {"fingerprint": object_hash(payload), "settings": payload}


def row_spec(row: dict) -> dict:
    """Keep the identities and labels that define one matrix row."""
    fields = ("id", "domain", "class_name", "label", "image_path", "patient_group_id", "source_image_id")
    return {field: row.get(field) for field in fields}


def grouped_rows(rows: list[dict]) -> list[tuple[tuple[str, str], list[dict]]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["domain"], row["class_name"])].append(row)
    return [(key, sorted(group, key=lambda row: row["id"])) for key, group in sorted(grouped.items())]


def class_directory(cfg: dict, domain: str, class_name: str) -> Path:
    """Confine every cache artifact to its configured vector root."""
    base = vector_root(cfg).resolve()
    directory = (base / domain / class_name).resolve()
    if not directory.is_relative_to(base) or directory == base:
        raise ValueError("A cache class path escapes the vector directory.")
    return directory


def validate_index(index: dict, rows: list[dict], signature: dict) -> None:
    """Refuse a cache produced by another encoder, label map or row inventory."""
    if index.get("schema_version") != CACHE_SCHEMA or index.get("signature") != signature:
        raise ValueError("Feature cache signature mismatch. Keep a separate cache for changed weights or preprocessing.")
    specs = [row_spec(row) for row in rows]
    if index.get("row_spec_sha256") != object_hash(specs):
        raise ValueError("Feature cache row inventory changed. Do not silently overwrite this cache.")
    entries = index.get("samples")
    if not isinstance(entries, list) or len(entries) != len(rows):
        raise ValueError("Feature cache row count is inconsistent with the inventory.")
    for position, (entry, expected) in enumerate(zip(entries, specs)):
        if entry.get("row_index") != position or row_spec(entry) != expected:
            raise ValueError("Feature cache index contains an incorrect row identity or label.")
        if entry.get("status") not in ("pending", "ready", "failed"):
            raise ValueError("Feature cache contains an unknown completion status.")


def validate_matrix(matrix: np.ndarray, count: int) -> None:
    if matrix.shape != (count, FEATURE_DIMENSION) or matrix.dtype != np.float32:
        raise ValueError(f"Expected a float32 feature matrix of shape ({count}, {FEATURE_DIMENSION}).")


def close_matrix(matrix: np.ndarray) -> None:
    """Release Windows memory-mapped file handles promptly."""
    mapping = getattr(matrix, "_mmap", None)
    if mapping is not None:
        mapping.close()


def load_vectors(cfg: dict, rows: list[dict], inventory_info: dict):
    """Load complete, verified vectors in input order; never hide missing rows."""
    if not rows:
        raise ValueError("No eligible images were selected.")
    signature = expected_signature(cfg)
    root = vector_root(cfg)
    manifest_path = root / "cache_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Prepare vectors first: {manifest_path}")
    root_manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if root_manifest.get("signature") != signature:
        raise ValueError("The vector root contains incompatible encoder features.")
    positions = {row["id"]: position for position, row in enumerate(rows)}
    if len(positions) != len(rows):
        raise ValueError("Duplicate image IDs are not allowed in a feature inventory.")
    features = np.empty((len(rows), FEATURE_DIMENSION), dtype=np.float32)
    enriched = [dict(row) for row in rows]
    matrices = {}
    for (domain, class_name), group in grouped_rows(rows):
        directory = class_directory(cfg, domain, class_name)
        index_path, matrix_path = directory / "index.json", directory / "features.npy"
        if not index_path.is_file() or not matrix_path.is_file():
            raise FileNotFoundError(f"Prepare the complete class cache first: {directory}")
        index = json.loads(index_path.read_text(encoding="utf-8-sig"))
        validate_index(index, group, signature)
        if not index.get("matrix_sha256") or file_hash(matrix_path) != index["matrix_sha256"]:
            raise ValueError(f"Feature matrix is incomplete or changed after extraction: {matrix_path}")
        matrix = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
        try:
            validate_matrix(matrix, len(group))
            for row, entry in zip(group, index["samples"]):
                image_hash = entry.get("image_sha256")
                if (entry["status"] != "ready" or not isinstance(image_hash, str)
                        or len(image_hash) != 64 or not np.isfinite(matrix[entry["row_index"]]).all()):
                    raise ValueError(f"Incomplete or invalid vector for {row['id']}; finish prepare before training.")
                if cfg["data"].get("verify_image_hashes", True):
                    if file_hash(Path(row["_image_path"])) != image_hash:
                        raise ValueError(f"Source image changed after feature extraction: {row['id']}")
                position = positions[row["id"]]
                features[position] = matrix[entry["row_index"]]
                enriched[position].update({"image_sha256": image_hash, "_feature_index": position,
                                           "vector_row": entry["row_index"],
                                           "vector_matrix": str(matrix_path)})
        finally:
            close_matrix(matrix)
        matrices[f"{domain}/{class_name}"] = {
            "rows": len(group), "matrix": str(matrix_path), "matrix_sha256": index["matrix_sha256"],
            "index": str(index_path), "index_sha256": file_hash(index_path),
        }
    cache_info = {"signature": signature, "fingerprint": signature["fingerprint"],
                  "vectors_root": str(root), "feature_dimension": FEATURE_DIMENSION,
                  "count": len(rows), "matrices": matrices,
                  "source_image_hashes_verified": cfg["data"].get("verify_image_hashes", True),
                  "inventory": inventory_info}
    return features, enriched, cache_info
