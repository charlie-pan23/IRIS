"""Matched frozen RETFound encoder + five-class head, independent of training code."""
from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path

from tools import IRISError
from .results import RunContext, file_hash, resource_path, write_json


CLASSES = {"nodr": 0, "mild_npdr": 1, "moderate_npdr": 2, "severe_npdr": 3, "pdr": 4}
LABELS = ["No DR", "Mild non-proliferative DR", "Moderate non-proliferative DR", "Severe non-proliferative DR", "Proliferative DR"]


def validate_contract(checkpoint: dict, deployment: dict) -> dict:
    """Preserve historical provenance; validate actual deployed implementation."""
    import torch
    from . import retfound
    if (checkpoint.get("schema_version") != 1 or checkpoint.get("model_name") != "RETFound_dinov2_meh_linear5"
            or checkpoint.get("feature_dimension") != 1024 or checkpoint.get("num_classes") != 5
            or checkpoint.get("class_to_label") != CLASSES):
        raise ValueError("Unsupported classifier identity or DR class order")
    signature = checkpoint["feature_signature"]
    settings = signature["settings"]
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(",", ":"),
                                      ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    if digest != signature["fingerprint"] or signature != deployment["training_feature_signature"]:
        raise ValueError("Historical training signature does not match the deployed baseline")
    expected_preprocessing = {"rgb": True, "resize_short_edge": 256, "center_crop": 224,
                              "interpolation": "bicubic", "mean": list(retfound.MEAN), "std": list(retfound.STD)}
    if (settings["architecture"] != retfound.ARCHITECTURE or settings["preprocessing"] != expected_preprocessing
            or settings["compute_precision"] != "fp32" or settings["feature_dimension"] != 1024
            or settings["stored_dtype"] != "float32" or settings["tf32"] is not False
            or settings["pooling"] != "forward_head(forward_features(image), pre_logits=True): normalized CLS"):
        raise ValueError("Unsupported encoder/preprocessing/precision contract")
    if file_hash(Path(retfound.__file__)) != settings["encoder_code_sha256"]:
        raise ValueError("Formal RETFound encoder bytes differ from the trained baseline")
    if deployment["encoder_sha256"] != settings["weights_sha256"]:
        raise ValueError("Encoder weight identity differs from the trained baseline")
    versions = {name: importlib.metadata.version(name) for name in settings["library_versions"]}
    if versions != settings["library_versions"]:
        raise ValueError(f"Runtime library versions differ: expected {settings['library_versions']}, found {versions}")
    for key in ("feature_mean", "feature_std"):
        tensor = checkpoint.get(key)
        if not isinstance(tensor, torch.Tensor) or tensor.shape != (1024,) or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid feature standardization: {key}")
    if torch.any(checkpoint["feature_std"] <= 0):
        raise ValueError("Feature standard deviations must be positive")
    return signature


def classify(ctx: RunContext) -> dict:
    import numpy as np
    import torch
    from PIL import Image
    from .retfound import evaluation_transform, load_model

    deployment = ctx.manifest["dr"]
    encoder_path = resource_path(deployment["encoder"])
    head_path = resource_path(deployment["head"])
    encoder = head = tensor = features = None
    try:
        checkpoint = torch.load(head_path, map_location="cpu", weights_only=True)
        signature = validate_contract(checkpoint, deployment)
        head = torch.nn.Linear(1024, 5)
        head.load_state_dict(checkpoint["head_state"], strict=True)
        if not all(torch.isfinite(value).all() for value in head.state_dict().values()):
            raise ValueError("Classifier weights contain nonfinite values")
        encoder, _, load_report = load_model(encoder_path, 224, False, "dinov2")
        encoder.to(ctx.device).requires_grad_(False).eval()
        with Image.open(ctx.original_image) as image:
            tensor = evaluation_transform(224)(image.convert("RGB")).unsqueeze(0).to(ctx.device)
        with torch.inference_mode():
            features = encoder.forward_head(encoder.forward_features(tensor), pre_logits=True)
        values = features.float().cpu().numpy()
        if values.shape != (1, 1024) or not np.isfinite(values).all():
            raise ValueError("Expected a finite 1024-dimensional image representation")
        mean = checkpoint["feature_mean"].cpu().numpy().astype(np.float32, copy=False)
        std = checkpoint["feature_std"].cpu().numpy().astype(np.float32, copy=False)
        normalized = np.ascontiguousarray((values - mean) / std, dtype=np.float32)
        head.to(ctx.device).eval()
        with torch.inference_mode():
            logits = head(torch.from_numpy(normalized).to(ctx.device))
            probabilities = logits.softmax(-1).float().cpu().numpy()[0]
        if not np.isfinite(probabilities).all() or abs(float(probabilities.sum()) - 1.0) > 1e-5:
            raise ValueError("Classifier returned invalid scores")
        grade = int(probabilities.argmax())
        folder = ctx.run_dir / "dr"
        folder.mkdir()
        np.save(folder / "features.npy", values[0], allow_pickle=False)
        result = {"status": "COMPLETED", "grade": grade, "class_name": list(CLASSES)[grade],
                  "label": LABELS[grade], "class_to_label": CLASSES,
                  "class_scores": probabilities.tolist(),
                  "score_meaning": "Softmax class scores, not calibrated clinical risk probabilities",
                  "baseline": "epoch-30 frozen RETFound + Linear(1024,5); experimental grading baseline",
                  "expected_head_sha256": deployment["head_sha256"], "expected_encoder_sha256": deployment["encoder_sha256"],
                  "weight_integrity": {entry["role"]: entry for entry in ctx.manifest["integrity"]["weights"] if entry["group"] == "DR"},
                  "feature_contract_checked": True,
                  "training_feature_signature": signature, "load_report": load_report,
                  "features": ctx.artifact(folder / "features.npy")}
        write_json(folder / "classification.json", result)
        return result
    except Exception as cause:
        raise IRISError("DR_INFERENCE_FAILED", "DR grading failed.", stage="dr",
                        details={"head": head_path, "encoder": encoder_path, "device": ctx.device}) from cause
    finally:
        del encoder, head, tensor, features
        gc.collect()
        torch.cuda.empty_cache()
