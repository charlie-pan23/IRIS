"""Classify one fundus image using a matched frozen encoder and DR_Sort head."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "train.DR_Sort"

import torch
from PIL import Image

from .cache import expected_signature
from .common import (CLASSES, atomic_npy, environment_info, file_hash, new_run,
                     resolve_path, seed_everything, select_device, setup_torch,
                     validate_config, write_json)
from .train import load_classifier, predict_probabilities, transform_features


def predict(checkpoint_path, image_path, device_override=None, weights_override=None):
    checkpoint_path, image_path = resolve_path(checkpoint_path), resolve_path(image_path)
    head, checkpoint = load_classifier(checkpoint_path, "cpu")
    cfg = validate_config(checkpoint["config"])
    if checkpoint["class_to_label"] != CLASSES:
        raise ValueError("The classifier must use the explicit DR grade mapping from the manifest")
    if weights_override:
        cfg["extraction"]["weights"] = str(resolve_path(weights_override))
    directory = new_run(cfg, "predict")
    started = time.perf_counter()
    write_json(directory / "status.json", {"status": "running"})
    write_json(directory / "config.json", cfg)
    print(f"Prediction run: {directory}", flush=True)
    try:
        signature = expected_signature(cfg)
        if signature != checkpoint["feature_signature"]:
            raise ValueError("Encoder, preprocessing, precision or source version differs from classifier training")
        settings = cfg["extraction"]
        device = select_device(device_override or settings["device"])
        setup_torch(device, settings["cpu_threads"])
        seed_everything(cfg["seed"])
        if settings["precision"] != "fp32" and device.type != "cuda":
            raise ValueError("This classifier expects CUDA reduced-precision features; use CUDA or a matching fp32 classifier")
        if settings["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("The selected CUDA device does not support bf16")
        from model_temp.RETFound_dinov2_meh.model import evaluation_transform, load_model

        encoder, _, load_report = load_model(resolve_path(settings["weights"]), settings["image_size"], False, "dinov2")
        encoder.to(device).requires_grad_(False).eval()
        with Image.open(image_path) as image:
            original_size = list(image.size)
            tensor = evaluation_transform(settings["image_size"])(image.convert("RGB")).unsqueeze(0).to(device)
        context = (torch.autocast("cuda", dtype=torch.float16 if settings["precision"] == "fp16" else torch.bfloat16)
                   if settings["precision"] != "fp32" else nullcontext())
        with torch.inference_mode(), context:
            features = encoder.forward_head(encoder.forward_features(tensor), pre_logits=True)
        if features.shape != (1, 1024) or not torch.isfinite(features).all():
            raise FloatingPointError("The encoder did not return a finite 1024-D vector")
        values = features.float().cpu().numpy()
        normalized = transform_features(values, checkpoint)
        head.to(device).eval()
        probabilities = predict_probabilities(head, normalized, device)[0]
        grade = int(probabilities.argmax())
        names = {label: name for name, label in checkpoint["class_to_label"].items()}
        result = {"predicted_grade": grade, "predicted_class_name": names[grade],
                  "class_to_label": checkpoint["class_to_label"], "probabilities": probabilities.tolist(),
                  "score_meaning": "Softmax class scores, not calibrated clinical risk probabilities",
                  "image": {"path": str(image_path), "sha256": file_hash(image_path), "size_wh": original_size},
                  "checkpoint": {"path": str(checkpoint_path), "sha256": file_hash(checkpoint_path)},
                  "feature_signature": signature}
        atomic_npy(directory / "features.npy", values[0])
        write_json(directory / "classification.json", result)
        write_json(directory / "summary.json", {"status": "completed", "classification": result,
                                                "device": str(device), "load_report": load_report,
                                                "environment": environment_info(),
                                                "elapsed_seconds": time.perf_counter() - started})
        write_json(directory / "status.json", {"status": "completed"})
        print(f"predicted_grade={grade} class={names[grade]} probabilities={probabilities.tolist()}", flush=True)
        return directory
    except BaseException as error:
        write_json(directory / "status.json", {"status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="IRIS-relative or absolute DR_Sort best.pth")
    parser.add_argument("--image", required=True, help="IRIS-relative or absolute RGB fundus image")
    parser.add_argument("--device", help="auto, cpu, cuda, or cuda:index")
    parser.add_argument("--weights", help="Relocated encoder checkpoint; SHA-256 must still match training")
    args = parser.parse_args(argv)
    predict(args.checkpoint, args.image, args.device, args.weights)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
