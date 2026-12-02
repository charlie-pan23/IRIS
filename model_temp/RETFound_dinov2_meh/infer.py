"""Inspect DINOv2 features or run the complete APTOS2019 DR classifier."""

import argparse
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time


SCRIPT_DIR = Path(__file__).resolve().parent
_module_project = SCRIPT_DIR.parents[1]
if str(_module_project) not in sys.path:
    sys.path.insert(0, str(_module_project))
from iris_paths import PROJECT_ROOT, create_run_dir, output_parent, project_path


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parser():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    args.add_argument("--image", "--input", help="Image path; relative paths are resolved from the IRIS root.")
    args.add_argument("--model", choices=("auto", "dinov2", "aptos2019"), default="auto", help="Backend; auto detects the local checkpoint layout.")
    args.add_argument("--weights", help="Local checkpoint. Default: APTOS2019.pth for --model aptos2019, otherwise RETFound_dinov2_meh.pth.")
    args.add_argument("--class-map", help="Optional JSON mapping output indices 0..4 to DR grade and name; see class_map.example.json.")
    args.add_argument("--device", default="auto", help="auto, cpu, cuda, or a CUDA index such as cuda:0.")
    args.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32", help="Reduced precision is CUDA-only.")
    args.add_argument("--image-size", type=int, default=224, help="APTOS2019 requires 224; DINOv2 permits experimental multiples of 14.")
    args.add_argument("--output-dir", help="Parent inside IRIS/output; defaults to output/. Each run has a timestamp_model directory.")
    args.add_argument("--save-blocks", action="store_true", help="Also export all 24 block outputs before the final LayerNorm.")
    args.add_argument("--include-pretraining-heads", action="store_true", help="Also export DINO/iBOT prototype scores, not DR scores; large output.")
    args.add_argument("--head-chunk-size", type=int, default=32, help="Number of patch tokens projected at once by the optional iBOT head.")
    args.add_argument("--save-json", action="store_true", help="Also write every tensor value to outputs.json, in addition to lossless NPZ.")
    args.add_argument("--print-full", action="store_true", help="Print every tensor value as JSON; otherwise print a compact summary.")
    args.add_argument("--cpu-threads", type=int, default=min(8, os.cpu_count() or 1), help="PyTorch CPU thread count.")
    args.add_argument("--seed", type=int, default=0, help="Initialisation seed; loaded model parameters remain unchanged.")
    args.add_argument("--list-devices", action="store_true", help="List available CPU/CUDA devices and exit; no image is required.")
    return args


def select_device(value, torch):
    if value == "auto":
        value = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type == "cpu":
        if device.index is not None:
            raise ValueError("CPU device indices are not supported; use --device cpu.")
        return device
    if device.type != "cuda":
        raise ValueError("Supported devices are cpu and cuda[:index].")
    if not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available in this Python environment.")
    index = 0 if device.index is None else device.index
    if index < 0 or index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {index} does not exist; available count: {torch.cuda.device_count()}.")
    return torch.device("cuda", index)


def read_class_map(value):
    """Validate an explicit user-provided class order, never infer it from weights."""
    if value is None:
        return None
    path = project_path(value)
    mapping = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(mapping, dict) or set(mapping) != {str(index) for index in range(5)}:
        raise ValueError("Class map must contain exactly the keys '0' through '4'.")
    for entry in mapping.values():
        if (not isinstance(entry, dict) or type(entry.get("grade")) is not int
                or entry["grade"] not in range(5) or not isinstance(entry.get("name"), str)
                or not entry["name"].strip()):
            raise ValueError("Each class-map entry requires an integer grade 0..4 and a nonempty name.")
    if {entry["grade"] for entry in mapping.values()} != set(range(5)):
        raise ValueError("Class-map grades must cover 0..4 exactly once.")
    return {"mapping": mapping, "source": str(path), "sha256": file_hash(path), "provenance": "user_supplied"}


def classification_result(arrays, class_map):
    """Keep class indices distinct from medical grade names unless mapped."""
    if "probabilities" not in arrays:
        return None
    index = int(arrays["predicted_class_index"][0])
    entry = class_map["mapping"][str(index)] if class_map else None
    return {"task": "APTOS2019_DR_five_class", "predicted_class_index": index,
            "logits": arrays["logits"][0].tolist(), "class_indices": list(range(5)),
            "probabilities": arrays["probabilities"][0].tolist(),
            "predicted_grade": entry["grade"] if entry else None,
            "predicted_class_name": entry["name"] if entry else None,
            "class_map": class_map, "class_order_stored_in_checkpoint": False,
            "score_meaning": "Softmax class scores; not calibrated disease-risk probabilities"}


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    base_dir = output_parent(args.output_dir)
    import numpy as np
    import torch
    from PIL import Image
    try:
        if __package__:
            from .model import MEAN, STD, collect_outputs, evaluation_transform, load_model
        else:
            from model import MEAN, STD, collect_outputs, evaluation_transform, load_model
    except ModuleNotFoundError as error:
        raise RuntimeError("Missing model dependency. Activate iris and check this model's requirements.txt.") from error

    if args.list_devices:
        devices = [{"device": "cpu", "description": "CPU"}]
        devices.extend({"device": f"cuda:{index}", "description": torch.cuda.get_device_name(index),
                        "vram_bytes": torch.cuda.get_device_properties(index).total_memory}
                       for index in range(torch.cuda.device_count()))
        print(json.dumps(devices, indent=2))
        return 0
    if not args.image:
        cli.error("--image is required unless --list-devices is used")
    if args.image_size < 1:
        cli.error("--image-size must be positive")
    if args.head_chunk_size < 1 or args.cpu_threads < 1:
        cli.error("--head-chunk-size and --cpu-threads must be positive")
    image_path = project_path(args.image)
    default_weights = "weights/DR/APTOS2019.pth" if args.model == "aptos2019" else "weights/DR/RETFound_dinov2_meh.pth"
    weights_path = project_path(args.weights or default_weights)
    for path in (image_path, weights_path):
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
    device = select_device(args.device, torch)
    if args.precision != "fp32" and device.type != "cuda":
        cli.error("--precision fp16/bf16 requires CUDA; use fp32 for CPU")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
            cli.error("The selected CUDA device does not support bf16")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    class_map = read_class_map(args.class_map)
    start = time.perf_counter()
    print(f"Loading {weights_path.name} on {device}...", file=sys.stderr)
    model, heads, load_report = load_model(weights_path, args.image_size, args.include_pretraining_heads, args.model)
    if class_map is not None and load_report["backend"] != "aptos2019":
        raise ValueError("--class-map applies only to the APTOS2019 five-class task model.")
    model = model.to(device)
    heads = {name: head.to(device) for name, head in heads.items()}
    with Image.open(image_path) as opened:
        original_size = list(opened.size)
        original_mode = opened.mode
        tensor = evaluation_transform(args.image_size)(opened.convert("RGB")).unsqueeze(0).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    inference_start = time.perf_counter()
    context = (torch.autocast("cuda", dtype=torch.float16 if args.precision == "fp16" else torch.bfloat16)
               if args.precision != "fp32" else nullcontext())
    with torch.inference_mode(), context:
        outputs = collect_outputs(model, tensor, heads, args.save_blocks, args.head_chunk_size)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - inference_start
    arrays = {name: value.numpy() for name, value in outputs.items()}
    classification = classification_result(arrays, class_map)
    run_dir = create_run_dir(load_report["model_name"], base_dir)
    np.savez_compressed(run_dir / "outputs.npz", **arrays)
    np.save(run_dir / "features.npy", arrays["pooled_features"][0], allow_pickle=False)
    if classification is not None:
        (run_dir / "classification.json").write_text(json.dumps(classification, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    packages = {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "timm", "numpy", "Pillow")}
    summary = {
        "status": "completed", "model": load_report["model_name"], "architecture": load_report["architecture"],
        "project_root": str(PROJECT_ROOT), "image": {"path": str(image_path), "sha256": file_hash(image_path),
                                                     "original_size_wh": original_size, "original_mode": original_mode},
        "weights": {"path": str(weights_path), "bytes": weights_path.stat().st_size, "sha256": file_hash(weights_path)},
        "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "arguments": vars(args),
        "precision": args.precision, "seed": args.seed, "cpu_threads": args.cpu_threads,
        "python": sys.version, "packages": packages, "torch_cuda": torch.version.cuda,
        "preprocessing": {"rgb": True, "image_size": args.image_size, "resize_short_edge": int(args.image_size / (224 / 256 if args.image_size <= 224 else 1)),
                          "crop": "center", "interpolation": "bicubic", "mean": MEAN, "std": STD,
                          "input_shape": list(tensor.shape), "additional_fov_processing": False},
        "load_report": load_report,
        "classification": classification,
        "outputs": {name: {"shape": list(value.shape), "dtype": str(value.dtype),
                           "min": float(value.min()), "max": float(value.max()), "mean": float(value.mean())}
                    for name, value in arrays.items()},
        "output_dir": str(run_dir), "inference_seconds_including_cpu_export": inference_seconds,
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        "output_meaning": ("Task-trained five-class logits and softmax scores; DR grade names require an explicit class map."
                           if classification is not None else
                           "Image representations and optional self-supervised prototype scores; no DR grades or disease probabilities."),
    }
    summary["total_seconds_including_load_and_save"] = time.perf_counter() - start
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.save_json or args.print_full:
        values = {name: value.tolist() for name, value in arrays.items()}
        if args.save_json:
            (run_dir / "outputs.json").write_text(json.dumps(values, allow_nan=False) + "\n", encoding="utf-8")
        if args.print_full:
            print(json.dumps({"summary": summary, "tensors": values}, allow_nan=False))
    if not args.print_full:
        print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
