"""Prepare restartable, class-level 1024-D RETFound feature matrices."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import json
import os
from pathlib import Path
import sys
import time
import traceback

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "train.DR_Sort"

import numpy as np
import torch
from PIL import Image

from .cache import (CACHE_SCHEMA, FEATURE_DIMENSION, class_directory, close_matrix,
                    expected_signature, grouped_rows, object_hash, row_spec, validate_index, validate_matrix)
from .common import (atomic_npy, environment_info, file_hash, load_config, new_run, resolve_path,
                     seed_everything, select_device, setup_torch, vector_root, write_json)
from .inventory import load_inventory


def parser():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    cli.add_argument("--config", help="IRIS-relative or absolute DR_Sort JSON configuration.")
    cli.add_argument("--device", help="Override extraction device: auto, cpu, cuda[:index].")
    cli.add_argument("--batch-size", type=int, help="Override extraction batch size.")
    cli.add_argument("--precision", choices=("fp32", "fp16", "bf16"), help="Override feature compute precision.")
    cli.add_argument("--limit-per-class", type=int, help="Process at most this many unfinished images per class in this run.")
    return cli


def write_failures(path, failures):
    fields = ("id", "domain", "class_name", "image_path", "error")
    with Path(path).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(failures)


def open_class_cache(cfg, group, signature):
    domain, class_name = group[0]["domain"], group[0]["class_name"]
    directory = class_directory(cfg, domain, class_name)
    directory.mkdir(parents=True, exist_ok=True)
    index_path, matrix_path = directory / "index.json", directory / "features.npy"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8-sig"))
        validate_index(index, group, signature)
    else:
        if matrix_path.exists():
            raise ValueError(f"Orphan matrix without row index: {matrix_path}. Inspect it before regenerating.")
        index = {"schema_version": CACHE_SCHEMA, "signature": signature,
                 "row_spec_sha256": object_hash([row_spec(row) for row in group]),
                 "samples": [dict(row_spec(row), row_index=position, status="pending", image_sha256=None, error=None)
                             for position, row in enumerate(group)]}
        write_json(index_path, index)
    if not matrix_path.is_file():
        if any(entry["status"] != "pending" for entry in index["samples"]):
            raise ValueError(f"Feature matrix is missing despite completed index rows: {matrix_path}")
        atomic_npy(matrix_path, np.full((len(group), FEATURE_DIMENSION), np.nan, dtype=np.float32))
    matrix = np.load(matrix_path, mmap_mode="r+", allow_pickle=False)
    try:
        validate_matrix(matrix, len(group))
        if index.get("matrix_sha256") and file_hash(matrix_path) != index["matrix_sha256"]:
            raise ValueError(f"Completed feature matrix changed: {matrix_path}")
    except Exception:
        close_matrix(matrix)
        raise
    return directory, index, matrix


def prepare(cfg, limit_per_class=None):
    """Extract only unfinished vectors, preserving row identities across restarts."""
    settings = cfg["extraction"]
    if settings["batch_size"] < 1 or (limit_per_class is not None and limit_per_class < 1):
        raise ValueError("Batch size and per-class limit must be positive.")
    root = vector_root(cfg)
    run = new_run(cfg, "prepare")
    write_json(run / "config.json", cfg)
    write_json(run / "environment.json", environment_info())
    started = time.monotonic()
    failures = []
    class_results = {}
    locked = False
    lock_path = root / ".prepare.lock"
    model = None
    load_report = None
    device = None
    counters = {"new_vectors": 0, "reused_vectors": 0, "failed_attempts": 0}
    print(f"Preparation run: {run}", flush=True)
    try:
        root.mkdir(parents=True, exist_ok=True)
        try:
            with lock_path.open("x", encoding="utf-8") as handle:
                json.dump({"pid": os.getpid(), "run": str(run)}, handle)
            locked = True
        except FileExistsError as error:
            raise RuntimeError(f"Another extraction owns {lock_path}. After an interrupted process, verify it has stopped before removing this lock.") from error
        signature = expected_signature(cfg)
        root_manifest = root / "cache_manifest.json"
        if root_manifest.is_file():
            stored = json.loads(root_manifest.read_text(encoding="utf-8-sig"))
            if stored.get("signature") != signature:
                raise ValueError("Vector root signature mismatch. Use a separate vector cache for changed weights, precision or preprocessing.")
        write_json(root_manifest, {"schema_version": CACHE_SCHEMA, "signature": signature,
                                   "layout": "dataset/class/features.npy and index.json", "last_prepare_run": str(run)})
        rows, inventory = load_inventory(cfg)
        write_json(run / "inventory.json", inventory)
        seed_everything(cfg["seed"])
        for (domain, class_name), group in grouped_rows(rows):
            directory, index, matrix = open_class_cache(cfg, group, signature)
            class_key = f"{domain}/{class_name}"
            index_path = directory / "index.json"
            attempted, reused = 0, 0
            pending_tensors, pending_entries = [], []
            progress_ready = sum(entry["status"] == "ready" for entry in index["samples"])
            last_progress_ready = progress_ready
            last_progress_at = time.monotonic()
            try:
                def report_progress():
                    nonlocal last_progress_ready, last_progress_at
                    now = time.monotonic()
                    if progress_ready - last_progress_ready >= 100 or now - last_progress_at >= 15:
                        print(f"{class_key}: ready={progress_ready}/{len(group)}, reused_verified={reused}", flush=True)
                        last_progress_ready, last_progress_at = progress_ready, now

                def commit_batch():
                    nonlocal model, load_report, device, progress_ready
                    if not pending_tensors:
                        return
                    if model is None:
                        from model_temp.RETFound_dinov2_meh.model import load_model

                        device = select_device(settings["device"])
                        if settings["precision"] != "fp32" and device.type != "cuda":
                            raise ValueError("fp16/bf16 feature extraction requires CUDA.")
                        setup_torch(device, settings["cpu_threads"])
                        if settings["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
                            raise ValueError("The selected CUDA device does not support bf16.")
                        print(f"Loading frozen RETFound on {device}...", flush=True)
                        model, _, load_report = load_model(resolve_path(settings["weights"]), settings["image_size"], False, "dinov2")
                        model = model.to(device).requires_grad_(False).eval()
                        write_json(run / "model.json", {"signature": signature, "load_report": load_report})
                        if device.type == "cuda":
                            torch.cuda.reset_peak_memory_stats(device)
                    context = (torch.autocast("cuda", dtype=torch.float16 if settings["precision"] == "fp16" else torch.bfloat16)
                               if settings["precision"] != "fp32" else nullcontext())
                    batch = torch.stack(pending_tensors).to(device)
                    with torch.inference_mode(), context:
                        tokens = model.forward_features(batch)
                        vectors = model.forward_head(tokens, pre_logits=True)
                    if vectors.shape != (len(pending_entries), FEATURE_DIMENSION) or not torch.isfinite(vectors).all():
                        raise FloatingPointError("Encoder returned invalid 1024-D feature vectors.")
                    values = vectors.float().cpu().numpy()
                    for entry, vector in zip(pending_entries, values):
                        matrix[entry["row_index"]] = vector
                    matrix.flush()
                    for entry in pending_entries:
                        entry.update(status="ready", error=None)
                    write_json(index_path, index)
                    counters["new_vectors"] += len(pending_entries)
                    progress_ready += len(pending_entries)
                    pending_tensors.clear()
                    pending_entries.clear()
                    report_progress()

                from model_temp.RETFound_dinov2_meh.model import evaluation_transform

                transform = evaluation_transform(settings["image_size"])
                for row, entry in zip(group, index["samples"]):
                    image_path = Path(row["_image_path"])
                    if entry["status"] == "ready":
                        if not np.isfinite(matrix[entry["row_index"]]).all():
                            raise ValueError(f"Completed feature row is corrupted: {row['id']}")
                        if file_hash(image_path) != entry.get("image_sha256"):
                            raise ValueError(f"Source image changed since caching: {row['id']}")
                        reused += 1
                        counters["reused_vectors"] += 1
                        report_progress()
                        continue
                    if limit_per_class is not None and attempted >= limit_per_class:
                        continue
                    attempted += 1
                    try:
                        image_hash = file_hash(image_path)
                        with Image.open(image_path) as opened:
                            tensor = transform(opened.convert("RGB"))
                    except (OSError, ValueError) as error:
                        entry.update(status="failed", error=f"{type(error).__name__}: {error}")
                        matrix[entry["row_index"]] = np.nan
                        matrix.flush()
                        write_json(index_path, index)
                        failures.append(dict(row_spec(row), error=entry["error"]))
                        counters["failed_attempts"] += 1
                        continue
                    if not torch.isfinite(tensor).all():
                        raise FloatingPointError(f"Nonfinite image tensor: {row['id']}")
                    entry.update(image_sha256=image_hash, error=None)
                    pending_tensors.append(tensor)
                    pending_entries.append(entry)
                    if len(pending_entries) == settings["batch_size"]:
                        commit_batch()
                commit_batch()
                ready_count = sum(entry["status"] == "ready" for entry in index["samples"])
                failed_count = sum(entry["status"] == "failed" for entry in index["samples"])
                if ready_count == len(group):
                    matrix.flush()
                    index["matrix_sha256"] = file_hash(directory / "features.npy")
                else:
                    index.pop("matrix_sha256", None)
                write_json(index_path, index)
                result = {"planned": len(group), "ready": ready_count, "failed": failed_count,
                          "pending": len(group) - ready_count - failed_count,
                          "reused_this_run": reused, "attempted_this_run": attempted,
                          "matrix": str(directory / "features.npy"), "index": str(index_path)}
                class_results[class_key] = result
                print(f"{class_key}: ready={ready_count}/{len(group)}, failed={failed_count}, reused={reused}", flush=True)
            finally:
                matrix.flush()
                close_matrix(matrix)
        ready_total = sum(item["ready"] for item in class_results.values())
        failed_total = sum(item["failed"] for item in class_results.values())
        complete = ready_total == len(rows)
        summary = {"status": "completed" if complete else "partial", "run": str(run),
                   "vectors_root": str(root), "signature": signature, "total_images": len(rows),
                   "ready_vectors": ready_total, "failed_vectors": failed_total,
                   "remaining_vectors": len(rows) - ready_total, "classes": class_results,
                   "limit_per_class": limit_per_class, "counters": counters,
                   "elapsed_seconds": time.monotonic() - started, "device": str(device) if device else None,
                   "model_loaded": model is not None,
                   "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device is not None and device.type == "cuda" else None}
        write_json(run / "summary.json", summary)
        print(json.dumps({key: summary[key] for key in ("status", "ready_vectors", "total_images", "run")}), flush=True)
        return 2 if failed_total else 0
    except BaseException as error:
        write_json(run / "summary.json", {"status": "failed", "error": f"{type(error).__name__}: {error}",
                                          "run": str(run), "elapsed_seconds": time.monotonic() - started,
                                          "counters": counters, "completed_classes": class_results})
        (run / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        write_failures(run / "failures.csv", failures)
        if locked:
            lock_path.unlink(missing_ok=True)


def main(argv=None):
    args = parser().parse_args(argv)
    cfg = load_config(args.config)
    for argument, key in ((args.device, "device"), (args.batch_size, "batch_size"), (args.precision, "precision")):
        if argument is not None:
            cfg["extraction"][key] = argument
    return prepare(cfg, args.limit_per_class)


if __name__ == "__main__":
    raise SystemExit(main())
