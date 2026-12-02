"""Train a five-class linear probe on frozen RETFound feature matrices."""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
import json
import math
from pathlib import Path
import shutil
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "train.DR_Sort"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .cache import load_vectors
from .common import (environment_info, file_hash, load_config, new_run, resolve_path,
                     seed_everything, select_device, setup_torch, write_json)
from .inventory import build_partitions, load_inventory
from .metrics import classification_metrics, save_evaluation


MODEL_NAME = "RETFound_dinov2_meh_linear5"
PARTITIONS = ("train", "val", "test", "ood_test")
FEATURE_DIMENSION = 1024
NUM_CLASSES = 5


def _plain(value):
    """Retain JSON-compatible metadata in safe, portable checkpoints."""
    return json.loads(json.dumps(value, default=str, allow_nan=False))


def _atomic_checkpoint(path: Path, document: dict):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(document, temporary)
    temporary.replace(path)


def load_classifier(path: str | Path, device="cpu"):
    """Load only a DR_Sort linear head and its preprocessing metadata."""
    checkpoint = torch.load(resolve_path(path), map_location="cpu", weights_only=True)
    if (not isinstance(checkpoint, dict) or checkpoint.get("schema_version") != 1
            or checkpoint.get("model_name") != MODEL_NAME
            or checkpoint.get("feature_dimension") != FEATURE_DIMENSION
            or checkpoint.get("num_classes") != NUM_CLASSES):
        raise ValueError("Not a supported DR_Sort linear-classifier checkpoint.")
    mapping = checkpoint.get("class_to_label", {})
    if (not isinstance(mapping, dict) or len(mapping) != NUM_CLASSES
            or set(mapping.values()) != set(range(NUM_CLASSES))
            or any(type(value) is not int for value in mapping.values())):
        raise ValueError("The checkpoint does not define exactly five integer DR labels.")
    if not isinstance(checkpoint.get("feature_signature"), dict):
        raise ValueError("The checkpoint has no feature-cache identity.")
    for key in ("feature_mean", "feature_std"):
        value = checkpoint.get(key)
        if (not isinstance(value, torch.Tensor) or tuple(value.shape) != (FEATURE_DIMENSION,)
                or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid checkpoint normalizer: {key}.")
    if torch.any(checkpoint["feature_std"] <= 0):
        raise ValueError("Feature standard deviations must be positive.")
    head = nn.Linear(FEATURE_DIMENSION, NUM_CLASSES)
    head.load_state_dict(checkpoint["head_state"], strict=True)
    if not all(torch.isfinite(value).all() for value in head.state_dict().values()):
        raise ValueError("The classifier contains nonfinite weights.")
    head.to(device).eval()
    return head, checkpoint


def transform_features(features, checkpoint: dict) -> np.ndarray:
    """Apply the exact training-only feature normalizer saved with the head."""
    values = np.asarray(features, dtype=np.float32)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or values.shape[1] != FEATURE_DIMENSION or not np.isfinite(values).all():
        raise ValueError("Expected finite float features with shape (N, 1024).")
    mean = checkpoint["feature_mean"].detach().cpu().numpy().astype(np.float32, copy=False)
    std = checkpoint["feature_std"].detach().cpu().numpy().astype(np.float32, copy=False)
    if mean.shape != (FEATURE_DIMENSION,) or std.shape != mean.shape or np.any(std <= 0):
        raise ValueError("Incompatible feature-normalization arrays.")
    result = np.asarray((values - mean) / std, dtype=np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError("Feature normalization produced nonfinite values.")
    return result


def predict_probabilities(head, features: np.ndarray, device, batch_size=256):
    """Classify already-normalized vectors without loading the image encoder."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != FEATURE_DIMENSION or not np.isfinite(values).all():
        raise ValueError("Classifier features must be finite (N, 1024) arrays.")
    probabilities = []
    head.eval()
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            batch = torch.from_numpy(np.ascontiguousarray(values[start:start + batch_size])).to(device)
            logits = head(batch)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Classifier inference produced nonfinite logits.")
            probabilities.append(logits.softmax(dim=-1).cpu().numpy())
    return np.concatenate(probabilities) if probabilities else np.empty((0, NUM_CLASSES), np.float32)


def _evaluate(head, features, labels, device, batch_size):
    head.eval()
    probabilities, loss_sum = [], 0.0
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(np.ascontiguousarray(features[start:start + batch_size])).to(device)
            target = torch.as_tensor(labels[start:start + batch_size], dtype=torch.long, device=device)
            logits = head(batch)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Validation produced nonfinite logits.")
            loss_sum += float(F.cross_entropy(logits, target, reduction="sum").item())
            probabilities.append(logits.softmax(-1).cpu().numpy())
    result = np.concatenate(probabilities) if probabilities else np.empty((0, NUM_CLASSES), np.float32)
    return result, loss_sum / len(features) if len(features) else None


def _partition_indices(partitions: dict, rows: list[dict], total: int):
    """Reject duplicate sample, patient, source, or identical-image partitions."""
    source = {row["id"]: row for row in rows}
    if len(source) != len(rows):
        raise ValueError("Duplicate IDs in the cached inventory.")
    owners = {field: {} for field in ("id", "patient_group_id", "source_image_id", "image_sha256")}
    result = {}
    for partition in PARTITIONS:
        indices, local_ids = [], set()
        for row in partitions.get(partition, []):
            sample_id = row["id"]
            if sample_id not in source or sample_id in local_ids:
                raise ValueError(f"Unknown or duplicate sample in {partition}: {sample_id}")
            local_ids.add(sample_id)
            current = source[sample_id]
            index = current.get("_feature_index")
            if type(index) is not int or not 0 <= index < total or current["label"] != row["label"]:
                raise ValueError(f"Invalid feature index or label: {sample_id}")
            indices.append(index)
            for field, mapping in owners.items():
                value = current.get(field)
                if value:
                    if value in mapping and mapping[value] != partition:
                        raise ValueError(f"Partition leakage in {field}: {value}")
                    mapping[value] = partition
        if len(indices) != len(set(indices)):
            raise ValueError(f"Duplicate feature rows inside {partition}.")
        result[partition] = np.asarray(indices, dtype=np.int64)
    return result


def _sample_weights(rows: list[dict], mode: str):
    if mode == "none":
        keys = ["all"] * len(rows)
    elif mode == "class":
        keys = [str(row["label"]) for row in rows]
    elif mode == "domain_class":
        keys = [f"{row['domain']}:{row['label']}" for row in rows]
    else:
        raise ValueError("training.balance must be none, class, or domain_class.")
    counts = Counter(keys)
    weights = np.asarray([len(rows) / (len(counts) * counts[key]) for key in keys], dtype=np.float32)
    return weights, dict(sorted(counts.items()))


def _training_config(cfg):
    settings = cfg["training"]
    for name in ("epochs", "batch_size", "patience", "cpu_threads"):
        if type(settings[name]) is not int or settings[name] < 1:
            raise ValueError(f"training.{name} must be a positive integer.")
    for name in ("learning_rate", "weight_decay", "min_delta"):
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"training.{name} must be finite and nonnegative.")
    if settings["learning_rate"] <= 0 or type(settings["standardize"]) is not bool:
        raise ValueError("Training needs a positive learning rate and a boolean standardize setting.")
    return settings


def _checkpoint(head, optimizer, cfg, inventory_info, cache_info, partitions, class_map,
                normalizer, epoch, best_epoch, best_score, best_loss):
    return {
        "schema_version": 1, "model_name": MODEL_NAME,
        "feature_dimension": FEATURE_DIMENSION, "num_classes": NUM_CLASSES,
        "head_state": {name: value.detach().cpu().clone() for name, value in head.state_dict().items()},
        "feature_mean": torch.from_numpy(normalizer[0].copy()),
        "feature_std": torch.from_numpy(normalizer[1].copy()),
        "class_to_label": _plain(class_map), "feature_signature": _plain(cache_info["signature"]),
        "cache_matrices_sha256": {key: value["matrix_sha256"] for key, value in cache_info["matrices"].items()},
        "config": _plain(cfg), "inventory_info": _plain(inventory_info),
        "split_ids": {name: [row["id"] for row in partitions.get(name, [])] for name in PARTITIONS},
        "epoch": int(epoch), "best_epoch": int(best_epoch),
        "best_val_macro_f1": float(best_score), "best_val_loss": float(best_loss),
        "optimizer_state": optimizer.state_dict(),
        "score_meaning": "Softmax class scores; no clinical-risk calibration is claimed.",
    }


def run_training(cfg: dict) -> Path:
    """Train on cached vectors and evaluate the validation-selected checkpoint."""
    cfg = copy.deepcopy(cfg)
    settings = _training_config(cfg)
    directory = new_run(cfg, "train")
    print(f"Training records: {directory}", flush=True)
    started = time.perf_counter()
    write_json(directory / "status.json", {"status": "running", "stage": "loading_features"})
    write_json(directory / "config.json", cfg)
    try:
        device = select_device(settings["device"])
        setup_torch(device, settings["cpu_threads"])
        seed_everything(cfg["seed"])
        records, inventory_info = load_inventory(cfg)
        features, rows, cache_info = load_vectors(cfg, records, inventory_info)
        if (features.shape != (len(rows), FEATURE_DIMENSION) or not np.isfinite(features).all()
                or len({row["_feature_index"] for row in rows}) != len(rows)):
            raise ValueError("The feature cache contains invalid or repeated rows.")
        partitions, split_doc = build_partitions(rows, cfg)
        indices = _partition_indices(partitions, rows, len(features))
        for name in ("train", "val", "test"):
            if not len(indices[name]):
                raise ValueError(f"The {name} partition is empty; increase the sample count or change the split.")
        train_rows = partitions["train"]
        labels = {name: np.asarray([row["label"] for row in partitions.get(name, [])], np.int64)
                  for name in PARTITIONS}
        if set(labels["train"].tolist()) != set(range(NUM_CLASSES)):
            raise ValueError("All five DR classes must be represented in training.")
        class_map = inventory_info["classes"]
        write_json(directory / "inventory.json", inventory_info)
        write_json(directory / "cache.json", cache_info)
        write_json(directory / "splits.json", split_doc)
        split_ids = {name: [row["id"] for row in partitions.get(name, [])] for name in PARTITIONS}
        write_json(directory / "split_ids.json", split_ids)
        membership_fields = ["partition", "id", "domain", "label", "class_name", "image_path",
                             "patient_group_id", "source_image_id", "image_sha256", "split_group_id",
                             "vector_matrix", "vector_row", "feature_index"]
        with (directory / "split_membership.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=membership_fields)
            writer.writeheader()
            for name, selected in partitions.items():
                for row in selected:
                    item = {field: row.get(field) for field in membership_fields}
                    item["partition"] = name
                    item["feature_index"] = row["_feature_index"]
                    writer.writerow(item)

        train_features = features[indices["train"]]
        if settings["standardize"]:
            mean = train_features.mean(axis=0, dtype=np.float64).astype(np.float32)
            std = train_features.std(axis=0, dtype=np.float64).astype(np.float32)
            std[std < 1e-6] = 1.0
        else:
            mean, std = np.zeros(FEATURE_DIMENSION, np.float32), np.ones(FEATURE_DIMENSION, np.float32)
        normalizer = {"feature_mean": torch.from_numpy(mean), "feature_std": torch.from_numpy(std)}
        normalized = {name: transform_features(features[index], normalizer) for name, index in indices.items()}
        np.savez(directory / "normalizer.npz", mean=mean, std=std)
        weights, balance_counts = _sample_weights(train_rows, settings["balance"])
        write_json(directory / "balance.json", {"mode": settings["balance"], "fit_partition": "train",
                                               "group_counts": balance_counts, "mean_weight": float(weights.mean())})
        with (directory / "training_weights.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=["id", "domain", "label", "weight"])
            writer.writeheader()
            for row, weight in zip(train_rows, weights):
                writer.writerow({"id": row["id"], "domain": row["domain"], "label": row["label"], "weight": float(weight)})
        source_dir = directory / "source"
        source_dir.mkdir()
        code_hashes = {}
        for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
            shutil.copyfile(path, source_dir / path.name)
            code_hashes[path.name] = file_hash(path)
        write_json(directory / "environment.json", {"environment": environment_info(), "device": str(device),
                                                    "code_sha256": code_hashes, "backbone_training": False,
                                                    "trainable_parameters": FEATURE_DIMENSION * NUM_CLASSES + NUM_CLASSES})

        head = nn.Linear(FEATURE_DIMENSION, NUM_CLASSES).to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
        dataset = TensorDataset(torch.from_numpy(np.ascontiguousarray(normalized["train"])),
                                torch.from_numpy(labels["train"]), torch.from_numpy(weights))
        generator = torch.Generator().manual_seed(cfg["seed"])
        loader = DataLoader(dataset, batch_size=settings["batch_size"], shuffle=True,
                            num_workers=0, generator=generator, drop_last=False)
        history_fields = ["epoch", "train_loss", "val_loss", "val_accuracy", "val_macro_f1", "learning_rate", "seconds", "is_best"]
        best_score, best_loss = -math.inf, math.inf
        best_epoch, stale_epochs = 0, 0
        history = []
        with (directory / "history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=history_fields)
            writer.writeheader()
            for epoch in range(1, settings["epochs"] + 1):
                epoch_start = time.perf_counter()
                head.train()
                loss_sum = 0.0
                for batch, target, sample_weights in loader:
                    batch, target, sample_weights = batch.to(device), target.to(device), sample_weights.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    logits = head(batch)
                    loss = (F.cross_entropy(logits, target, reduction="none") * sample_weights).mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError("The training loss became nonfinite.")
                    loss.backward()
                    optimizer.step()
                    loss_sum += float(loss.detach().item()) * len(batch)
                val_probabilities, val_loss = _evaluate(head, normalized["val"], labels["val"], device, settings["batch_size"])
                val_metrics = classification_metrics(labels["val"], val_probabilities)
                score = float(val_metrics["macro_f1"])
                better = score > best_score + settings["min_delta"]
                tied_better_loss = (settings["min_delta"] == 0 and abs(score - best_score) <= 1e-12
                                    and val_loss < best_loss - 1e-8)
                is_best = better or tied_better_loss
                if is_best:
                    best_score, best_loss, best_epoch, stale_epochs = score, val_loss, epoch, 0
                else:
                    stale_epochs += 1
                checkpoint = _checkpoint(head, optimizer, cfg, inventory_info, cache_info, partitions, class_map,
                                         (mean, std), epoch, best_epoch, best_score, best_loss)
                _atomic_checkpoint(directory / "last.pth", checkpoint)
                if is_best:
                    _atomic_checkpoint(directory / "best.pth", checkpoint)
                record = {"epoch": epoch, "train_loss": loss_sum / len(dataset), "val_loss": val_loss,
                          "val_accuracy": val_metrics["accuracy"], "val_macro_f1": score,
                          "learning_rate": optimizer.param_groups[0]["lr"],
                          "seconds": time.perf_counter() - epoch_start, "is_best": is_best}
                writer.writerow(record)
                handle.flush()
                history.append(record)
                write_json(directory / "status.json", {"status": "running", "stage": "training", "epoch": epoch,
                                                       "best_epoch": best_epoch, "best_val_macro_f1": best_score})
                print(f"epoch={epoch}/{settings['epochs']} train_loss={record['train_loss']:.5f} "
                      f"val_loss={val_loss:.5f} val_macro_f1={score:.5f} best_epoch={best_epoch}", flush=True)
                if stale_epochs >= settings["patience"]:
                    print(f"Early stopping after {stale_epochs} epochs without validation improvement.", flush=True)
                    break

        best_head, best_checkpoint = load_classifier(directory / "best.pth", device)
        results = {}
        for name in PARTITIONS:
            if len(indices[name]):
                probabilities, loss = _evaluate(best_head, normalized[name], labels[name], device, settings["batch_size"])
                results[name] = save_evaluation(directory, partitions[name], probabilities, class_map, name)
                results[name]["cross_entropy"] = loss
        summary = {"status": "completed", "model_name": MODEL_NAME, "device": str(device),
                   "epochs_completed": len(history), "best_epoch": best_checkpoint["epoch"],
                   "best_val_macro_f1": best_score, "best_val_loss": best_loss,
                   "counts": {name: len(partitions.get(name, [])) for name in PARTITIONS},
                   "feature_signature": cache_info["signature"], "metrics": results,
                   "elapsed_seconds": time.perf_counter() - started,
                   "test_usage": "Test and OOD metrics were computed only after validation selected best.pth.",
                   "normalizer_fit": "Training partition only", "balancing_fit": "Training partition only",
                   "trainable_parameters": FEATURE_DIMENSION * NUM_CLASSES + NUM_CLASSES}
        write_json(directory / "summary.json", summary)
        write_json(directory / "status.json", {"status": "completed", "best_epoch": best_epoch,
                                               "elapsed_seconds": summary["elapsed_seconds"]})
        print(f"Training records: {directory}", flush=True)
        return directory
    except BaseException as error:
        write_json(directory / "status.json", {"status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                                               "error_type": type(error).__name__, "error": str(error),
                                               "elapsed_seconds": time.perf_counter() - started})
        raise


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    result.add_argument("--config", help="IRIS-relative or absolute JSON configuration.")
    result.add_argument("--device", help="Override the classifier device: auto, cpu, or cuda[:index].")
    result.add_argument("--epochs", type=int, help="Override the maximum number of training epochs.")
    result.add_argument("--note", help="Attach a note to the saved configuration.")
    return result


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    cfg = load_config(args.config)
    if args.device:
        cfg["training"]["device"] = args.device
    if args.epochs is not None:
        if args.epochs < 1:
            cli.error("--epochs must be positive.")
        cfg["training"]["epochs"] = args.epochs
    if args.note is not None:
        cfg["note"] = args.note
    run_training(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
