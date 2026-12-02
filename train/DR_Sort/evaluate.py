"""Re-evaluate a saved DR_Sort checkpoint on its exact recorded partition."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "train.DR_Sort"

from .cache import load_vectors
from .common import (environment_info, file_hash, new_run, resolve_path, seed_everything,
                     select_device, setup_torch, write_json)
from .inventory import load_inventory
from .metrics import save_evaluation
from .train import PARTITIONS, _partition_indices, load_classifier, predict_probabilities, transform_features


def run_evaluation(checkpoint_path, partition="test", device_override=None):
    """Replay saved IDs rather than choosing a new split during evaluation."""
    if partition not in PARTITIONS:
        raise ValueError(f"Unknown evaluation partition: {partition}")
    checkpoint_path = resolve_path(checkpoint_path)
    head, checkpoint = load_classifier(checkpoint_path, "cpu")
    cfg = copy.deepcopy(checkpoint["config"])
    device = select_device(device_override or cfg["training"]["device"])
    setup_torch(device, cfg["training"]["cpu_threads"])
    seed_everything(cfg["seed"])
    directory = new_run(cfg, "evaluate")
    print(f"Evaluation records: {directory}", flush=True)
    started = time.perf_counter()
    write_json(directory / "status.json", {"status": "running", "partition": partition})
    write_json(directory / "config.json", cfg)
    try:
        records, inventory_info = load_inventory(cfg)
        for key in ("manifest_sha256", "sample_index_sha256"):
            if inventory_info.get(key) != checkpoint["inventory_info"].get(key):
                raise ValueError(f"Current inventory differs from the training inventory: {key}")
        features, rows, cache_info = load_vectors(cfg, records, inventory_info)
        if cache_info["signature"] != checkpoint["feature_signature"]:
            raise ValueError("The current feature cache does not match the classifier's encoder and preprocessing.")
        actual_matrix_hashes = {key: value["matrix_sha256"] for key, value in cache_info["matrices"].items()}
        if actual_matrix_hashes != checkpoint.get("cache_matrices_sha256"):
            raise ValueError("The feature matrices differ from the exact data used to train this checkpoint.")
        by_id = {row["id"]: row for row in rows}
        partitions = {}
        for name in PARTITIONS:
            ids = checkpoint["split_ids"].get(name, [])
            missing = [sample_id for sample_id in ids if sample_id not in by_id]
            if missing:
                raise ValueError(f"Missing saved evaluation samples: {missing[:5]}")
            partitions[name] = [by_id[sample_id] for sample_id in ids]
        indices = _partition_indices(partitions, rows, len(features))
        if not len(indices[partition]):
            raise ValueError(f"The checkpoint contains no {partition} samples.")
        values = transform_features(features[indices[partition]], checkpoint)
        head.to(device).eval()
        probabilities = predict_probabilities(head, values, device, cfg["training"]["batch_size"])
        metrics = save_evaluation(directory, partitions[partition], probabilities, checkpoint["class_to_label"], partition)
        summary = {"status": "completed", "partition": partition, "count": len(values),
                   "checkpoint": str(checkpoint_path), "checkpoint_sha256": file_hash(checkpoint_path),
                   "feature_signature": cache_info["signature"], "device": str(device),
                   "environment": environment_info(), "metrics": metrics,
                   "elapsed_seconds": time.perf_counter() - started,
                   "split_policy": "Exact saved checkpoint IDs; no new split or parameter fitting."}
        write_json(directory / "summary.json", summary)
        write_json(directory / "status.json", {"status": "completed", "count": len(values)})
        print(f"Evaluation records: {directory}", flush=True)
        return directory
    except BaseException as error:
        write_json(directory / "status.json", {"status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                                               "error_type": type(error).__name__, "error": str(error)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="IRIS-relative or absolute DR_Sort best.pth or last.pth.")
    parser.add_argument("--partition", choices=PARTITIONS, default="test")
    parser.add_argument("--device", help="Override the classifier device: auto, cpu, or cuda[:index].")
    args = parser.parse_args(argv)
    run_evaluation(args.checkpoint, args.partition, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
