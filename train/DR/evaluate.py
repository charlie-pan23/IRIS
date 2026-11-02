"""Evaluate a saved checkpoint against its original frozen partitions."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "train.DR"

from .config import PROJECT_ROOT, validate_config
from .data import replay_splits
from .recording import RunRecord, environment_info, utc_now, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--partition", choices=("all", "train", "val", "test", "ood_test"), default="all")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    os.chdir(PROJECT_ROOT)
    from .dataset import make_loader
    from .engine import checkpoint_path, class_names, document_hash, load_checkpoint, parent_record, select_device
    from .gdrnet.algorithms import GradingModel
    from .metrics import evaluate_model
    from .prepare import save_split_records
    path = checkpoint_path(args.checkpoint)
    state = load_checkpoint(path)
    cfg = validate_config(state["config"])
    if args.device:
        cfg["training"]["device"] = args.device
    run = RunRecord(cfg, kind="evaluation", parent=str(path))
    try:
        run.snapshot_code()
        device = select_device(cfg["training"]["device"])
        write_json(run.path / "environment.json", environment_info(device))
        parent = parent_record(path)
        document = json.loads((parent / "data" / "splits.json").read_text(encoding="utf-8"))
        if document_hash(document) != state["split_sha256"]:
            raise ValueError("Checkpoint and saved split fingerprints differ.")
        partitions = replay_splits(cfg, document)
        exclusions = json.loads((parent / "data" / "exclusions.json").read_text(encoding="utf-8"))
        save_split_records(run.path, document, exclusions)
        model = GradingModel(cfg, initialize=False).to(device)
        model.load_state_dict(state["model_state_dict"])
        results = {}
        run.update(status="evaluating", checkpoint_epoch=state["epoch"])
        keys = ("train", "val", "test", "ood_test") if args.partition == "all" else (args.partition,)
        for key in keys:
            if not partitions[key]:
                run.logger.info("Skipping empty partition: %s", key)
                continue
            loader = make_loader(partitions[key], cfg, document["domain_to_index"], device)
            results[key] = evaluate_model(model, loader, device, run.path / "evaluation" / key, class_names(document))
        write_json(run.path / "evaluation" / "summary.json", results)
        run.update(status="completed", finished_at=utc_now(), evaluated_partitions=list(results))
        run.logger.info("Evaluation results: %s", run.path)
    except BaseException as exc:
        (run.path / "logs" / "exception.txt").write_text(traceback.format_exc(), encoding="utf-8")
        run.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                   finished_at=utc_now(), error=repr(exc))
        raise
    finally:
        run.close()


if __name__ == "__main__":
    main()
