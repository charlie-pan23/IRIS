"""Check split settings or prepare an independently recorded experiment."""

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

from .config import PROJECT_ROOT, load_config, project_path
from .data import build_splits, replay_splits
from .recording import RunRecord, environment_info, utc_now, write_json


def save_split_records(directory, document, exclusions):
    write_json(directory / "data" / "splits.json", document)
    summary = {key: value for key, value in document.items() if key != "datasets"}
    summary["datasets"] = {domain: {key: value for key, value in details.items() if key != "partitions"}
                           for domain, details in document["datasets"].items()}
    write_json(directory / "data" / "summary.json", summary)
    write_json(directory / "data" / "exclusions.json", exclusions)


def prepare_record(cfg, run, parent_record=None):
    from .preprocess import prepare_images
    if parent_record:
        document = json.loads((parent_record / "data" / "splits.json").read_text(encoding="utf-8"))
        partitions = replay_splits(cfg, document)
        exclusions = json.loads((parent_record / "data" / "exclusions.json").read_text(encoding="utf-8"))
    else:
        document, partitions, exclusions, _ = build_splits(cfg)
    save_split_records(run.path, document, exclusions)
    run.logger.info("Partition sizes: %s", document["counts"])
    for domain, details in document["datasets"].items():
        run.logger.info("%s: %s (requested pool=%d, actual pool=%d)", domain, details["counts"],
                        details["requested_pool_size"], details["actual_pool_size"])
    mask_paths = prepare_images(partitions, run.path, cfg, run.logger)
    return document, partitions, mask_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="train/DR/train.json")
    parser.add_argument("--check-only", action="store_true", help="Inspect splits without writing records or preparing images.")
    args = parser.parse_args()
    os.chdir(PROJECT_ROOT)
    cfg = load_config(args.config)
    if args.check_only:
        document, _, _, _ = build_splits(cfg)
        summary = {"counts": document["counts"], "checks": document["checks"],
                   "datasets": {name: {key: item[key] for key in ("requested_pool_size", "actual_pool_size", "counts")}
                                for name, item in document["datasets"].items()}}
        print(json.dumps(summary, indent=2))
        return
    run = RunRecord(cfg, kind="preparation")
    try:
        run.snapshot_code()
        write_json(run.path / "environment.json", environment_info())
        run.update(status="preparing")
        prepare_record(cfg, run)
        run.update(status="prepared", finished_at=utc_now())
    except BaseException as exc:
        run.logger.error("Preparation failed: %s", exc)
        (run.path / "logs" / "exception.txt").write_text(traceback.format_exc(), encoding="utf-8")
        run.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", finished_at=utc_now(), error=repr(exc))
        raise
    finally:
        run.close()


if __name__ == "__main__":
    main()
