"""Run DR training from the IRIS project root."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "train.DR"

from .config import PROJECT_ROOT, load_config, project_path, validate_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="train/DR/train.json")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", help="A previous record directory or its last.pt/best.pt checkpoint.")
    group.add_argument("--prepared-record", help="Reuse the frozen split of a preparation record.")
    parser.add_argument("--device", help="Override only the execution device, for example cuda:0 or cpu.")
    args = parser.parse_args()
    os.chdir(PROJECT_ROOT)
    from .engine import checkpoint_path, load_checkpoint, train_experiment
    resume = checkpoint_path(args.resume) if args.resume else None
    prepared = project_path(args.prepared_record) if args.prepared_record else None
    if resume:
        cfg = validate_config(load_checkpoint(resume)["config"])
    elif prepared:
        cfg = validate_config(json.loads((prepared / "config.json").read_text(encoding="utf-8")))
    else:
        cfg = load_config(args.config)
    if args.device:
        cfg["training"]["device"] = args.device
    train_experiment(cfg, resume=resume, prepared=prepared)


if __name__ == "__main__":
    main()
