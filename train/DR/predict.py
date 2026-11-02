"""Predict DR grades for a single image or a directory of images."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import traceback

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "train.DR"

from .config import PROJECT_ROOT, project_path, validate_config
from .recording import RunRecord, environment_info, utc_now, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--raw", action="store_true", help="Apply FOV masking, crop, padding and 512-pixel resize to raw photographs.")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    os.chdir(PROJECT_ROOT)
    import torch
    from PIL import Image
    from .dataset import evaluation_transform
    from .engine import checkpoint_path, load_checkpoint, select_device
    from .gdrnet.algorithms import GradingModel
    from .preprocess import raw_to_prepared
    checkpoint = checkpoint_path(args.checkpoint)
    state = load_checkpoint(checkpoint)
    cfg = validate_config(state["config"])
    if args.device:
        cfg["training"]["device"] = args.device
    run = RunRecord(cfg, kind="inference", parent=str(checkpoint))
    try:
        run.snapshot_code()
        device = select_device(cfg["training"]["device"])
        write_json(run.path / "environment.json", environment_info(device))
        source = project_path(args.input)
        if source.is_dir():
            paths = sorted(path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"))
        else:
            paths = [source] if source.is_file() else []
        if not paths:
            raise ValueError("No input images were found.")
        model = GradingModel(cfg, initialize=False).to(device)
        model.load_state_dict(state["model_state_dict"])
        model.eval()
        transform = evaluation_transform(cfg)
        names = [name for name, _ in sorted(state["class_to_label"].items(), key=lambda item: item[1])]
        predictions = []
        run.update(status="predicting", input_stage="raw_fundus" if args.raw else "prepared_fundus")
        for path in paths:
            with Image.open(path) as opened:
                image = opened.convert("RGB")
            if args.raw:
                image = raw_to_prepared(image)
            elif image.width != image.height:
                raise ValueError(f"Expected a square prepared image; use --raw for raw photographs: {path}")
            with torch.inference_mode():
                tensor = transform(image).unsqueeze(0).to(device)
                logits = model(tensor)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError(f"Nonfinite prediction: {path}")
                probabilities = torch.softmax(logits, dim=1)[0].cpu().tolist()
            grade = max(range(5), key=lambda i: probabilities[i])
            predictions.append({"image_id": path.stem, "input_path": str(path), "predicted_grade": grade,
                                "predicted_class": names[grade], "probabilities": probabilities,
                                "model_version": checkpoint.parent.parent.name,
                                "checkpoint_epoch": state["epoch"]})
            write_json(run.path / "predictions" / "results.json", predictions)
            run.logger.info("%s: grade=%d", path.name, grade)
        run.update(status="completed", finished_at=utc_now(), image_count=len(predictions))
    except BaseException as exc:
        (run.path / "logs" / "exception.txt").write_text(traceback.format_exc(), encoding="utf-8")
        run.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                   finished_at=utc_now(), error=repr(exc))
        raise
    finally:
        run.close()


if __name__ == "__main__":
    main()
