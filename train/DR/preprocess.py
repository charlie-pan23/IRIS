"""Prepare aligned FOV masks without recropping already prepared images."""

from __future__ import annotations

from pathlib import Path
import warnings

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from .gdrnet.fov import get_mask
from .recording import write_json

MASK_VERSION = "dgdr-circle-current-coordinates-v1"


def fov_mask(image: Image.Image) -> Image.Image:
    array = np.asarray(image.convert("RGB"))
    if min(array.shape[:2]) < 16 or np.ptp(array) == 0:
        raise ValueError("A constant or tiny image cannot provide a valid FOV mask.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        try:
            mask, _, center, radius = get_mask(array)
        except (ValueError, IndexError, RuntimeWarning, OverflowError, cv2.error) as exc:
            raise ValueError(f"FOV detection failed: {exc}") from exc
    if not np.isfinite(center).all() or radius <= 0 or np.mean(mask > 0) < 0.01:
        raise ValueError("FOV detection returned an invalid or near-empty mask.")
    return Image.fromarray((mask > 0).astype(np.uint8) * 255, mode="L")


def raw_to_prepared(image: Image.Image) -> Image.Image:
    """Apply the original crop, square padding and 512-pixel resize to new images."""
    image = image.convert("RGB")
    mask = np.asarray(fov_mask(image))
    array = np.asarray(image).copy()
    array[mask == 0] = 0
    ys, xs = np.where(mask > 0)
    array = array[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    height, width = array.shape[:2]
    side = max(height, width)
    square = np.zeros((side, side, 3), dtype=np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    square[top:top + height, left:left + width] = array
    return Image.fromarray(cv2.resize(square, (512, 512), interpolation=cv2.INTER_LINEAR))


def prepare_images(partitions: dict, directory: Path, cfg: dict, logger):
    mask_paths = {}
    train_ids = {row["id"] for row in partitions["train"]}
    rows = [row for key in ("train", "val", "test", "ood_test") for row in partitions[key]]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Images are repeated across the active partitions.")
    report = {"mask_version": MASK_VERSION, "images_checked": 0, "masks_created": 0,
              "size_counts": {}, "errors": []}
    preview_counts = {}
    for row in tqdm(rows, desc="Preparing data", unit="image"):
        path = Path(row["_image_path"])
        try:
            if not path.is_file():
                raise FileNotFoundError(path)
            if cfg["data"]["verify_images"]:
                with Image.open(path) as probe:
                    probe.verify()
            with Image.open(path) as opened:
                image = opened.convert("RGB")
                image.load()
            if image.width != image.height:
                raise ValueError("Prepared fundus images must be square; prepare the image before training.")
            size = f"{image.width}x{image.height}"
            report["size_counts"][size] = report["size_counts"].get(size, 0) + 1
            report["images_checked"] += 1
            if cfg["model"]["algorithm"] != "GDRNet" or row["id"] not in train_ids:
                continue
            mask = fov_mask(image)
            relative = Path("data/fov_masks") / row["domain"] / row["class_name"] / f"{row['id']}.png"
            target = directory / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            mask.save(target)
            mask_paths[row["id"]] = relative.as_posix()
            report["masks_created"] += 1
            if preview_counts.get(row["domain"], 0) < 3:
                preview_counts[row["domain"]] = preview_counts.get(row["domain"], 0) + 1
                overlay = np.asarray(image).copy()
                contours, _ = cv2.findContours(np.asarray(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, contours, -1, (0, 255, 0), max(1, image.width // 250))
                preview = directory / "figures" / "fov_previews" / f"{row['id']}.png"
                preview.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(overlay).save(preview)
        except Exception as exc:
            report["errors"].append({"id": row["id"], "path": str(path), "error": repr(exc)})
    write_json(directory / "data" / "preprocessing.json", report)
    write_json(directory / "data" / "mask_paths.json", mask_paths)
    if report["errors"]:
        raise ValueError(f"Data preparation failed for {len(report['errors'])} images; see data/preprocessing.json.")
    logger.info("Prepared %d images and %d FOV masks.", report["images_checked"], report["masks_created"])
    return mask_paths
