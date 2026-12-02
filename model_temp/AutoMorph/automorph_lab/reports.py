"""Evidence-based checks and local visual review for AutoMorph stages.

Without reference annotations, reports describe output coverage and morphology;
they deliberately do not label these checks as segmentation accuracy.
"""

from __future__ import annotations

import html
import importlib.util
import json
import math
import os
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


STAGES = ("preprocess", "quality", "vessels", "artery_vein", "disc_cup", "features")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def _images(path: Path) -> list[Path]:
    if not path.is_dir():
        return []
    return sorted((p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES), key=lambda p: p.name.casefold())


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _read_csv(path: Path, required: tuple[str, ...] = ()) -> pd.DataFrame:
    if not path.is_file():
        raise ValueError(f"Expected stage output is missing: {path}. Run the preceding worker and inspect its log.")
    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Output CSV has no header: {path}") from exc
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Output CSV {path} is missing columns: {', '.join(sorted(missing))}")
    return frame


def _legacy_name(path: Path) -> str:
    return path.name.split(".")[0] + ".png"


def _binary(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"))
    return array > 0


def _fd(mask: np.ndarray) -> float | None:
    """AutoMorph's partially occupied-box definition, with invalid fits explicit."""
    p = min(mask.shape)
    if p < 8 or not mask.any():
        return None
    sizes = 2 ** np.arange(int(np.floor(np.log2(p))), 1, -1)
    counts = []
    for size in sizes:
        sums = np.add.reduceat(np.add.reduceat(mask.astype(np.int64), np.arange(0, mask.shape[0], size), axis=0), np.arange(0, mask.shape[1], size), axis=1)
        counts.append(int(((sums > 0) & (sums < size * size)).sum()))
    if len(sizes) < 2 or any(count <= 0 for count in counts):
        return None
    value = -float(np.polyfit(np.log(sizes), np.log(counts), 1)[0])
    return value if math.isfinite(value) else None


def _mask_row(path: Path, image_id: str, prefix: str = "") -> dict[str, Any]:
    mask = _binary(path)
    return {
        "image": image_id,
        prefix + "width": int(mask.shape[1]),
        prefix + "height": int(mask.shape[0]),
        prefix + "vessel_pixels": int(mask.sum()),
        prefix + "density_whole_array": float(mask.mean()),
        prefix + "fractal_dimension": _fd(mask),
        prefix + "empty_mask": not bool(mask.any()),
    }


def _font(size: int = 16) -> ImageFont.ImageFont:
    candidates = (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "arial.ttf", Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
    for candidate in candidates:
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def _overlay(image_path: Path, mask_path: Path, color: tuple[int, int, int] = (40, 240, 100)) -> Image.Image:
    with Image.open(image_path) as image:
        base = image.convert("RGB")
    with Image.open(mask_path) as mask_image:
        if mask_image.mode in ("RGB", "RGBA"):
            rgb = mask_image.convert("RGB").resize(base.size, Image.Resampling.NEAREST)
            values = np.asarray(rgb)
            active = np.any(values > 0, axis=2)
            foreground = values
        else:
            active = np.asarray(mask_image.convert("L").resize(base.size, Image.Resampling.NEAREST)) > 0
            foreground = np.empty((base.height, base.width, 3), dtype=np.uint8)
            foreground[:] = color
    original = np.asarray(base).copy()
    original[active] = (0.6 * original[active] + 0.4 * foreground[active]).astype(np.uint8)
    return Image.fromarray(original)


def _contact_sheet(panels: list[tuple[str, Image.Image]], destination: Path) -> Path | None:
    if not panels:
        return None
    # The report table contains every image; the contact sheet is a bounded preview.
    panels = panels[:24]
    columns = min(3, len(panels))
    tile_w, tile_h = 352, 378
    sheet = Image.new("RGB", (columns * tile_w, math.ceil(len(panels) / columns) * tile_h), "#f1f4f8")
    draw = ImageDraw.Draw(sheet)
    font = _font()
    for index, (caption, panel) in enumerate(panels):
        x, y = index % columns * tile_w, index // columns * tile_h
        panel = panel.copy().convert("RGB")
        panel.thumbnail((tile_w - 20, tile_h - 48), Image.Resampling.LANCZOS)
        sheet.paste(panel, (x + (tile_w - panel.width) // 2, y + 10))
        draw.text((x + 10, y + tile_h - 30), caption[:45], fill="#172033", font=font)
    sheet.save(destination)
    return destination


def _image_copy(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB").copy()


def _resolution_warnings(run_dir: Path) -> list[str]:
    calibrated = _manifest_config(run_dir).get("calibrated", False) is True
    path = run_dir / "resolution_information.csv"
    if not path.is_file():
        return ["No resolution table was found; physical vessel/disc widths are not calibrated."]
    try:
        frame = pd.read_csv(path)
        resolution = pd.to_numeric(frame.get("res", pd.Series(dtype=float)), errors="coerce")
        if resolution.empty or resolution.isna().any() or (resolution <= 0).any():
            return ["The resolution table contains missing or invalid values; physical measurements are not calibrated."]
        if not calibrated:
            return ["Physical widths/calibres are uncalibrated: this run was not declared calibrated, regardless of the supplied numeric resolution. Upstream scale-dependent numbers are for pipeline review and must not be interpreted as verified micrometres."]
        return ["Pixel calibration is user-declared. Physical widths/calibres use the supplied scale, which this run does not independently verify."]
    except Exception as exc:
        return [f"Resolution table could not be checked: {exc}"]


def _manifest_config(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "manifest.json"
    if not path.is_file():
        return {}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        config = manifest.get("config", {})
        return config if isinstance(config, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _manifest_names(run_dir: Path) -> dict[str, str]:
    """Associate safe staged names with their original user-facing names."""
    path = run_dir / "manifest.json"
    if not path.is_file():
        return {}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        return {
            str(record["staged_name"]): str(record["source_name"])
            for record in manifest.get("images", [])
            if "staged_name" in record and "source_name" in record
        }
    except (OSError, ValueError, TypeError):
        return {}


def _find_gt(directory: Path, image_id: str) -> Path | None:
    stem = Path(image_id).stem
    # GIF is common for binary reference masks (e.g. DRIVE); it remains excluded
    # from _images(), which discovers pipeline input colour photographs.
    matches = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES | {".gif"} and p.stem == stem]
    if len(matches) > 1:
        raise ValueError(f"Several reference masks match {image_id}: {', '.join(str(p) for p in matches)}")
    return matches[0] if matches else None


def _reference_mask(gt_path: Path) -> np.ndarray:
    with Image.open(gt_path) as image:
        array = np.asarray(image)
    if array.ndim == 3:
        if not np.all(array[..., :3] == array[..., :1]):
            raise ValueError("Reference is a colour label map; a single-channel binary vessel mask is required.")
        array = array[..., 0]
    if array.ndim != 2 or not set(np.unique(array)).issubset({0, 1, 255}):
        raise ValueError("Reference must be a binary 0/1 or 0/255 mask without interpolated label values.")
    return array > 0


def evaluate_vessel_references(run_dir: Path, source: Path, ground_truth: Path) -> list[dict[str, Any]]:
    """Evaluate only when original-image geometry can be verified, without resizing GT.

    Reproduce M0's exact geometric transform from each original RGB image, compare
    its RGB result to saved M0 pixels, then apply the crop/pad to the reference.
    Predictions are the legacy raw_binary masks restored to that same M0 grid.
    """
    if not ground_truth.is_dir():
        raise ValueError(f"Ground-truth directory does not exist: {ground_truth}")
    module_path = source / "M0_Preprocess" / "fundus_prep.py"
    if not module_path.is_file():
        raise ValueError(f"Cannot establish reference geometry because the source preprocessor is missing: {module_path}")
    spec = importlib.util.spec_from_file_location("automorph_review_fundus_prep", module_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import the source preprocessor: {module_path}")
    prep = importlib.util.module_from_spec(spec)
    # Execute a fresh, unregistered module. It cannot replace a pipeline worker's
    # generic model/dataset/utils entries in sys.modules.
    spec.loader.exec_module(prep)
    originals = {_legacy_name(p): p for p in _images(run_dir / "images")}
    original_names = _manifest_names(run_dir)
    rows = []
    for accepted in _images(run_dir / "Results" / "M1" / "Good_quality"):
        row: dict[str, Any] = {"image": accepted.name, "status": "unavailable", "dice": None, "iou": None}
        try:
            gt_path = _find_gt(ground_truth, original_names.get(accepted.name, accepted.name))
            if gt_path is None and accepted.name in original_names:
                gt_path = _find_gt(ground_truth, accepted.name)
            if gt_path is None:
                raise ValueError("No reference with the exact image stem was found.")
            original_path = originals.get(accepted.name)
            if original_path is None:
                raise ValueError("Original image was not found; geometry cannot be established.")
            image = prep.imread(str(original_path))
            reference = _reference_mask(gt_path)
            if reference.shape != image.shape[:2]:
                raise ValueError("Reference shape differs from the original image. Reference masks are never blindly resized.")
            transformed, _, _, transformed_gt, _, _, _ = prep.process_without_gb(image.copy(), reference.astype(np.uint8), [], [], [])
            with Image.open(run_dir / "Results" / "M0" / "images" / accepted.name) as saved:
                saved_rgb = np.asarray(saved.convert("RGB"))
            if transformed.shape != saved_rgb.shape or not np.array_equal(transformed, saved_rgb):
                raise ValueError("Reproduced preprocessing does not match saved M0 pixels; alignment is unverified.")
            prediction_path = run_dir / "Results" / "M2" / "binary_vessel" / "raw_binary" / accepted.name
            prediction = _binary(prediction_path)
            transformed_gt = transformed_gt > 0
            if prediction.shape != transformed_gt.shape:
                raise ValueError("Prediction and geometrically transformed reference have different shapes; no metric was calculated.")
            tp = int((prediction & transformed_gt).sum())
            fp = int((prediction & ~transformed_gt).sum())
            fn = int((~prediction & transformed_gt).sum())
            denominator = 2 * tp + fp + fn
            union = tp + fp + fn
            row.update(status="evaluated" if union else "empty_pair", dice=(2 * tp / denominator) if denominator else None, iou=(tp / union) if union else None, tp=tp, fp=fp, fn=fn, reference=str(gt_path), coordinate_space="verified M0 crop/pad; all pixels; raw_binary prediction before fragment removal")
            if not union:
                row["reason"] = "Both masks are empty; Dice/IoU are undefined and excluded from means."
        except Exception as exc:
            row["reason"] = str(exc)
        rows.append(row)
    return rows


def _write_report(report: dict[str, Any], folder: Path, panels: list[tuple[str, Image.Image]]) -> dict[str, Any]:
    folder.mkdir(parents=True, exist_ok=True)
    preview = _contact_sheet(panels, folder / "preview.png")
    report["artifacts"] = {"html": str((folder / "index.html").resolve()), "json": str((folder / "summary.json").resolve())}
    if preview:
        report["artifacts"]["preview"] = str(preview.resolve())
    if (folder / "reference_metrics.csv").is_file():
        report["artifacts"]["reference_csv"] = str((folder / "reference_metrics.csv").resolve())
    rows = report.get("rows", [])
    if rows:
        pd.DataFrame(rows).to_csv(folder / "data.csv", index=False)
        report["artifacts"]["data_csv"] = str((folder / "data.csv").resolve())
    report = _json_value(report)
    (folder / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    warnings = "".join(f"<li>{html.escape(str(w))}</li>" for w in report.get("warnings", []))
    counts = "".join(f"<li><strong>{html.escape(str(k))}</strong>: {html.escape(str(v))}</li>" for k, v in report.get("counts", {}).items())
    table = pd.DataFrame(rows).head(200).to_html(index=False, escape=True, border=0, na_rep="unavailable") if rows else "<p>No per-image values were produced.</p>"
    artifact_links = []
    for name, filename in report["artifacts"].items():
        if name == "html":
            continue
        rel = quote(os.path.relpath(filename, folder).replace("\\", "/"))
        artifact_links.append(f'<a href="{rel}">{html.escape(name)}</a>')
    preview_tag = '<figure><img src="preview.png" alt="Stage output preview"><figcaption>Visual preview only. All available rows are included in data.csv.</figcaption></figure>' if preview else ""
    warning_block = f'<div class="warning"><ul>{warnings}</ul></div>' if warnings else ''
    document = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AutoMorph {html.escape(report['stage'])} review</title><style>body{{font:16px/1.5 Arial,sans-serif;background:#f1f4f8;color:#172033;margin:0;padding:28px}}main{{max-width:1300px;margin:auto;background:white;padding:28px;border-radius:12px}}h1{{margin-top:0}}.status{{font-weight:bold}}.warning{{background:#fff7df;padding:12px 22px;border-left:4px solid #b97a00}}img{{max-width:100%;height:auto}}figure{{margin:20px 0}}figcaption{{color:#526077}}.table-wrap{{overflow-x:auto}}table{{border-collapse:collapse;font-size:14px;width:100%}}td,th{{border:1px solid #d6dce6;padding:7px;text-align:left;white-space:nowrap}}th{{background:#eaf0f7}}a{{color:#135ea8;margin-right:18px}}</style><main><h1>AutoMorph: {html.escape(report['stage'])}</h1><p class="status">Status: {html.escape(report['status'])}</p><p>{html.escape(report['message'])}</p><ul>{counts}</ul><p>{' '.join(artifact_links)}</p>{warning_block}{preview_tag}<div class="table-wrap">{table}</div></main></html>'''
    (folder / "index.html").write_text(document, encoding="utf-8")
    return report


def inspect_stage(stage: str, run_dir: Path, source: Path, ground_truth: Path | None = None) -> dict[str, Any]:
    """Validate output coverage, persist review artifacts, and return a CLI summary."""
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}; choose one of {', '.join(STAGES)}")
    run_dir, source = Path(run_dir).resolve(), Path(source).resolve()
    root = run_dir / "Results"
    folder = run_dir / "review" / stage
    report: dict[str, Any] = {"stage": stage, "status": "ok", "message": "", "counts": {}, "rows": [], "warnings": []}
    panels: list[tuple[str, Image.Image]] = []
    originals = _images(run_dir / "images")
    preprocessed = _images(root / "M0" / "images")
    accepted = _images(root / "M1" / "Good_quality")

    if stage == "preprocess":
        crop = _read_csv(root / "M0" / "crop_info.csv", ("Name",))
        if not preprocessed:
            raise ValueError("Preprocessing produced no images. Inspect the preprocessing log and resolution table.")
        input_names = [_legacy_name(p) for p in originals]
        expected_names = set(input_names)
        processed_names = {p.name for p in preprocessed}
        crop_names = {str(name) for name in crop["Name"]}
        missing = sorted(expected_names - processed_names)
        extra_outputs = processed_names - expected_names
        missing_crop = expected_names - crop_names
        extra_crop = crop_names - expected_names
        duplicate_inputs = len(input_names) - len(expected_names)
        duplicate_names = crop["Name"].duplicated().sum()
        for image in originals:
            output = root / "M0" / "images" / _legacy_name(image)
            row = {"image": image.name, "status": "processed" if output.is_file() else "missing"}
            if output.is_file():
                with Image.open(image) as before, Image.open(output) as after:
                    row.update(input_width=before.width, input_height=before.height, output_width=after.width, output_height=after.height)
                if len(panels) < 24:
                    panels.extend([(image.name + " original", _image_copy(image)), (image.name + " preprocessed", _image_copy(output))])
            report["rows"].append(row)
        report["counts"] = {"input_images": len(originals), "processed_images": len(preprocessed), "missing_images": len(missing), "extra_output_images": len(extra_outputs), "missing_crop_records": len(missing_crop), "extra_crop_records": len(extra_crop), "crop_rows": len(crop), "duplicate_crop_rows": int(duplicate_names), "duplicate_input_ids": duplicate_inputs}
        report["warnings"].extend(_resolution_warnings(run_dir))
        if missing or duplicate_names or extra_outputs or missing_crop or extra_crop or duplicate_inputs:
            report["status"] = "blocked"
            report["warnings"].append("Some images have missing or ambiguous preprocessing records; correct them before continuing.")
            report["coverage_issues"] = {"missing_images": missing, "extra_output_images": sorted(extra_outputs), "missing_crop_records": sorted(missing_crop), "extra_crop_records": sorted(extra_crop)}
        report["message"] = "Inspect cropping and padding against each original image. This stage checks processing coverage, not clinical image quality."

    elif stage == "quality":
        quality = _read_csv(root / "M1" / "results_ensemble.csv", ("Name", "Prediction", "softmax_good", "softmax_usable", "softmax_bad"))
        rejected = _images(root / "M1" / "Bad_quality")
        accepted_names = {p.name for p in accepted}
        rejected_names = {p.name for p in rejected}
        expected_names = {p.name for p in preprocessed}
        recorded_names = [Path(str(value).replace("\\", "/")).name for value in quality["Name"]]
        duplicate_names = len(recorded_names) - len(set(recorded_names))
        unclassified = expected_names - set(recorded_names)
        extra_records = set(recorded_names) - expected_names
        dispositions = accepted_names | rejected_names
        missing_dispositions = expected_names - dispositions
        extra_dispositions = dispositions - expected_names
        overlap = accepted_names & rejected_names
        unknown_classes = 0
        for (_, data), name in zip(quality.iterrows(), recorded_names):
            try:
                prediction = float(data["Prediction"])
                prediction_class = {0: "good", 1: "usable", 2: "reject"}.get(prediction, "unknown")
            except (TypeError, ValueError):
                prediction_class = "unknown"
            unknown_classes += int(prediction_class == "unknown")
            row = {"image": name, "predicted_class": prediction_class, "accepted": name in accepted_names, "softmax_good": data["softmax_good"], "softmax_usable": data["softmax_usable"], "softmax_bad": data["softmax_bad"]}
            for column in ("good_sd", "usable_sd", "bad_sd"):
                if column in data:
                    row[column] = data[column]
            if name not in accepted_names and name not in rejected_names:
                row["status"] = "missing disposition"
            report["rows"].append(row)
            image = root / "M0" / "images" / name
            if image.is_file() and len(panels) < 24:
                panels.append((name + (" ACCEPTED" if row["accepted"] else " REJECTED"), _image_copy(image)))
        report["counts"] = {"preprocessed_images": len(preprocessed), "quality_rows": len(quality), "accepted_images": len(accepted), "rejected_images": len(rejected), "unclassified_images": len(unclassified), "extra_quality_records": len(extra_records), "missing_dispositions": len(missing_dispositions), "extra_dispositions": len(extra_dispositions), "unknown_quality_classes": unknown_classes, "duplicate_rows": duplicate_names, "overlapping_dispositions": len(overlap)}
        report["warnings"].append("Quality probabilities describe model predictions. No expert quality labels were supplied, so classification accuracy is not measured.")
        report["quality_policy"] = "Unchanged upstream screening: Good is accepted; Usable is accepted only when softmax_bad < 0.25; all other predictions are rejected. The upstream standard-deviation gate is commented out and is not applied."
        report["warnings"].append(report["quality_policy"])
        if unclassified or extra_records or missing_dispositions or extra_dispositions or overlap or duplicate_names or unknown_classes:
            report["status"] = "blocked"
            report["warnings"].append("Quality records and accepted/rejected folders are inconsistent; inspect missing or duplicate records.")
            report["coverage_issues"] = {"missing_quality_records": sorted(unclassified), "extra_quality_records": sorted(extra_records), "missing_dispositions": sorted(missing_dispositions), "extra_dispositions": sorted(extra_dispositions)}
        if not accepted:
            report["status"] = "blocked"
            report["warnings"].append("No images passed quality screening. Segmentation will not run; review the input quality or explicitly change the screening configuration.")
        report["message"] = "Review each quality prediction and which images will enter segmentation."

    elif stage in {"vessels", "artery_vein", "disc_cup"}:
        if not accepted:
            raise ValueError("There are no quality-approved images. Complete and review the quality stage first.")
        if stage == "vessels":
            output_dir = root / "M2" / "binary_vessel" / "binary_process"
        elif stage == "artery_vein":
            output_dir = root / "M2" / "artery_vein" / "resized"
        else:
            output_dir = root / "M2" / "optic_disc_cup" / "resized"
        if not _images(output_dir):
            raise ValueError(f"Stage produced no segmentation images: {output_dir}. Inspect the worker log.")
        missing = []
        extra_outputs = {p.name for p in _images(output_dir)} - {p.name for p in accepted}
        empty = 0
        for image in accepted:
            mask_path = output_dir / image.name
            if not mask_path.is_file():
                missing.append(image.name)
                report["rows"].append({"image": image.name, "status": "missing output"})
                continue
            if stage == "vessels":
                row = _mask_row(mask_path, image.name)
                empty += int(row["empty_mask"])
                skeleton = root / "M2" / "binary_vessel" / "binary_skeleton" / image.name
                if skeleton.is_file():
                    row["skeleton_pixels"] = int(_binary(skeleton).sum())
            else:
                with Image.open(mask_path) as mask_image:
                    mask = np.asarray(mask_image.convert("RGB"))
                if stage == "artery_vein":
                    row = {"image": image.name, "artery_pixels": int((mask[..., 0] > 0).sum()), "vein_pixels": int((mask[..., 2] > 0).sum()), "uncertain_pixels": int((mask[..., 1] > 0).sum())}
                    for label in ("artery", "vein"):
                        processed = root / "M2" / "artery_vein" / (label + "_binary_process") / image.name
                        if processed.is_file():
                            metrics = _mask_row(processed, image.name, label + "_")
                            metrics.pop("image")
                            row.update(metrics)
                else:
                    # cv2 writes BGR with disc in R and cup in B; Pillow reads RGB.
                    disc_pixels, cup_pixels = int((mask[..., 0] > 0).sum()), int((mask[..., 2] > 0).sum())
                    row = {"image": image.name, "disc_class_pixels": disc_pixels, "cup_class_pixels": cup_pixels}
                row["prediction_width"] = int(mask.shape[1])
                row["prediction_height"] = int(mask.shape[0])
                row["empty_mask"] = not bool(mask.any())
                empty += int(row["empty_mask"])
            row["status"] = "empty mask" if row["empty_mask"] else "output present"
            report["rows"].append(row)
            if len(panels) < 24:
                panels.append((image.name + " overlay", _overlay(image, mask_path)))
        report["counts"] = {"eligible_images": len(accepted), "output_images": len(accepted) - len(missing), "missing_images": len(missing), "extra_output_images": len(extra_outputs), "empty_masks": empty}
        if missing or extra_outputs:
            report["status"] = "blocked"
            if missing:
                report["warnings"].append("Missing segmentation outputs: " + ", ".join(missing))
            if extra_outputs:
                report["warnings"].append("Unexpected/stale segmentation outputs: " + ", ".join(sorted(extra_outputs)))
        elif empty:
            report["status"] = "warning"
            report["warnings"].append("At least one mask is empty. A completed prediction call is not evidence of a successful anatomical segmentation.")
        if stage == "vessels":
            invalid_fd = sum(row.get("fractal_dimension") is None for row in report["rows"] if "fractal_dimension" in row)
            report["counts"]["unavailable_fractal_dimensions"] = invalid_fd
            if invalid_fd:
                report["status"] = "warning" if report["status"] == "ok" else report["status"]
                report["warnings"].append("At least one box-counting fit is undefined; its FD is null rather than an invented numerical value.")
            report["warnings"].append("Density uses the entire processed array, including its black background; FD follows AutoMorph's partially occupied-box definition. These are predicted measurements, not accuracy scores.")
            if ground_truth is not None:
                references = evaluate_vessel_references(run_dir, source, Path(ground_truth).resolve())
                folder.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(references).to_csv(folder / "reference_metrics.csv", index=False)
                report["reference_metrics"] = references
                valid = [row for row in references if row["status"] == "evaluated"]
                report["counts"]["reference_evaluated_images"] = len(valid)
                report["counts"]["reference_unavailable_or_empty_images"] = len(references) - len(valid)
                report["reference_summary"] = {"mean_per_image_dice": float(np.mean([row["dice"] for row in valid])) if valid else None, "mean_per_image_iou": float(np.mean([row["iou"] for row in valid])) if valid else None, "space": "verified M0 crop/pad grid, all pixels; raw_binary masks before fragment removal"}
                report["counts"]["mean_per_image_dice"] = report["reference_summary"]["mean_per_image_dice"]
                report["counts"]["mean_per_image_iou"] = report["reference_summary"]["mean_per_image_iou"]
                references_by_name = {row["image"]: row for row in references}
                for row in report["rows"]:
                    reference = references_by_name.get(row["image"], {})
                    row.update(reference_status=reference.get("status"), dice=reference.get("dice"), iou=reference.get("iou"))
                if len(valid) != len(references):
                    report["warnings"].append("Some reference metrics are unavailable. See reference_metrics.csv; unverified geometry is never resized to manufacture an accuracy score.")
            else:
                report["warnings"].append("No reference masks were supplied; Dice and IoU are unavailable.")
        else:
            report["warnings"].append("No task-specific expert reference masks were supplied; this is visual/output review, not segmentation accuracy evaluation.")
        if stage == "disc_cup":
            measurements = []
            for kind in ("Disc_centred", "Macular_centred"):
                path = root / "M3" / kind / "Disc_cup_results.csv"
                if path.is_file():
                    frame = pd.read_csv(path)
                    measurements.extend(_json_value(frame.to_dict("records")))
            required_measurements = ("Disc_height", "Disc_width", "Cup_height", "Cup_width", "CDR_vertical", "CDR_horizontal")
            invalid_measurements = 0
            for measurement in measurements:
                unavailable = []
                for name in required_measurements:
                    value = measurement.get(name)
                    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                        unavailable.append(name)
                measurement["localization_status"] = "unavailable" if unavailable else "valid"
                measurement["unavailable_fields"] = unavailable
                invalid_measurements += int(bool(unavailable))
            by_name = {str(record.get("Name")): record for record in measurements}
            for row in report["rows"]:
                measurement = by_name.get(row["image"])
                row["localization_status"] = measurement["localization_status"] if measurement else "missing measurement"
                for name in ("CDR_vertical", "CDR_horizontal"):
                    value = measurement.get(name) if measurement else None
                    row[name] = value if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0 else None
            report["disc_cup_measurements"] = measurements
            report["counts"]["measurement_rows"] = len(measurements)
            report["counts"]["invalid_measurement_rows"] = invalid_measurements
            report["counts"]["images_without_measurements"] = len({p.name for p in accepted} - set(by_name))
            report["calibration"] = {"user_declared": _manifest_config(run_dir).get("calibrated", False) is True, "physical_measurements": "user-declared scale" if _manifest_config(run_dir).get("calibrated", False) is True else "uncalibrated upstream scale; not verified micrometres"}
            report["warnings"].extend(_resolution_warnings(run_dir))
            if report["counts"]["images_without_measurements"] or invalid_measurements:
                report["status"] = "warning" if report["status"] == "ok" else report["status"]
                report["warnings"].append("Some disc/cup predictions did not pass the original localization checks. Upstream -1 values are retained in raw measurements and recorded as unavailable for review; downstream regional measurements may be unavailable.")
        report["message"] = "Review segmentation overlays and per-image output checks before continuing."

    else:
        all_rows = []
        tables = []
        for name in ("Disc_Features.csv", "Macular_Features.csv"):
            path = root / "M3" / name
            if path.is_file():
                frame = _read_csv(path, ("Name",))
                tables.append(path)
                for data in frame.to_dict("records"):
                    data["table"] = name
                    all_rows.append(data)
        if not tables:
            raise ValueError("Feature measurement did not produce Disc_Features.csv or Macular_Features.csv. Inspect the features worker log.")
        names = [str(row["Name"]) for row in all_rows]
        missing = {p.name for p in accepted} - set(names)
        numerical = pd.DataFrame(all_rows).select_dtypes(include=[np.number])
        invalid = int((numerical.isna() | ~np.isfinite(numerical) | numerical.eq(-1)).sum().sum()) if not numerical.empty else 0
        report["rows"] = all_rows
        report["counts"] = {"eligible_images": len(accepted), "feature_tables": len(tables), "measurement_rows": len(all_rows), "unique_measured_images": len(set(names)), "images_without_measurements": len(missing), "missing_or_nonfinite_numeric_cells": invalid}
        report["feature_tables"] = [str(p) for p in tables]
        report["calibration"] = {"user_declared": _manifest_config(run_dir).get("calibrated", False) is True, "physical_measurements": "user-declared scale" if _manifest_config(run_dir).get("calibrated", False) is True else "uncalibrated upstream scale; not verified micrometres"}
        report["warnings"].extend(_resolution_warnings(run_dir))
        report["warnings"].append("Missing values represent unavailable measurements, not normal anatomy. Features are image-derived measurements; no disease-risk predictor is evaluated here.")
        if missing or invalid:
            report["status"] = "warning"
        report["message"] = "Review the exported morphology measurements and all missing values."

    original_names = _manifest_names(run_dir)
    for row in report["rows"]:
        name = row.get("image", row.get("Name"))
        if name in original_names and original_names[name] != name:
            row["source_image"] = original_names[name]
    return _write_report(report, folder, panels)
