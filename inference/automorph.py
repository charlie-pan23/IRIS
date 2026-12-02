"""Fixed local AutoMorph source: quality gate, vessels and optional full analysis."""
from __future__ import annotations

from collections import deque
import csv
import importlib.util
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

import iris_paths
from tools import IRISError
from .results import RunContext, resource_path, write_json


WEIGHT_COUNTS = {"M1_ImageQuality": 8, "M2_VesselSeg": 10,
                 "M2_ArteryVein": 24, "M2_DiscCup": 8}
CORE_GROUPS = {"M1_ImageQuality", "M2_VesselSeg"}


def _module(relative: str):
    path = resource_path("AutoMorph/" + relative)
    spec = importlib.util.spec_from_file_location("iris_local_" + path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _terminate(process):
    if process.poll() is None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           capture_output=True, timeout=15, check=False)
        else:
            process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def run_script(ctx: RunContext, relative: str, arguments: list[str], stage: str) -> None:
    script = resource_path("AutoMorph/" + relative)
    root = iris_paths.project_path(".")
    work = ctx.auto_dir / "work" / stage.replace(".", "_")
    work.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.pop("AUTOMORPH_SOURCE", None)
    environment.update({"PYTHONPATH": str(root), "AUTOMORPH_DATA": ctx.auto_dir.as_posix(),
                        "IRIS_DEVICE": ctx.device, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",
                        "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": str(ctx.config["cpu_threads"]),
                        "MPLCONFIGDIR": (ctx.auto_dir / "cache/matplotlib").as_posix()})
    command = [sys.executable, "-B", "-u", str(script), *arguments]
    ctx.log.info("AutoMorph stage: %s", stage, stage=stage)
    ctx.log.debug("Starting AutoMorph subprocess", stage=stage, details={"command": command, "cwd": work})
    process = subprocess.Popen(command, cwd=work, env=environment, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    events = queue.Queue()
    tail = deque(maxlen=30)
    def reader(pipe, stream):
        try:
            for line in pipe:
                events.put((stream, line))
        finally:
            events.put((stream, None))
    readers = [threading.Thread(target=reader, args=(pipe, name), daemon=True)
               for pipe, name in ((process.stdout, "stdout"), (process.stderr, "stderr"))]
    for thread in readers:
        thread.start()
    started, finished = time.monotonic(), 0
    try:
        while finished < 2:
            if time.monotonic() - started > ctx.config["stage_timeout_seconds"]:
                raise IRISError("PROCESS_TIMEOUT", "The AutoMorph stage exceeded its time limit.", stage=stage,
                                details={"script": relative, "timeout_seconds": ctx.config["stage_timeout_seconds"]})
            try:
                stream, line = events.get(timeout=0.2)
            except queue.Empty:
                continue
            if line is None:
                finished += 1
            else:
                ctx.log.capture_output(line, stage=stage, stream=stream)
                if line.strip():
                    tail.append(line.strip())
        code = process.wait(timeout=10)
        if code:
            cause = subprocess.CalledProcessError(code, command)
            raise IRISError("AUTOMORPH_EXECUTION_FAILED", "The AutoMorph subprocess failed.", stage=stage,
                            details={"script": relative, "exit_code": code,
                                     "last_output": tail[-1] if tail else None,
                                     "full_output_log": str(ctx.log.run_log)}) from cause
    finally:
        _terminate(process)
        for thread in readers:
            thread.join(timeout=5)
        process.stdout.close()
        process.stderr.close()


def prepare_and_assess_quality(ctx: RunContext) -> dict:
    import numpy as np
    import pandas as pd
    from PIL import Image
    prep = _module("M0_Preprocess/fundus_prep.py")
    folder = ctx.auto_dir / "Results/M0"
    (folder / "images").mkdir(parents=True)
    try:
        image = prep.imread(ctx.model_image.as_posix())
        result, borders, fov, _, radii, centers_w, centers_h = prep.process_without_gb(
            image, image.copy(), [], [], [])
        if result.size == 0 or not np.isfinite(radii[0]) or radii[0] <= 0:
            raise ValueError("No valid retinal field was detected")
        Image.fromarray(result).save(folder / "images/image.png")
        Image.fromarray(fov).save(folder / "fov_mask.png")
        scale = radii[0] * 2 / 912
        pixel_size = ctx.config.get("pixel_size_mm")
        with (ctx.auto_dir / "resolution_information.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["fundus", "res"])
            writer.writerow(["image.png", pixel_size if pixel_size is not None else 1.0])
        with (folder / "crop_info.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["Name", "centre_w", "centre_h", "radius", "Scale", "Scale_resolution"])
            writer.writeheader()
            writer.writerow({"Name": "image.png", "centre_w": int(centers_w[0]), "centre_h": int(centers_h[0]),
                             "radius": int(radii[0]), "Scale": scale,
                             "Scale_resolution": (pixel_size if pixel_size is not None else 1.0) * scale * 1000})
        geometry = {"original_size_wh": ctx.result["image"]["size_wh"],
                    "m0_size_wh": [int(result.shape[1]), int(result.shape[0])],
                    "crop_border": [int(v) for v in borders[0]], "pad_border": [int(v) for v in borders[1]],
                    "radius": int(radii[0])}
        write_json(folder / "geometry.json", geometry)
    except Exception as cause:
        raise IRISError("PREPROCESS_FAILED", "Retinal field-of-view preprocessing failed.", stage="quality.preprocess",
                        details={"input": ctx.model_image}) from cause
    run_script(ctx, "M1_Retinal_Image_quality_EyePACS/test_outside.py", [
        "--epochs", "1", "--batch-size", "1", "--task_name", "Retinal_quality", "--model", "efficientnet",
        "--round", "0", "--train_on_dataset", "EyePACS_quality", "--test_on_dataset", "customised_data",
        "--test_csv_dir", (folder / "images").as_posix() + "/", "--n_classes", "3", "--seed_num", "42"], "quality")
    run_script(ctx, "M1_Retinal_Image_quality_EyePACS/merge_quality_assessment.py", [], "quality.merge")
    table = pd.read_csv(ctx.auto_dir / "Results/M1/results_ensemble.csv")
    if len(table) != 1 or Path(str(table.iloc[0]["Name"])).name != "image.png":
        raise IRISError("QUALITY_RESULT_INVALID", "The quality result does not match the input image.", stage="quality")
    row = table.iloc[0]
    scores = {name: float(row["softmax_" + name]) for name in ("good", "usable", "bad")}
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in scores.values()) or abs(sum(scores.values()) - 1.0) > 1e-4:
        raise IRISError("QUALITY_RESULT_INVALID", "The quality model returned invalid scores.", stage="quality")
    prediction = int(row["Prediction"])
    if prediction not in (0, 1, 2):
        raise IRISError("QUALITY_RESULT_INVALID", "The quality model returned an unknown class.", stage="quality")
    accepted = prediction == 0 or (prediction == 1 and scores["bad"] < 0.25)
    expected = ctx.auto_dir / "Results/M1" / ("Good_quality" if accepted else "Bad_quality") / "image.png"
    if not expected.is_file():
        raise IRISError("QUALITY_RESULT_INVALID", "Quality screening did not create the expected image group.", stage="quality")
    quality = {"accepted": accepted, "predicted_class": ["good", "usable", "bad"][prediction],
               "class_scores": scores, "geometry": geometry,
               "policy": "Good accepted; Usable accepted only when bad score < 0.25; SD gate not applied",
               "preprocessed_image": ctx.artifact(folder / "images/image.png")}
    write_json(ctx.run_dir / "quality.json", quality)
    return quality


def measure_mask(path: Path) -> dict:
    import numpy as np
    from PIL import Image
    with Image.open(path) as image:
        mask = np.asarray(image.convert("L")) > 0
    if min(mask.shape) < 8 or not mask.any():
        raise IRISError("VESSEL_RESULT_INVALID", "The vessel mask is empty or has invalid dimensions.", stage="automorph.vessels")
    metrics = _module("M2_Vessel_seg/FD_cal.py")
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            density = float(metrics.vessel_density(mask))
            fd = float(metrics.fractal_dimension(mask))
    except Exception as cause:
        raise IRISError("VESSEL_RESULT_INVALID", "Vessel morphology measurements could not be computed.", stage="automorph.vessels") from cause
    if not math.isfinite(fd) or not math.isfinite(density):
        raise IRISError("VESSEL_RESULT_INVALID", "Vessel density or fractal dimension is invalid.", stage="automorph.vessels")
    return {"density_fraction": density, "fractal_dimension": fd, "vessel_pixels": int(mask.sum()),
            "size_wh": [int(mask.shape[1]), int(mask.shape[0])],
            "measurement_region": "entire processed binary_process array, including black background",
            "fd_definition": "AutoMorph partially occupied box counting", "units": "dimensionless"}


def overlay(base: Path, mask: Path, destination: Path) -> None:
    import numpy as np
    from PIL import Image
    with Image.open(base) as image:
        background = image.convert("RGB")
    with Image.open(mask) as image:
        if image.mode in {"RGB", "RGBA"}:
            foreground = np.asarray(image.convert("RGB").resize(background.size, Image.Resampling.NEAREST))
            active = np.any(foreground > 0, axis=2)
        else:
            active = np.asarray(image.convert("L").resize(background.size, Image.Resampling.NEAREST)) > 0
            foreground = np.zeros((background.height, background.width, 3), dtype=np.uint8)
            foreground[:] = (40, 240, 100)
    values = np.asarray(background).copy()
    values[active] = (0.6 * values[active] + 0.4 * foreground[active]).astype(np.uint8)
    Image.fromarray(values).save(destination)


def analyze(ctx: RunContext) -> dict:
    output = ctx.auto_dir / "Results/M2/binary_vessel"
    run_script(ctx, "M2_Vessel_seg/test_outside_integrated.py", [
        "--epochs", "1", "--batchsize", "1", "--dataset", "ALL-SIX", "--dataset_test", "ALL-SIX",
        "--uniform", "True", "--jn", "20210630_uniform_thres40_ALL-SIX", "--worker_num", "0",
        "--save_model", "best", "--train_test_mode", "test", "--pre_threshold", "40.0",
        "--out_test", output.as_posix() + "/"], "automorph.vessels")
    mask = output / "binary_process/image.png"
    if not mask.is_file():
        raise IRISError("OUTPUT_MISSING", "Vessel segmentation did not produce a mask.", stage="automorph.vessels", details={"path": mask})
    measurements = measure_mask(mask)
    visual = ctx.auto_dir / "vessel_overlay.png"
    overlay(ctx.auto_dir / "Results/M0/images/image.png", mask, visual)
    result = {"status": "COMPLETED", "measurements": measurements,
              "mask": ctx.artifact(mask), "overlay": ctx.artifact(visual),
              "raw_mask": ctx.artifact(output / "raw_binary/image.png"),
              "overlay_space": "M0 image; display-only nearest-neighbour mask resize",
              "supplementary": None}
    # Persist core results before optional analysis; failures retain this evidence.
    ctx.result["analyses"]["automorph"] = result
    write_json(ctx.auto_dir / "vessels.json", result)
    ctx.save()
    if ctx.mode == "full":
        result["core_status"] = "COMPLETED"
        result["status"] = "RUNNING"
        try:
            result["supplementary"] = full_analysis(ctx)
            result["status"] = "COMPLETED"
        except BaseException:
            result["status"] = "ERROR"
            write_json(ctx.auto_dir / "vessels.json", result)
            raise
        write_json(ctx.auto_dir / "vessels.json", result)
    return result


def full_analysis(ctx: RunContext) -> dict:
    import numpy as np
    import pandas as pd
    from PIL import Image
    run_script(ctx, "M2_Artery_vein/test_outside.py", ["--batch-size", "1", "--dataset", "ALL-AV",
        "--job_name", "20210724_ALL-AV_randomseed", "--checkstart", "1401", "--uniform", "True"], "automorph.artery_vein")
    run_script(ctx, "M2_lwnet_disc_cup/generate_av_results.py", ["--config_file", str(resource_path(
        "AutoMorph/M2_lwnet_disc_cup/experiments/wnet_All_three_1024_disc_cup/30/config.cfg")),
        "--im_size", "512", "--device", ctx.device], "automorph.disc_cup")
    masks = {}
    for key, relative in (("artery_vein", "artery_vein/resized"), ("disc_cup", "optic_disc_cup/resized")):
        path = ctx.auto_dir / "Results/M2" / relative / "image.png"
        if not path.is_file():
            raise IRISError("OUTPUT_MISSING", "Supplementary segmentation did not produce an output file.", stage="automorph." + key, details={"path": path})
        with Image.open(path) as image:
            nonempty = bool(np.asarray(image).any())
        masks[key] = {"mask": ctx.artifact(path), "available": nonempty}
        if nonempty:
            visual = ctx.auto_dir / (key + "_overlay.png")
            overlay(ctx.auto_dir / "Results/M0/images/image.png", path, visual)
            masks[key]["overlay"] = ctx.artifact(visual)
        else:
            ctx.warn("automorph." + key, "The supplementary segmentation is empty; dependent measurements are unavailable.", analysis=key)
    for name in ("disc_centred_B", "disc_centred_C", "macular_centred_B", "macular_centred_C"):
        script = "M3_feature_zone/retipy/create_datasets_" + name + ".py"
        config = resource_path("AutoMorph/M3_feature_zone/retipy/resources/retipy.config")
        run_script(ctx, script, ["--configuration", str(config)], "automorph.features." + name)
    for name in ("macular_centred", "disc_centred"):
        script = "M3_feature_whole_pic/retipy/create_datasets_" + name + ".py"
        config = resource_path("AutoMorph/M3_feature_whole_pic/retipy/resources/retipy.config")
        run_script(ctx, script, ["--configuration", str(config)], "automorph.features." + name)
    base = ctx.auto_dir / "Results/M3"
    keys = ["Name", "Disc_height", "Disc_width", "Cup_height", "Cup_width", "CDR_vertical", "CDR_horizontal"]
    tables, rows = {}, []
    for kind, prefix in (("Disc_centred", "Disc"), ("Macular_centred", "Macular")):
        folder = base / kind
        whole = pd.read_csv(folder / f"{prefix}_Measurement.csv")
        zone_b = pd.read_csv(folder / f"{prefix}_Zone_B_Measurement.csv")
        zone_c = pd.read_csv(folder / f"{prefix}_Zone_C_Measurement.csv")
        merged = whole.merge(zone_b.merge(zone_c, how="outer", on=keys, suffixes=("_zone_b", "_zone_c")), how="outer", on=keys)
        path = base / f"{prefix}_Features.csv"
        merged.replace(-1, np.nan).to_csv(path, index=False)
        tables[prefix.lower()] = ctx.artifact(path)
        rows.extend(merged.to_dict("records"))
    if len(rows) != 1 or str(rows[0]["Name"]) != "image.png":
        raise IRISError("RESULT_ID_MISMATCH", "The morphology result does not match the input image.", stage="automorph.features")
    row = rows[0]
    missing = [k for k, v in row.items() if k != "Name" and (not isinstance(v, (int, float)) or not math.isfinite(v) or v == -1)]
    if missing:
        ctx.warn("automorph.features", "Some supplementary measurements are unavailable.", unavailable_fields=missing)
    def valid(name):
        value = row.get(name)
        return float(value) if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0 else None
    calibrated = ctx.config.get("pixel_size_mm") is not None
    if not calibrated:
        ctx.warn("automorph.features", "No actual pixel scale was provided; physical widths, sizes and calibres in the raw tables are uncalibrated.")
    return {"masks": masks, "raw_feature_tables": tables, "unavailable_fields": missing,
            "cdr_vertical": valid("CDR_vertical"), "cdr_horizontal": valid("CDR_horizontal"),
            "pixel_size_mm": ctx.config.get("pixel_size_mm"), "physical_measurements_calibrated": calibrated,
            "raw_table_note": "Uncalibrated scale-dependent raw CSV values must not be interpreted as physical measurements" if not calibrated else "Uses user-supplied original-image mm/pixel; not independently calibrated"}
