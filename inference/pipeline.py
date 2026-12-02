"""One-image workflow shared by the CLI and future interfaces."""
from __future__ import annotations

import math
from pathlib import Path
import random
import sys
import time

from tools import IRISError, create_logger, report_startup_error
from tools.errors import utc_timestamp
from . import automorph, dr
from .deployment import validate_deployment
from .results import RunContext, file_hash, prepare_input, read_json, resource_path


def load_config(path="config.json", *, mode=None, device=None, pixel_size_mm=None) -> dict:
    config = read_json(resource_path(path))
    allowed = {"schema_version", "mode", "device", "cpu_threads", "seed", "stage_timeout_seconds",
               "deployment_manifest", "pixel_size_mm", "dr"}
    if set(config) - allowed or config.get("schema_version") != 2:
        raise ValueError("Unsupported configuration schema/fields")
    model_paths = config.get("dr")
    if (not isinstance(model_paths, dict) or set(model_paths) != {"encoder", "head"}
            or not all(isinstance(value, str) and value.strip() for value in model_paths.values())):
        raise ValueError("dr must provide encoder and head checkpoint paths")
    if mode is not None:
        config["mode"] = mode
    if device is not None:
        config["device"] = device
    if pixel_size_mm is not None:
        config["pixel_size_mm"] = pixel_size_mm
    if config["mode"] not in {"core", "full"}:
        raise ValueError("mode must be core or full")
    if not isinstance(config["device"], str) or not config["device"].startswith("cuda:") or not config["device"][5:].isdigit():
        raise ValueError("device must identify CUDA explicitly, e.g. cuda:0")
    if type(config["cpu_threads"]) is not int or config["cpu_threads"] < 1 or type(config["seed"]) is not int:
        raise ValueError("Invalid cpu_threads or seed")
    if type(config["stage_timeout_seconds"]) not in (int, float) or not math.isfinite(config["stage_timeout_seconds"]) or config["stage_timeout_seconds"] <= 0:
        raise ValueError("stage_timeout_seconds must be positive and finite")
    size = config.get("pixel_size_mm")
    if size is not None and (type(size) not in (int, float) or not math.isfinite(size) or size <= 0):
        raise ValueError("pixel_size_mm must be positive original-image mm/pixel")
    return config


def check_cuda(config: dict) -> dict:
    try:
        import numpy as np
        import torch
        available = torch.cuda.is_available()
        index = int(config["device"].split(":")[1])
        details = {"selected_device": config["device"], "cuda_available": available,
                   "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                   "visible_device_count": torch.cuda.device_count()}
        if not available or index >= details["visible_device_count"]:
            raise IRISError("CUDA_UNAVAILABLE", "CUDA is unavailable; analysis cannot start.", stage="cuda", details=details)
        torch.set_num_threads(config["cpu_threads"])
        torch.cuda.set_device(index)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        torch.cuda.manual_seed_all(config["seed"])
        details["gpu_name"] = torch.cuda.get_device_name(index)
        return details
    except ModuleNotFoundError as cause:
        raise IRISError("DEPENDENCY_MISSING", "A required Python package is missing.", stage="environment",
                        details={"module": cause.name, "python_executable": sys.executable,
                                 "python_version": sys.version.split()[0]}) from cause
    except IRISError:
        raise
    except Exception as cause:
        raise IRISError("CUDA_INITIALIZATION_FAILED", "CUDA initialization failed.", stage="cuda",
                        details={"selected_device": config["device"]}) from cause


def default_analyses():
    """Each independent analysis accepts a RunContext and returns a result dict."""
    return {"dr": dr.classify, "automorph": automorph.analyze}


def analyze_image(image_path, *, config_path="config.json", mode=None, device=None,
                  pixel_size_mm=None, on_progress=None, console_stream=None,
                  analysis_runners=None) -> dict:
    """Run once and return structured results. Never prompts or opens a viewer.

    analysis_runners is an extension/test seam. Normal callers omit it; entries
    run sequentially after the shared quality gate and receive the same context.
    """
    try:
        log = create_logger("IRIS", console_stream=console_stream)
    except Exception as error:
        report = report_startup_error(error, code="LOG_SETUP_FAILED", console_stream=console_stream)
        return {"schema_version": 1, "status": "ERROR", "run_directory": None, "error": report.to_dict(include_traceback=False)}
    started = time.perf_counter()
    result = {"schema_version": 1, "run_id": log.run_id, "run_directory": str(log.run_dir),
              "status": "RUNNING", "started_at": utc_timestamp(), "mode": mode,
              "image": None, "quality": None, "analyses": {}, "warnings": [],
              "stages": [], "error": None, "artifacts": {"result": "result.json", "run_log": "run.log"}}
    ctx = RunContext({}, {}, mode or "core", device or "cuda:0", log, result)
    active = "configuration"
    def run_stage(name, function):
        nonlocal active
        active = name
        entry = {"name": name, "status": "RUNNING", "started_at": utc_timestamp()}
        result["stages"].append(entry)
        ctx.save()
        log.info("Running stage: %s", name, stage=name)
        if on_progress is not None:
            on_progress(dict(entry))
        value = function()
        entry.update(status="COMPLETED", finished_at=utc_timestamp())
        ctx.save()
        if on_progress is not None:
            on_progress(dict(entry))
        return value
    try:
        config = run_stage("configuration", lambda: load_config(config_path, mode=mode, device=device, pixel_size_mm=pixel_size_mm))
        ctx.config, ctx.mode, ctx.device = config, config["mode"], config["device"]
        result["mode"], result["configuration"] = ctx.mode, config
        result["environment"] = run_stage("cuda", lambda: check_cuda(config))
        result["image"] = run_stage("input", lambda: prepare_input(ctx, image_path))
        ctx.manifest = run_stage("preflight", lambda: validate_deployment(config))
        result["integrity"] = ctx.manifest["integrity"]
        result["deployment_manifest_sha256"] = file_hash(resource_path(config["deployment_manifest"]))
        result["quality"] = run_stage("quality", lambda: automorph.prepare_and_assess_quality(ctx))
        ctx.save()
        if not result["quality"]["accepted"]:
            result["status"] = "ERROR"
            report = log.report_error(code="QUALITY_REJECTED", stage="quality",
                message="Image quality was rejected; DR and downstream vessel analysis have been stopped.",
                details={"quality": result["quality"]["predicted_class"], "class_scores": result["quality"]["class_scores"],
                         "result_file": str(ctx.run_dir / "result.json")})
            result["error"] = report.to_dict(include_traceback=False)
            return result
        runners = default_analyses() if analysis_runners is None else analysis_runners
        if not {"dr", "automorph"}.issubset(runners):
            raise ValueError("The required dr and automorph analyses cannot be omitted")
        for name, runner in runners.items():
            def invoke(runner=runner, name=name):
                value = runner(ctx)
                if not isinstance(value, dict) or value.get("status") != "COMPLETED":
                    raise IRISError("ANALYSIS_RESULT_INVALID", "The analysis module did not return a valid completed result.", stage=name,
                                    details={"analysis": name})
                return value
            result["analyses"][name] = run_stage(name, invoke)
            ctx.save()
        result["status"] = "COMPLETED"
        classification = result["analyses"]["dr"]
        measurements = result["analyses"]["automorph"]["measurements"]
        log.info("Analysis completed: DR grade %d (%s); vessel density %.6f; fractal dimension %.6f.",
                 classification["grade"], classification["label"], measurements["density_fraction"],
                 measurements["fractal_dimension"], stage="complete")
        log.info("Results saved to: %s", ctx.run_dir / "result.json", stage="complete")
    except (Exception, KeyboardInterrupt) as error:
        if result["stages"] and result["stages"][-1]["status"] == "RUNNING":
            result["stages"][-1].update(status="ERROR", finished_at=utc_timestamp())
        code = "USER_CANCELLED" if isinstance(error, KeyboardInterrupt) else None
        if not isinstance(error, IRISError) and code is None:
            code = "ANALYSIS_FAILED"
        report = log.report_error(error, code=code, stage=error.stage if isinstance(error, IRISError) else active,
                                  message="Analysis was cancelled by the user." if isinstance(error, KeyboardInterrupt) else None,
                                  details={"result_file": str(ctx.run_dir / "result.json")})
        result["status"], result["error"] = "ERROR", report.to_dict(include_traceback=False)
    finally:
        result["finished_at"] = utc_timestamp()
        result["elapsed_seconds"] = time.perf_counter() - started
        try:
            ctx.save()
        except Exception as error:
            result["status"] = "ERROR"
            report = log.report_error(error, code="OUTPUT_WRITE_FAILED", stage="save",
                                      message="The complete result file could not be saved.", details={"run_directory": ctx.run_dir})
            result["persistence_error"] = report.to_dict(include_traceback=False)
        log.close()
    return result


def verify_installed_weights(*, config_path="config.json", console_stream=None) -> dict:
    """Verify all 52 checkpoints and exit; no image, torch or CUDA is needed."""
    try:
        log = create_logger("IRIS_Verify", console_stream=console_stream)
    except Exception as error:
        report = report_startup_error(error, code="LOG_SETUP_FAILED", console_stream=console_stream)
        return {"schema_version": 1, "operation": "verify_weights", "status": "ERROR",
                "run_directory": None, "error": report.to_dict(include_traceback=False)}
    started = time.perf_counter()
    result = {"schema_version": 1, "operation": "verify_weights", "run_id": log.run_id,
              "run_directory": str(log.run_dir), "status": "RUNNING", "started_at": utc_timestamp(),
              "integrity": None, "error": None, "artifacts": {"result": "result.json", "run_log": "run.log"}}
    ctx = RunContext({}, {}, "full", "unused", log, result)
    try:
        ctx.save()
        config = load_config(config_path)
        log.info("Verifying all DR and AutoMorph checkpoint files.", stage="verification")
        deployment = validate_deployment(config, verify_weights=True, all_modes=True)
        result["integrity"] = deployment["integrity"]
        result["deployment_manifest_sha256"] = file_hash(resource_path(config["deployment_manifest"]))
        result["status"] = "COMPLETED"
        log.info("Weight verification completed: %d checkpoints. No image analysis was performed.",
                 len(result["integrity"]["weights"]), stage="verification")
        log.info("Results saved to: %s", ctx.run_dir / "result.json", stage="verification")
    except (Exception, KeyboardInterrupt) as error:
        report = log.report_error(error, code="USER_CANCELLED" if isinstance(error, KeyboardInterrupt) else None,
                                  stage=error.stage if isinstance(error, IRISError) else "verification",
                                  message="Weight verification was cancelled by the user." if isinstance(error, KeyboardInterrupt) else None)
        result["status"], result["error"] = "ERROR", report.to_dict(include_traceback=False)
    finally:
        result["finished_at"] = utc_timestamp()
        result["elapsed_seconds"] = time.perf_counter() - started
        try:
            ctx.save()
        except Exception as error:
            result["status"] = "ERROR"
            report = log.report_error(error, code="OUTPUT_WRITE_FAILED", stage="save",
                                      message="The verification result file could not be saved.")
            result["persistence_error"] = report.to_dict(include_traceback=False)
        log.close()
    return result
