"""One AutoMorph stage per process, using read-only official model weights."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys

from .worker_support import install_checkpoint_compatibility, merge_features, prepare_snapshot
from .project import output_parent, project_path
from .weights import resolve_weights_root


STAGES = ("preprocess", "quality", "vessels", "artery_vein", "disc_cup", "features")


def resolve_device(value: str) -> str:
    import torch

    if value == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Supported devices are auto, cpu, cuda, and cuda:N")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable in this Python environment")
        index = device.index if device.index is not None else 0
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {index} does not exist")
        return f"cuda:{index}"
    return "cpu"


def _load_file(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import upstream module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def preprocess(snapshot: Path, run_dir: Path) -> None:
    """Use the original geometry algorithm, but report every failed image."""
    from PIL import Image

    prep = _load_file(snapshot / "M0_Preprocess" / "fundus_prep.py", "_automorph_fundus_prep")
    output = run_dir / "Results" / "M0"
    (output / "images").mkdir(parents=True, exist_ok=True)
    with (run_dir / "resolution_information.csv").open(newline="", encoding="utf-8-sig") as stream:
        resolutions = {row["fundus"]: float(row["res"]) for row in csv.DictReader(stream)}
    rows, errors, geometry = [], [], {}
    images = sorted(p for p in (run_dir / "images").iterdir() if p.is_file() and p.suffix.lower() == ".png")
    for path in images:
        try:
            resolution = resolutions[path.name]
            if not math.isfinite(resolution) or resolution <= 0:
                raise ValueError("Pixel resolution must be positive and finite")
            image = prep.imread(path.as_posix())
            original_size = [int(image.shape[1]), int(image.shape[0])]
            result, borders, mask, _, radii, centers_w, centers_h = prep.process_without_gb(
                image, image.copy(), [], [], [])
            if result.size == 0 or radii[0] <= 0:
                raise ValueError("No usable fundus field detected")
            Image.fromarray(result).save(output / "images" / path.name)
            scale = radii[0] * 2 / 912
            rows.append({"Name": path.name, "centre_w": centers_w[0], "centre_h": centers_h[0],
                         "radius": radii[0], "Scale": scale, "Scale_resolution": resolution * scale * 1000})
            geometry[path.name] = {"original_size": original_size,
                                   "processed_size": [int(result.shape[1]), int(result.shape[0])],
                                   "crop_border": [int(v) for v in borders[0]],
                                   "pad_border": [int(v) for v in borders[1]],
                                   "radius": int(radii[0])}
            mask_dir = output / "fov_masks"
            mask_dir.mkdir(exist_ok=True)
            Image.fromarray(mask).save(mask_dir / path.name)
            print(f"Preprocessed {path.name}: {original_size} -> {geometry[path.name]['processed_size']}", flush=True)
        except Exception as exc:
            errors.append({"image": path.name, "error": f"{type(exc).__name__}: {exc}"})
            print(f"PREPROCESS FAILED {path.name}: {exc}", file=sys.stderr, flush=True)
    with (output / "crop_info.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["Name", "centre_w", "centre_h", "radius", "Scale", "Scale_resolution"])
        writer.writeheader()
        writer.writerows(rows)
    (output / "geometry.json").write_text(json.dumps(geometry, indent=2), encoding="utf-8")
    (output / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    if not images:
        raise RuntimeError("No staged PNG images found")
    if errors:
        raise RuntimeError(f"{len(errors)} of {len(images)} images failed preprocessing; see Results/M0/errors.json")


def _execute(script: Path, arguments: list[str], args, device: str) -> None:
    package_parent = Path(__file__).resolve().parent.parent
    environment = os.environ.copy()
    environment.update({"AUTOMORPH_DATA": args.run_dir.resolve().as_posix(),
                        "IRIS_DEVICE": device, "IRIS_BATCH_SIZE": str(args.batch_size),
                        "IRIS_WORKERS": str(args.workers), "PYTHONUTF8": "1",
                        "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "4",
                        "MPLCONFIGDIR": (args.run_dir / ".runtime" / "matplotlib").as_posix()})
    environment["PYTHONPATH"] = str(package_parent) + os.pathsep + environment.get("PYTHONPATH", "")
    command = [sys.executable, "-B", "-u", "-m", "automorph_lab.worker", "--source", str(args.source),
               "--weights-root", str(args.weights_root), "--run-dir", str(args.run_dir), "--stage", args.stage, "--device", device,
               "--batch-size", str(args.batch_size), "--workers", str(args.workers),
               "--internal-script", str(script), "--", *arguments]
    print(f"Running {script.name} on {device}", flush=True)
    child = subprocess.Popen(command, cwd=script.parent, env=environment)
    try:
        returncode = child.wait()
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)
    except BaseException:
        if child.poll() is None:
            if os.name == "nt":
                # Only the process created above and its descendants are targeted.
                subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            else:
                child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        raise


def _require_eligible(run_dir: Path) -> None:
    folder = run_dir / "Results" / "M1" / "Good_quality"
    if not folder.is_dir() or not any(folder.glob("*.png")):
        raise RuntimeError("No images passed the quality gate; segmentation cannot run")


def run_stage(args) -> None:
    args.source = project_path(args.source)
    args.run_dir = output_parent(project_path(args.run_dir))
    args.weights_root = resolve_weights_root(args.weights_root)
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError("Batch size must be positive; workers cannot be negative")
    device = resolve_device(args.device)
    snapshot = prepare_snapshot(args.source, args.run_dir, args.weights_root)
    if args.stage == "preprocess":
        preprocess(snapshot, args.run_dir)
    elif args.stage == "quality":
        module = snapshot / "M1_Retinal_Image_quality_EyePACS"
        _execute(module / "test_outside.py", ["--epochs", "1", "--batch-size", str(args.batch_size),
                 "--task_name", "Retinal_quality", "--model", "efficientnet", "--round", "0",
                 "--train_on_dataset", "EyePACS_quality", "--test_on_dataset", "customised_data",
                 "--test_csv_dir", (args.run_dir / "Results/M0/images").as_posix() + "/",
                 "--n_classes", "3", "--seed_num", "42"], args, device)
        _execute(module / "merge_quality_assessment.py", [], args, device)
    elif args.stage == "vessels":
        _require_eligible(args.run_dir)
        _execute(snapshot / "M2_Vessel_seg/test_outside_integrated.py", [
            "--epochs", "1", "--batchsize", str(args.batch_size), "--dataset", "ALL-SIX",
            "--dataset_test", "ALL-SIX", "--uniform", "True", "--jn", "20210630_uniform_thres40_ALL-SIX",
            "--worker_num", str(args.workers), "--save_model", "best", "--train_test_mode", "test",
            "--pre_threshold", "40.0", "--out_test", (args.run_dir / "Results/M2/binary_vessel").as_posix() + "/"], args, device)
    elif args.stage == "artery_vein":
        _require_eligible(args.run_dir)
        _execute(snapshot / "M2_Artery_vein/test_outside.py", ["--batch-size", str(args.batch_size),
                 "--dataset", "ALL-AV", "--job_name", "20210724_ALL-AV_randomseed", "--checkstart", "1401",
                 "--uniform", "True"], args, device)
    elif args.stage == "disc_cup":
        _require_eligible(args.run_dir)
        _execute(snapshot / "M2_lwnet_disc_cup/generate_av_results.py", ["--config_file",
                 (snapshot / "M2_lwnet_disc_cup/experiments/wnet_All_three_1024_disc_cup/30/config.cfg").as_posix(),
                 "--im_size", "512", "--device", device], args, device)
    elif args.stage == "features":
        tasks = [
            "M3_feature_zone/retipy/create_datasets_disc_centred_B.py",
            "M3_feature_zone/retipy/create_datasets_disc_centred_C.py",
            "M3_feature_zone/retipy/create_datasets_macular_centred_B.py",
            "M3_feature_zone/retipy/create_datasets_macular_centred_C.py",
            "M3_feature_whole_pic/retipy/create_datasets_macular_centred.py",
            "M3_feature_whole_pic/retipy/create_datasets_disc_centred.py",
        ]
        for task in tasks:
            _execute(snapshot / task, [], args, device)
        merge_features(args.run_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--weights-root", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--internal-script", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("script_args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.internal_script:
        script = args.internal_script.resolve()
        runtime = (args.run_dir / ".runtime" / "upstream").resolve()
        if not script.is_relative_to(runtime) or script.suffix != ".py":
            raise ValueError("Internal script must be a Python file in this run's snapshot")
        import torch
        torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))
        install_checkpoint_compatibility(resolve_weights_root(args.weights_root))
        sys.path.insert(0, str(script.parent))
        script_arguments = args.script_args[1:] if args.script_args[:1] == ["--"] else args.script_args
        sys.argv = [str(script), *script_arguments]
        runpy.run_path(str(script), run_name="__main__")
    else:
        run_stage(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
