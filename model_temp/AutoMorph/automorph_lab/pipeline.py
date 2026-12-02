"""Run bookkeeping, immutable input preparation, and explicit stage boundaries."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Callable
from uuid import uuid4

from .project import create_run_dir, output_parent, project_path
from .weights import EXPECTED_WEIGHTS, resolve_weights_root, stage_weights


STAGES = ("preprocess", "quality", "vessels", "artery_vein", "disc_cup", "features")
STAGE_LABELS = {
    "preprocess": "图像预处理",
    "quality": "图像质量评估",
    "vessels": "二值血管分割",
    "artery_vein": "动静脉分割",
    "disc_cup": "视盘/视杯分割和区域定位",
    "features": "形态指标计算",
}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex[:8] + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pid_is_running(pid: int) -> bool:
    """Query liveness without sending a signal (os.kill(pid, 0) is unsafe on Windows)."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.GetExitCodeProcess.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() == 5  # Access denied: conservatively consider it live.
        try:
            exit_code = wintypes.DWORD()
            return not kernel.GetExitCodeProcess(handle, ctypes.byref(exit_code)) or exit_code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _terminate_worker_tree(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    else:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def validate_source(source: Path, weights_root: Path | None = None) -> dict:
    source = project_path(source)
    weights_root = resolve_weights_root(weights_root)
    required = ["M0_Preprocess/fundus_prep.py", "M3_feature_whole_pic/retipy", "M3_feature_zone/retipy"]
    missing = [name for name in required if not (source / name).exists()]
    if missing:
        raise ValueError(f"AutoMorph 源码不完整: {source}; 缺少 {', '.join(missing)}")
    records = {}
    for stage_dir, expected in EXPECTED_WEIGHTS.items():
        files = sorted(stage_weights(weights_root, stage_dir).rglob("*.pth"))
        if len(files) != expected:
            raise ValueError(f"{stage_weights(weights_root, stage_dir)}: 需要 {expected} 个官方权重，找到 {len(files)} 个。")
        entries = []
        for path in files:
            with path.open("rb") as stream:
                header = stream.read(100)
            if path.stat().st_size < 1024 or header.startswith(b"version https://git-lfs.github.com/spec"):
                raise ValueError(f"权重文件不完整或为 Git LFS 指针: {path}")
            entries.append({"path": path.relative_to(weights_root).as_posix(), "bytes": path.stat().st_size,
                            "mtime_ns": path.stat().st_mtime_ns})
        records[stage_dir] = entries
    return records


def source_fingerprint(source: Path) -> dict[str, str]:
    """Hash executable source/configuration; checkpoint identity uses size/mtime inventory."""
    records = {}
    for name in ("M0_Preprocess", *EXPECTED_WEIGHTS, "M3_feature_whole_pic", "M3_feature_zone"):
        for path in sorted((source / name).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix.lower() in {".py", ".cfg", ".config", ".json", ".ini"}:
                records[path.relative_to(source).as_posix()] = file_hash(path)
    return records


def discover_images(images: Path, max_images: int | None = None) -> list[Path]:
    images = images.expanduser().resolve()
    if images.is_file():
        files = [images] if images.suffix.lower() in IMAGE_SUFFIXES else []
    elif images.is_dir():
        files = sorted((p for p in images.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
                       key=lambda p: p.name.casefold())
    else:
        raise ValueError(f"输入图像位置不存在: {images}")
    if max_images is not None:
        if max_images < 1:
            raise ValueError("--max-images 必须大于 0。")
        files = files[:max_images]
    if not files:
        raise ValueError(f"没有可处理的图像: {images}")
    identities = {}
    for path in files:
        identity = path.stem.casefold()
        if identity in identities:
            raise ValueError(f"图像 ID 重复（忽略大小写）: {identities[identity].name}, {path.name}。请先重命名。")
        identities[identity] = path
    return files


def _read_resolutions(path: Path | None) -> dict[str, float]:
    if path is None:
        return {}
    if not path.is_file():
        raise ValueError(f"分辨率 CSV 不存在: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"fundus", "res"}.issubset(reader.fieldnames):
            raise ValueError("分辨率 CSV 必须包含 fundus,res 两列；res 为原图的 mm/pixel。")
        values = {}
        for row in reader:
            name = row["fundus"]
            value = float(row["res"])
            if not name or not math.isfinite(value) or value <= 0:
                raise ValueError(f"无效分辨率行: {row}")
            if name in values:
                raise ValueError(f"分辨率 CSV 出现重复图像名: {name}")
            values[name] = value
    return values


def create_run(source: Path, images: Path, output: Path, resolution_csv: Path | None = None,
               ground_truth: Path | None = None, device: str = "auto", batch_size: int = 1,
               workers: int = 0, max_images: int | None = None, calibrated: bool = False,
               weights_root: Path | None = None) -> Path:
    """Copy selected images into a new run; never write to the source repository."""
    from PIL import Image

    source, images = project_path(source), project_path(images)
    if batch_size < 1 or workers < 0:
        raise ValueError("batch_size 必须大于 0，workers 不得小于 0。")
    if not re.fullmatch(r"auto|cpu|cuda(?::\d+)?", device):
        raise ValueError(f"不支持的 device: {device}")
    output = output_parent(output)
    if output == source or source in output.parents:
        raise ValueError("输出目录必须位于原始 AutoMorph 仓库之外。")
    weights_root = resolve_weights_root(weights_root)
    weights = validate_source(source, weights_root)
    selected = discover_images(images, max_images)
    explicit_resolution = resolution_csv is not None
    if resolution_csv is None:
        container = images if images.is_dir() else images.parent
        resolution_csv = next((path for path in (container / "resolution_information.csv",
                                                 container.parent / "resolution_information.csv") if path.is_file()), None)
    resolution_csv = project_path(resolution_csv) if resolution_csv else None
    values = _read_resolutions(resolution_csv)
    if explicit_resolution:
        missing = [p.name for p in selected if p.name not in values]
        if missing:
            raise ValueError(f"分辨率 CSV 缺少图像: {', '.join(missing)}")
    if calibrated and (resolution_csv is None or any(p.name not in values for p in selected)):
        raise ValueError("--calibrated 需要为每张输入图像提供真实的分辨率 CSV。")
    if ground_truth is not None:
        ground_truth = project_path(ground_truth)
        if not ground_truth.is_dir():
            raise ValueError(f"人工血管标注目录不存在: {ground_truth}")

    # Decode all selected images before creating a partial run directory.
    decoded = []
    for path in selected:
        try:
            with Image.open(path) as image:
                image.verify()
                if image.width < 16 or image.height < 16:
                    raise ValueError("图像小于 16×16")
        except Exception as exc:
            raise ValueError(f"输入图像不能解码: {path}: {exc}") from exc
        decoded.append(path)
    run_dir = create_run_dir("AutoMorph", output)
    (run_dir / "images").mkdir()
    (run_dir / "Results").mkdir()
    records, used = [], set()
    original_safe = {p.stem.casefold() for p in decoded if re.fullmatch(r"[A-Za-z0-9_-]+", p.stem)}
    for index, path in enumerate(decoded, 1):
        stem = path.stem if re.fullmatch(r"[A-Za-z0-9_-]+", path.stem) else f"img{index:06d}"
        if stem.casefold() in used or (stem != path.stem and stem.casefold() in original_safe):
            stem = f"img{index:06d}_{hashlib.sha256(path.name.encode()).hexdigest()[:8]}"
        used.add(stem.casefold())
        staged_name = stem + ".png"
        target = run_dir / "images" / staged_name
        with Image.open(path) as image:
            image.convert("RGB").save(target)
        records.append({"source_path": str(path), "source_name": path.name, "staged_name": staged_name,
                        "sha256": file_hash(path), "staged_sha256": file_hash(target),
                        "resolution": values.get(path.name, 1.0),
                        "resolution_origin": "csv" if path.name in values else "placeholder"})
    with (run_dir / "resolution_information.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["fundus", "res"])
        writer.writerows((r["staged_name"], r["resolution"]) for r in records)
    config = {"project_root": str(project_path(".")), "source": str(source), "weights_root": str(weights_root),
              "run_dir": str(run_dir), "images_dir": str(images),
              "resolution_csv": str(resolution_csv) if resolution_csv else None,
              "ground_truth": str(ground_truth) if ground_truth else None,
              "device": device, "batch_size": batch_size, "workers": workers,
              "calibrated": bool(calibrated)}
    manifest = {"schema_version": 2, "model": "AutoMorph", "created_at": utc_now(), "updated_at": utc_now(),
                "config": config, "images": records, "weights": weights,
                "source_fingerprint": source_fingerprint(source),
                "resolution_sha256": file_hash(run_dir / "resolution_information.csv"),
                "evaluation_scope": "annotated vessel evaluation where alignment is verified" if ground_truth else
                                    "pipeline output checks and visual inspection; no ground-truth accuracy claims",
                "stages": {s: {"status": "pending", "decision": None, "attempts": 0} for s in STAGES}}
    write_json(run_dir / "manifest.json", manifest)
    return run_dir


class Pipeline:
    def __init__(self, run_dir: Path, worker_runner: Callable | None = None, reporter: Callable | None = None,
                 input_fn: Callable = input, output_fn: Callable = print, opener: Callable | None = None):
        self.run_dir = output_parent(project_path(run_dir))
        self.path = self.run_dir / "manifest.json"
        if not self.path.is_file():
            raise ValueError(f"这不是有效的实验目录（缺少 manifest.json）: {self.run_dir}")
        self.manifest = read_json(self.path)
        if self.manifest.get("schema_version") != 2 or tuple(self.manifest.get("stages", {})) != STAGES:
            raise ValueError("实验清单使用旧版路径布局或环节列表不兼容；请按新的 IRIS 权重/输出规则新建实验。")
        self.config = self.manifest["config"]
        self.config["run_dir"] = str(self.run_dir)
        self.input, self.output = input_fn, output_fn
        self.worker_runner = worker_runner or self._run_worker
        self.reporter = reporter or self._default_reporter
        self.opener = opener or self._open_report

    def _save(self) -> None:
        self.manifest["updated_at"] = utc_now()
        write_json(self.path, self.manifest)

    @contextlib.contextmanager
    def _lock(self):
        path = self.run_dir / ".run.lock"
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                pid = int(read_json(path)["pid"])
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                raise ValueError(f"实验锁无法识别，请检查是否仍有进程运行: {path}") from exc
            if _pid_is_running(pid):
                raise ValueError(f"实验正在运行（PID {pid}）: {self.run_dir}")
            path.unlink()
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump({"pid": os.getpid(), "created_at": utc_now()}, stream)
        try:
            yield
        finally:
            path.unlink(missing_ok=True)

    def _default_reporter(self, stage, run_dir, source, ground_truth):
        from .reports import inspect_stage
        return inspect_stage(stage, run_dir, source, ground_truth)

    def _run_worker(self, stage, config) -> None:
        logs = self.run_dir / "logs"
        logs.mkdir(exist_ok=True)
        attempt = self.manifest["stages"][stage]["attempts"]
        log_path = logs / f"{stage}_{attempt:02d}.log"
        command = [sys.executable, "-B", "-u", "-m", "automorph_lab.worker", "--source", config["source"],
                   "--weights-root", config["weights_root"], "--run-dir", str(self.run_dir), "--stage", stage, "--device", config["device"],
                   "--batch-size", str(config["batch_size"]), "--workers", str(config["workers"])]
        environment = os.environ.copy()
        package_root = str(Path(__file__).resolve().parent.parent)
        environment["PYTHONPATH"] = package_root + os.pathsep + environment.get("PYTHONPATH", "")
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        environment["PYTHONIOENCODING"] = "utf-8"
        environment["PYTHONUNBUFFERED"] = "1"
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=package_root, env=environment, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            try:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    self.output(line.rstrip())
                code = process.wait()
                if code:
                    raise RuntimeError(f"环节进程退出码 {code}。日志: {log_path}")
            except BaseException:
                _terminate_worker_tree(process)
                raise
            finally:
                process.stdout.close()

    def _open_report(self, report: dict) -> None:
        import webbrowser
        artifacts = report.get("artifacts", {})
        paths = artifacts.values() if isinstance(artifacts, dict) else artifacts
        candidate = next((Path(p) for p in paths if isinstance(p, str) and p.lower().endswith(".html")), None)
        if candidate is None or not candidate.is_file():
            self.output("没有可打开的 HTML 报告；请查看上面的数据路径。")
            return
        webbrowser.open(candidate.resolve().as_uri())

    def _display(self, stage: str, report: dict) -> None:
        self.output(f"\n{'=' * 64}\n{STAGE_LABELS[stage]} | {report.get('status', 'unknown')}")
        self.output(report.get("message", ""))
        if report.get("counts"):
            self.output(json.dumps(report["counts"], ensure_ascii=False, indent=2))
        rows = report.get("rows", [])
        for row in rows[:10]:
            self.output(json.dumps(row, ensure_ascii=False, default=str))
        if len(rows) > 10:
            self.output(f"终端显示前 10 / {len(rows)} 条；完整数据已保存在报告中。")
        for warning in report.get("warnings", []):
            self.output(f"提示: {warning}")
        for name, path in report.get("artifacts", {}).items():
            self.output(f"{name}: {path}")

    def _prompt(self, stage: str, report: dict, allow_continue: bool) -> str:
        choices = "[c] 继续下一环节 / " if allow_continue else ""
        prompt = choices + "[o] 打开报告 / [r] 重跑当前环节 / [q 或回车] 保存并退出: "
        while True:
            try:
                answer = self.input(prompt).strip().casefold()
            except (EOFError, KeyboardInterrupt):
                self.output("\n没有获得继续确认，已暂停。")
                return "stop"
            if answer in {"", "q", "n", "no", "stop", "quit", "exit", "否", "退出"}:
                return "stop"
            if answer in {"c", "y", "yes", "continue", "是", "继续"}:
                if allow_continue:
                    return "continue"
                self.output("当前环节被阻塞或失败，不能进入下一环节。")
            elif answer in {"r", "retry", "rerun", "重跑"}:
                return "rerun"
            elif answer in {"o", "open", "打开"}:
                self.opener(report)
            else:
                self.output("请输入 c、o、r 或 q。")

    def _inside_run(self, path: Path) -> Path:
        path = path.resolve()
        if path == self.run_dir or self.run_dir not in path.parents:
            raise ValueError(f"拒绝移动实验目录之外的文件: {path}")
        return path

    def reset_from(self, stage: str) -> None:
        """Archive affected outputs before rerunning; preserve prerequisites and history."""
        if stage not in STAGES:
            raise ValueError(f"未知环节: {stage}")
        archive = self.run_dir / "history" / (time.strftime("%Y%m%d_%H%M%S", time.gmtime()) + "_" + uuid4().hex[:8])
        results = self.run_dir / "Results"
        index = STAGES.index(stage)
        candidates = []
        seeds = {}
        if stage == "preprocess":
            candidates = [results]
        elif stage == "quality":
            candidates = [results / "M1", results / "M2", results / "M3"]
        elif stage == "vessels":
            candidates = [results / "M2", results / "M3"]
        elif stage in {"artery_vein", "disc_cup"}:
            candidates = [results / "M2" / "optic_disc_cup", results / "M3"]
            if stage == "artery_vein":
                candidates.append(results / "M2" / "artery_vein")
            for root in (results / "M2" / "binary_vessel", results / "M2" / "artery_vein"):
                if root.is_dir() and root not in candidates:
                    candidates.extend(p for p in root.iterdir() if p.is_dir() and "centred" in p.name)
        else:
            # The disc stage owns these prerequisite CSVs, although both live under M3.
            for centered in ("Disc_centred", "Macular_centred"):
                path = results / "M3" / centered / "Disc_cup_results.csv"
                if path.is_file():
                    seeds[path.relative_to(self.run_dir)] = path.read_bytes()
            candidates = [results / "M3"]
        for downstream in STAGES[index:]:
            candidates.append(self.run_dir / "review" / downstream)
        existing = []
        for path in candidates:
            if path.exists():
                path = self._inside_run(path)
                if not any(parent == path or parent in path.parents for parent in existing):
                    existing.append(path)
        for path in existing:
            destination = archive / path.relative_to(self.run_dir)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(destination))
        for relative, data in seeds.items():
            path = self.run_dir / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        results.mkdir(exist_ok=True)
        for downstream in STAGES[index:]:
            old = self.manifest["stages"][downstream]
            self.manifest["stages"][downstream] = {"status": "pending", "decision": None,
                                                       "attempts": old.get("attempts", 0)}
        self._save()
        self.output(f"已归档受影响的旧结果；将重跑 {stage}。历史目录: {archive}")

    def _verify_inputs(self):
        source = Path(self.config["source"])
        current_weights = validate_source(source, Path(self.config["weights_root"]))
        if current_weights != self.manifest["weights"]:
            raise ValueError("原始权重文件清单、大小或修改时间发生变化；请新建实验，避免混用旧结果。")
        if self.manifest.get("source_fingerprint") != source_fingerprint(source):
            raise ValueError("AutoMorph 源码或模型配置发生变化，或旧清单缺少指纹；请新建实验。")
        scale_path = self.run_dir / "resolution_information.csv"
        if not scale_path.is_file() or file_hash(scale_path) != self.manifest.get("resolution_sha256"):
            raise ValueError("实验分辨率表丢失或被修改；请新建实验，避免混用不同标定的结果。")
        for record in self.manifest["images"]:
            path = self.run_dir / "images" / record["staged_name"]
            if not path.is_file() or file_hash(path) != record["staged_sha256"]:
                raise ValueError(f"实验输入丢失或被修改: {path}。请新建实验。")

    def run(self, stop_after: str = "features") -> int:
        if stop_after not in STAGES:
            raise ValueError(f"未知停止环节: {stop_after}")
        with self._lock():
            self.manifest = read_json(self.path)
            self.config = self.manifest["config"]
            self.config["run_dir"] = str(self.run_dir)
            self._verify_inputs()
            end = STAGES.index(stop_after)
            index = 0
            while index <= end:
                stage = STAGES[index]
                record = self.manifest["stages"][stage]
                if record["status"] == "completed" and record.get("decision") == "continue":
                    index += 1
                    continue
                if record["status"] in {"running", "failed", "blocked"}:
                    self.output(f"此前 {stage} 未完成；先归档旧输出。")
                    self.reset_from(stage)
                    record = self.manifest["stages"][stage]
                if record["status"] != "completed":
                    self._verify_inputs()
                    record.update(status="running", started_at=utc_now(), decision=None,
                                  attempts=record.get("attempts", 0) + 1)
                    self._save()
                    self.output(f"\n开始 {index + 1}/{len(STAGES)}: {STAGE_LABELS[stage]}")
                    try:
                        self.worker_runner(stage, self.config)
                        report = self.reporter(stage, self.run_dir, Path(self.config["source"]),
                                               Path(self.config["ground_truth"]) if self.config.get("ground_truth") else None)
                        record["status"] = "blocked" if report.get("status") == "blocked" else "completed"
                        record.update(report=report, ended_at=utc_now())
                        self._save()
                    except KeyboardInterrupt:
                        record.update(status="failed", error="用户中断", decision="stop", ended_at=utc_now())
                        self._save()
                        self.output("已中断并保存状态；可使用 --resume 恢复。")
                        return 130
                    except Exception as exc:
                        record.update(status="failed", error=str(exc), ended_at=utc_now())
                        report = {"status": "blocked", "message": str(exc), "counts": {}, "rows": [],
                                  "warnings": [], "artifacts": {"logs": str(self.run_dir / "logs")}}
                        record["report"] = report
                        self._save()
                report = record["report"]
                self._display(stage, report)
                completed = record["status"] == "completed"
                if completed and index == end:
                    record["decision"] = "stop"
                    self._save()
                    self.output("已到达指定结束环节。结果已保存。")
                    return 0
                action = self._prompt(stage, report, allow_continue=completed)
                if action == "rerun":
                    self.reset_from(stage)
                    continue
                record["decision"] = action
                self._save()
                if action == "stop":
                    self.output(f"实验已保存: {self.run_dir}\n恢复命令: python automorph_cli.py --resume \"{self.run_dir}\"")
                    return 0 if completed else 1
                index += 1
            return 0
