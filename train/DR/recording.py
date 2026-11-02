"""Write durable experiment records and monitor devices without extra packages."""

from __future__ import annotations

import ctypes
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import logging
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading
import time
import uuid

from .config import PROJECT_ROOT
from .data import file_hash


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean_json(value):
    if isinstance(value, dict):
        return {str(key): clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        return clean_json(value.item())
    return value


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(clean_json(value), indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def append_jsonl(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(clean_json(value), ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class RunRecord:
    """Create a fresh timestamped record, including resumed and failed attempts."""

    def __init__(self, cfg: dict, kind: str = "training", root: Path = PROJECT_ROOT,
                 parent: str | None = None):
        name = "".join(c if c.isalnum() or c in "_-" else "_" for c in cfg["experiment"])[:60]
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        self.path = root / "train" / "DR" / "records" / f"{stamp}_{name}_{uuid.uuid4().hex[:6]}"
        self.path.mkdir(parents=True, exist_ok=False)
        self.state = {"id": self.path.name, "kind": kind, "experiment": cfg["experiment"],
                      "note": cfg.get("note", ""), "started_at": utc_now(), "status": "initializing",
                      "project_root": str(root), "parent_checkpoint": parent,
                      "python_command": sys.argv, "pid": os.getpid()}
        write_json(self.path / "config.json", cfg)
        self.update()
        self.logger = logging.getLogger(f"iris.dr.{self.path.name}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        (self.path / "logs").mkdir()
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        for handler in (logging.StreamHandler(sys.stdout),
                        logging.FileHandler(self.path / "logs" / "run.log", encoding="utf-8")):
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
        self.logger.info("Record directory: %s", self.path)

    def update(self, **fields):
        self.state.update(fields)
        self.state["updated_at"] = utc_now()
        write_json(self.path / "run.json", self.state)

    def snapshot_code(self, root: Path = PROJECT_ROOT):
        source = root / "train" / "DR"
        hashes = {}
        paths = [path for path in source.rglob("*") if path.is_file()
                 and path.suffix in (".py", ".json", ".md")
                 and not any(part in ("records", "__pycache__") for part in path.relative_to(source).parts)]
        for path in paths:
            relative = path.relative_to(root)
            target = self.path / "code_snapshot" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            hashes[relative.as_posix()] = file_hash(path)
        for relative in ("requirements.txt", "train/__init__.py"):
            path = root / relative
            if path.is_file():
                target = self.path / "code_snapshot" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
                hashes[relative] = file_hash(path)
        write_json(self.path / "code_snapshot" / "sha256.json", hashes)
        code_hash = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
        self.update(code_sha256=code_hash)

    def close(self):
        for handler in list(self.logger.handlers):
            handler.close()
            self.logger.removeHandler(handler)


def environment_info(device=None) -> dict:
    import torch
    packages = {}
    for name in ("torch", "torchvision", "numpy", "Pillow", "opencv-python-headless",
                 "scikit-learn", "scipy", "matplotlib", "tensorboard", "tqdm"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    gpu = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(index)
            gpu.append({"logical_index": index, "name": prop.name,
                        "memory_bytes": prop.total_memory,
                        "compute_capability": [prop.major, prop.minor],
                        "uuid": str(getattr(prop, "uuid", "unknown"))})
    return {"captured_at": utc_now(), "platform": platform.platform(), "hostname": platform.node(),
            "python": sys.version, "python_executable": sys.executable,
            "conda_prefix": os.environ.get("CONDA_PREFIX"), "packages": packages,
            "cpu_count": os.cpu_count(), "cuda_available": torch.cuda.is_available(),
            "cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "gpus": gpu,
            "selected_device": str(device) if device is not None else None,
            "nvidia_smi": shutil.which("nvidia-smi")}


def _host_memory() -> dict:
    """Read host and process memory through platform interfaces."""
    result = {}
    try:
        if os.name == "nt":
            from ctypes import wintypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
                    (name, ctypes.c_ulonglong) for name in
                    ("total", "available", "total_page", "available_page", "total_virtual",
                     "available_virtual", "extended")]

            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                result.update(system_ram_total_bytes=status.total, system_ram_available_bytes=status.available)

            class ProcessMemory(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("page_faults", wintypes.DWORD)] + [
                    (name, ctypes.c_size_t) for name in ("peak_rss", "rss", "peak_paged", "paged",
                                                        "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]

            counters = ProcessMemory()
            counters.cb = ctypes.sizeof(counters)
            current_process = ctypes.windll.kernel32.GetCurrentProcess
            current_process.restype = wintypes.HANDLE
            getter = ctypes.windll.psapi.GetProcessMemoryInfo
            getter.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
            if getter(current_process(), ctypes.byref(counters), counters.cb):
                result["process_rss_bytes"] = counters.rss
        elif Path("/proc/meminfo").exists():
            values = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                key, value = line.split(":", 1)
                values[key] = int(value.strip().split()[0]) * 1024
            result.update(system_ram_total_bytes=values.get("MemTotal"),
                          system_ram_available_bytes=values.get("MemAvailable"))
            pages = int(Path("/proc/self/statm").read_text().split()[1])
            result["process_rss_bytes"] = pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError) as exc:
        result["host_memory_error"] = str(exc)
    return result


class DeviceMonitor:
    """Append device observations periodically and at explicit progress points."""

    def __init__(self, record: Path, device, interval: float):
        self.path = record / "logs" / "devices.jsonl"
        self.device = device
        self.interval = interval
        self.event = threading.Event()
        self.lock = threading.Lock()
        self.previous = (time.monotonic(), time.process_time())
        self.thread = None

    def sample(self, **context):
        import torch
        with self.lock:
            now = (time.monotonic(), time.process_time())
            wall = now[0] - self.previous[0]
            cpu = 100 * (now[1] - self.previous[1]) / wall if wall > 0 else None
            self.previous = now
            row = {"timestamp": utc_now(), "process_cpu_percent_sum_of_cores": cpu,
                   **_host_memory(), **context}
            if self.device is not None and self.device.type == "cuda":
                row.update(cuda_allocated_bytes=torch.cuda.memory_allocated(self.device),
                           cuda_reserved_bytes=torch.cuda.memory_reserved(self.device),
                           cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device))
            executable = shutil.which("nvidia-smi")
            if executable:
                try:
                    completed = subprocess.run([executable,
                        "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True,
                        timeout=3, check=True,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    row["nvidia_smi_all_physical_gpus"] = [
                        dict(zip(("index", "uuid", "utilization_percent", "memory_used_mib", "memory_total_mib",
                                  "temperature_c", "power_w"), [part.strip() for part in line.split(",")]))
                        for line in completed.stdout.splitlines() if line.strip()]
                except (OSError, subprocess.SubprocessError) as exc:
                    row["nvidia_smi_error"] = str(exc)
            append_jsonl(self.path, row)

    def start(self):
        self.sample(event="monitor_start")

        def worker():
            while not self.event.wait(self.interval):
                try:
                    self.sample(event="periodic")
                except Exception as exc:
                    append_jsonl(self.path, {"timestamp": utc_now(), "monitor_error": repr(exc)})

        self.thread = threading.Thread(target=worker, name="iris-device-monitor", daemon=True)
        self.thread.start()

    def stop(self):
        self.event.set()
        if self.thread:
            self.thread.join(timeout=10)
        self.sample(event="monitor_stop")
