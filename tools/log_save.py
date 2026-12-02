"""UTF-8 project/run log persistence, confined to IRIS/output."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import json
import logging
import os
from pathlib import Path
import time

import iris_paths


def _normalized(path: Path) -> Path:
    # Windows may return an extended prefix for an existing/locked long path,
    # but omit it for a not-yet-created sibling. They denote the same location.
    value = str(path)
    if os.name == "nt" and value.startswith("\\\\?\\UNC\\"):
        return Path("\\\\" + value[8:])
    if os.name == "nt" and value.startswith("\\\\?\\"):
        return Path(value[4:])
    return path


def _output_root() -> Path:
    root = _normalized(iris_paths.output_parent())
    project = _normalized(iris_paths.project_path("."))
    if project not in root.parents:
        raise ValueError("IRIS/output must resolve inside the IRIS project")
    return root


def checked_output_file(path: str | Path) -> Path:
    root = _output_root()
    candidate = _normalized(iris_paths.project_path(path))
    if root not in candidate.parents:
        raise ValueError("A log file must be beneath IRIS/output")
    return candidate


@contextmanager
def _file_lock(path: Path, timeout: float = 10.0):
    """Serialize complete records from independent Windows processes."""
    with path.open("a+b") as lock:
        deadline = time.monotonic() + timeout
        if os.name == "nt":
            import msvcrt
            while True:
                try:
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                        raise
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out acquiring log lock: {path}") from error
                    time.sleep(0.01)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            while True:
                try:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError as error:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out acquiring log lock: {path}") from error
                    time.sleep(0.01)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


class FileLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds")
        header = (f"{timestamp} | {record.levelname:<7} | run={record.run_id} "
                  f"| entry={record.entrypoint} | stage={record.stage} | pid={record.process}")
        if getattr(record, "error_report", None) is not None:
            report = record.error_report
            body = "error=" + json.dumps(report.to_dict(include_traceback=False),
                                        ensure_ascii=False, allow_nan=False)
            if report.traceback:
                body += "\n" + report.traceback.rstrip("\n")
        else:
            body = record.getMessage()
            if getattr(record, "details", None):
                body += " | details=" + json.dumps(record.details, ensure_ascii=False, allow_nan=False)
            if getattr(record, "captured_stream", None):
                body = f"[{record.captured_stream}] " + body
        return f"{header} | {body}"


class LockedFileHandler(logging.Handler):
    """Append under an OS lock; never truncate or silently drop write failures."""

    def __init__(self, filename: str | Path, *, level: int):
        super().__init__(level)
        self.path = checked_output_file(filename)
        self.lock_path = checked_output_file(self.path.with_suffix(self.path.suffix + ".lock"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Fail early if the requested destination cannot be written.
        with self.path.open("ab"):
            pass
        self.setFormatter(FileLogFormatter())

    def emit(self, record: logging.LogRecord) -> None:
        # Re-resolve destinations to catch changed symlinks/junctions as well.
        path = checked_output_file(self.path)
        lock_path = checked_output_file(self.lock_path)
        payload = (self.format(record) + "\n").encode("utf-8", errors="backslashreplace")
        with _file_lock(lock_path):
            with path.open("ab") as stream:
                stream.write(payload)
                stream.flush()


def project_log_path() -> Path:
    return checked_output_file(_output_root() / "logs" / "iris.log")


def run_log_path(run_dir: str | Path) -> Path:
    root = _output_root()
    run = _normalized(iris_paths.project_path(run_dir))
    if root not in run.parents:
        raise ValueError("A run directory must be beneath IRIS/output")
    logs = _normalized(iris_paths.project_path(root / "logs"))
    if run == root or run == logs or logs in run.parents:
        raise ValueError("A run directory must be a separate child of IRIS/output, not output/logs")
    if not run.is_dir():
        raise FileNotFoundError(f"Create the run with iris_paths.create_run_dir() first: {run}")
    result = checked_output_file(run / "run.log")
    if result.parent != run:
        raise ValueError("The run log resolves outside its run directory")
    return result
