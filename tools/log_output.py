"""The public IRIS logging interface and detailed terminal presentation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timezone
import logging
from pathlib import Path
import re
import sys
from threading import RLock
from typing import Any, TextIO
from uuid import uuid4

import iris_paths

from .errors import ErrorReport, IRISError, build_error_report, format_error, json_value
from .log_save import LockedFileHandler, project_log_path, run_log_path


def _write_text(stream: TextIO, text: str) -> None:
    try:
        stream.write(text + "\n")
    except UnicodeEncodeError:
        encoding = getattr(stream, "encoding", None) or "utf-8"
        stream.write((text + "\n").encode(encoding, errors="backslashreplace").decode(encoding))
    stream.flush()


class ConsoleLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        if getattr(record, "error_report", None) is not None:
            return format_error(record.error_report)
        timestamp = datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds")
        return (f"{timestamp} | {record.levelname:<7} | run={record.run_id} "
                f"| entry={record.entrypoint} | stage={record.stage} | {record.getMessage()}")


class _ConsoleHandler(logging.Handler):
    def __init__(self, stream: TextIO, level: int):
        super().__init__(level)
        self.stream = stream
        self.setFormatter(ConsoleLogFormatter())

    def emit(self, record: logging.LogRecord) -> None:
        # Raw child output may itself contain a traceback. Keep it in files.
        if not getattr(record, "captured_stream", None):
            _write_text(self.stream, self.format(record))


class RunLogger:
    """One explicit logging session; does not configure the Python root logger."""

    def __init__(self, entrypoint: str, run_dir: Path, handlers: list[logging.Handler],
                 console_stream: TextIO):
        self.entrypoint = entrypoint
        self.run_dir = run_dir
        self.run_id = run_dir.relative_to(self._output_root()).as_posix()
        self.project_log = project_log_path()
        self.run_log = run_log_path(run_dir)
        self._stream = console_stream
        self._lock = RLock()
        self._closed = False
        self._logger = logging.getLogger(f"iris.run.{uuid4().hex}")
        self._logger.setLevel(logging.DEBUG)
        self._logger.propagate = False
        for handler in handlers:
            self._logger.addHandler(handler)

    @staticmethod
    def _output_root() -> Path:
        return project_log_path().parent.parent

    def _record(self, level: int, message: str, args: tuple, *, stage: str,
                details: Mapping[str, Any] | None = None,
                error_report: ErrorReport | None = None,
                captured_stream: str | None = None) -> logging.LogRecord:
        if not isinstance(stage, str) or not stage.strip() or "\n" in stage or "\r" in stage:
            raise ValueError("stage must be a nonempty single-line identifier")
        filename, line, function, _ = self._logger.findCaller(stacklevel=3)
        return self._logger.makeRecord(
            self._logger.name, level, filename, line, message, args, None, function,
            extra={"run_id": self.run_id, "entrypoint": self.entrypoint, "stage": stage,
                   "details": json_value(details or {}), "error_report": error_report,
                   "captured_stream": captured_stream},
        )

    def _emit(self, record: logging.LogRecord) -> None:
        if self._closed:
            raise RuntimeError("This logging session is closed")
        failures = []
        first_error = None
        for handler in self._logger.handlers:
            if record.levelno < handler.level:
                continue
            try:
                handler.handle(record)
            except Exception as error:
                first_error = first_error or error
                failures.append({"destination": str(getattr(handler, "path", "console")),
                                 "type": type(error).__name__, "message": str(error)})
        if failures:
            raise IRISError("LOG_WRITE_FAILED", "Some log destinations could not be written.", stage="logging",
                            details={"failures": failures}) from first_error

    def log(self, level: int, message: str, *args, stage: str = "general",
            details: Mapping[str, Any] | None = None) -> None:
        if type(level) is not int or level < logging.DEBUG:
            raise ValueError("Use a logging level from logging.DEBUG through logging.CRITICAL")
        with self._lock:
            self._emit(self._record(level, message, args, stage=stage, details=details))

    def debug(self, message: str, *args, stage: str = "general", details=None) -> None:
        self.log(logging.DEBUG, message, *args, stage=stage, details=details)

    def info(self, message: str, *args, stage: str = "general", details=None) -> None:
        self.log(logging.INFO, message, *args, stage=stage, details=details)

    def warning(self, message: str, *args, stage: str = "general", details=None) -> None:
        self.log(logging.WARNING, message, *args, stage=stage, details=details)

    def capture_output(self, text: str, *, stage: str, stream: str = "stdout") -> None:
        """Save child-process output to the run log, including raw tracebacks."""
        if stream not in {"stdout", "stderr"}:
            raise ValueError("stream must be stdout or stderr")
        if not text:
            return
        with self._lock:
            record = self._record(logging.DEBUG, text.rstrip("\r\n"), (), stage=stage,
                                  captured_stream=stream)
            self._emit(record)

    def report_error(self, error: BaseException | None = None, *, code: str | None = None,
                     stage: str | None = None, message: str | None = None,
                     details: Mapping[str, Any] | None = None) -> ErrorReport:
        """Report once at the entry point; return the same data for result JSON/UI."""
        with self._lock:
            if self._closed:
                raise RuntimeError("This logging session is closed")
            report = build_error_report(error, run_id=self.run_id, code=code, stage=stage,
                                        message=message, details=details, log_path=self.run_log)
            record = self._record(logging.ERROR, report.message, (), stage=report.stage,
                                  error_report=report)
            try:
                self._emit(record)
            except IRISError as logging_error:
                # Logging failure must not replace the original inference failure.
                report = replace(report, details={**report.details,
                                                  "logging_failure": logging_error.details})
                failure_report = build_error_report(logging_error, run_id=self.run_id,
                                                    log_path=self.project_log)
                _fallback_console(self._stream, failure_report)
            return report

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for handler in tuple(self._logger.handlers):
                self._logger.removeHandler(handler)
                handler.close()

    def __enter__(self) -> RunLogger:
        return self

    def __exit__(self, exc_type, exc_value, tb) -> bool:
        # The owning entry point decides exit status; do not swallow exceptions.
        self.close()
        return False


def _fallback_console(stream: TextIO, report: ErrorReport) -> None:
    try:
        _write_text(stream, format_error(report))
    except (OSError, ValueError):
        if stream is sys.stderr:
            raise
        _write_text(sys.stderr, format_error(report))


def create_logger(entrypoint: str = "IRIS", *, run_dir: str | Path | None = None,
                  console_stream: TextIO | None = None,
                  console_level: int = logging.INFO) -> RunLogger:
    """Create global INFO+ and per-run DEBUG+ logs; imports have no side effects.

    Supply an existing run_dir allocated by iris_paths.create_run_dir() to attach
    to a pipeline/training run. Otherwise a new timestamped run is allocated.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", entrypoint):
        raise ValueError("entrypoint must be a model/program identifier")
    if type(console_level) is not int or console_level < logging.DEBUG:
        raise ValueError("console_level must be a logging level >= logging.DEBUG")
    stream = console_stream if console_stream is not None else sys.stderr
    handlers = []
    session = None
    try:
        # Validate an explicitly supplied run before creating any files.
        if run_dir is not None:
            directory = run_log_path(run_dir).parent
        project_handler = LockedFileHandler(project_log_path(), level=logging.INFO)
        handlers.append(project_handler)
        directory = (iris_paths.create_run_dir(entrypoint) if run_dir is None else directory)
        directory = run_log_path(directory).parent
        handlers.append(LockedFileHandler(run_log_path(directory), level=logging.DEBUG))
        handlers.append(_ConsoleHandler(stream, console_level))
        session = RunLogger(entrypoint, directory, handlers, stream)
        session.info("Logging initialized; run log: %s; project log: %s", session.run_log, session.project_log,
                     stage="logging",
                     details={"project_log": session.project_log, "run_log": session.run_log})
        return session
    except BaseException:
        if session is not None:
            session.close()
        else:
            for handler in handlers:
                handler.close()
        raise


def report_startup_error(error: BaseException, *, code: str | None = None,
                         stage: str = "startup", message: str | None = None,
                         details: Mapping[str, Any] | None = None,
                         console_stream: TextIO | None = None) -> ErrorReport:
    """Record errors before a run exists; retain terminal output if disk is broken."""
    stream = console_stream if console_stream is not None else sys.stderr
    run_id = f"startup-{uuid4().hex}"
    path = None
    try:
        path = project_log_path()
    except (OSError, ValueError):
        pass
    report = build_error_report(error, run_id=run_id, code=code, stage=stage,
                                message=message, details=details, log_path=path)
    handler = None
    try:
        if path is None:
            raise ValueError("Project log location is unavailable")
        handler = LockedFileHandler(path, level=logging.INFO)
        record = logging.LogRecord("iris.startup", logging.ERROR, __file__, 0,
                                   report.message, (), None)
        record.run_id, record.entrypoint, record.stage = run_id, "startup", report.stage
        record.error_report = report
        handler.handle(record)
    except Exception as logging_error:
        report = replace(report, details={**report.details, "logging_failure": str(logging_error)})
    finally:
        if handler is not None:
            handler.close()
    _fallback_console(stream, report)
    return report
