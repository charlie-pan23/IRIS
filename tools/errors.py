"""Structured IRIS errors shared by terminal, logs and future interfaces."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import json
import math
from pathlib import Path
import re
import traceback
from typing import Any


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def json_value(value: Any) -> Any:
    """Keep diagnostic values serializable, including invalid numeric values."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Enum):
        return json_value(value.value)
    if isinstance(value, Mapping):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return str(value)


def validate_code(code: str) -> str:
    if not isinstance(code, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", code):
        raise ValueError("Error codes must be uppercase identifiers, e.g. CUDA_UNAVAILABLE")
    return code


class IRISError(Exception):
    """A known failure; use ``raise IRISError(...) from cause`` for a cause."""

    def __init__(self, code: str, message: str, *, stage: str = "unknown",
                 details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = validate_code(code)
        self.message = message
        self.stage = stage
        self.details = json_value(details or {})


@dataclass(frozen=True)
class ErrorReport:
    timestamp: str
    run_id: str
    code: str
    stage: str
    message: str
    details: dict[str, Any]
    exception_type: str | None = None
    exception_message: str | None = None
    causes: tuple[dict[str, str], ...] = ()
    traceback: str | None = None
    log_path: str | None = None

    def to_dict(self, *, include_traceback: bool = True) -> dict[str, Any]:
        result = {
            "timestamp": self.timestamp, "run_id": self.run_id,
            "code": self.code, "stage": self.stage, "message": self.message,
            "details": self.details, "exception_type": self.exception_type,
            "exception_message": self.exception_message,
            "causes": list(self.causes), "log_path": self.log_path,
        }
        if include_traceback:
            result["traceback"] = self.traceback
        return json_value(result)


def build_error_report(error: BaseException | None = None, *, run_id: str,
                       code: str | None = None, stage: str | None = None,
                       message: str | None = None,
                       details: Mapping[str, Any] | None = None,
                       log_path: str | Path | None = None) -> ErrorReport:
    """Capture a real exception chain, or a rejection with no invented stack."""
    known = error if isinstance(error, IRISError) else None
    resolved_code = validate_code(code or (known.code if known else "UNEXPECTED_ERROR"))
    resolved_stage = stage or (known.stage if known else "unknown")
    resolved_message = message or (known.message if known else str(error or resolved_code))
    context = dict(known.details if known else {})
    context.update(details or {})
    causes = []
    current = error
    seen = {id(error)}
    while current is not None:
        cause = current.__cause__
        if cause is None and not current.__suppress_context__:
            cause = current.__context__
        if cause is None or id(cause) in seen:
            break
        seen.add(id(cause))
        causes.append({"type": f"{type(cause).__module__}.{type(cause).__qualname__}",
                       "message": str(cause)})
        current = cause
    return ErrorReport(
        timestamp=utc_timestamp(), run_id=run_id, code=resolved_code,
        stage=resolved_stage, message=resolved_message, details=json_value(context),
        exception_type=f"{type(error).__module__}.{type(error).__qualname__}" if error is not None else None,
        exception_message=str(error) if error is not None else None,
        causes=tuple(causes),
        traceback="".join(traceback.format_exception(error)) if error is not None else None,
        log_path=str(log_path) if log_path is not None else None,
    )


def format_error(report: ErrorReport) -> str:
    """Detailed terminal output; full Python traceback belongs in log files."""
    lines = [f"ERROR [{report.code}]", f"Time: {report.timestamp}",
             f"Run ID: {report.run_id}", f"Stage: {report.stage}",
             f"Reason: {report.message}"]
    if report.exception_type:
        lines.append(f"Exception: {report.exception_type}: {report.exception_message}")
    for cause in report.causes:
        lines.append(f"Caused by: {cause['type']}: {cause['message']}")
    if report.details:
        lines.append("Details: " + json.dumps(report.details, ensure_ascii=False, allow_nan=False))
    if report.log_path:
        lines.append(f"Detailed log: {report.log_path}")
    return "\n".join(lines)
