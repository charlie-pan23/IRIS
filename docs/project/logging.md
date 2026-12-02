# Shared Logging and Structured Errors (`tools/`)

Python 3.12 package depending only on the standard library and root `iris_paths.py`. It does not load models or import archived or training source. Importing `tools` creates no directories, opens no files and does not configure Python's root logger.

## File responsibilities

| File | Responsibility |
|---|---|
| `tools/log_output.py` | Public API (`create_logger`, `RunLogger`, `report_startup_error`), terminal formatting and run sessions |
| `tools/log_save.py` | Project/run log persistence, UTF-8 append writes, OS process locks and path checks |
| `tools/errors.py` | `IRISError`, structured `ErrorReport`, exception chains and terminal/JSON formatting |
| `tools/__main__.py` | Standalone logging demonstration without fundus analysis |

## Log locations

```text
output/
    logs/
        iris.log                        Project log: INFO, WARNING and ERROR
        iris.log.lock                   Cross-process writer lock
    <UTC timestamp>_<entrypoint>/
        run.log                         Complete run log: DEBUG and above + child output
        run.log.lock
```

Every record includes a UTC timestamp, level, run ID, entrypoint and stage. Logs are append-only and protected by OS file locks so concurrent writers do not interleave multiline records.

Create one session at the entry point and pass it to internal modules (or attach to an existing run allocated under `output/` via `run_dir=`).

## Minimal integration

```python
from tools import IRISError, create_logger, report_startup_error


def main():
    try:
        log = create_logger("IRIS")
    except Exception as error:
        report_startup_error(error, code="LOG_SETUP_FAILED",
                             message="The run log could not be initialized.")
        return 1

    with log:
        try:
            log.info("Starting quality screening", stage="quality")
            # Run analysis stages here, passing `log`.
            log.info("Analysis completed", stage="complete")
            return 0
        except IRISError as error:
            report = log.report_error(error)
            return 1
        except Exception as error:
            log.report_error(error, code="INFERENCE_FAILED", stage="analysis",
                             message="An exception occurred during analysis.")
            return 1
```

Internal modules raise `IRISError` (using `raise IRISError(...) from cause` to preserve exception chains); only the owning entry point calls `report_error()` once and sets a nonzero exit status.

## Errors, rejections and child output

- **Terminal vs file detail:** `log.report_error()` prints structured error fields (code, timestamp, run ID, stage, summary, exception type/message, chained causes, details and log path) without raw tracebacks; full Python tracebacks are saved to the log files. `ErrorReport.to_dict(include_traceback=False)` provides the same structured object for `result.json` or a future GUI.
- **Expected rejections:** Quality rejection records its decision evidence directly without fabricating a Python exception:
  ```python
  report = log.report_error(code="QUALITY_REJECTED", stage="quality",
                            message="Image quality was rejected; downstream analysis has stopped.",
                            details={"predicted_quality": "bad", "bad_score": 0.4})
  ```
- **Warnings:** Use `log.warning()` for supplementary measurements unavailable after normal computation.
- **Subprocess output:** Pass child stdout/stderr lines to `log.capture_output(line, stage="automorph.vessels", stream="stderr")`. Raw output goes only to `run.log`; nonzero child exits are reported via `report_error()`.
- **Logging resilience:** If one log destination fails, other destinations are still attempted. Failures during error reporting are attached under `logging_failure` without masking the primary error. Use `report_startup_error()` before a run directory exists.

## Demonstration

```powershell
python -B -X utf8 -m tools
python -B -X utf8 -m tools --demo-error
```

`--demo-error` logs a clearly labelled simulated error under a `LoggingDemo` run without requiring CUDA or models. See [../testing/testing.md](../testing/testing.md) for the logging contract test command.
