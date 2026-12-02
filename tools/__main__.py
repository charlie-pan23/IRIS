"""Run a clearly labelled logging demonstration, without loading any models."""

import argparse

from . import IRISError, create_logger, report_startup_error


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="IRIS logging demonstration; no fundus analysis is performed.")
    parser.add_argument("--demo-error", action="store_true", help="Also record an explicitly labelled simulated error")
    args = parser.parse_args(argv)
    try:
        log = create_logger("LoggingDemo")
    except Exception as error:
        report_startup_error(error, code="LOG_SETUP_FAILED", message="The logging demonstration could not be initialized.")
        return 1
    with log:
        log.info("Logging demonstration started; no fundus analysis is performed.", stage="demo")
        log.debug("Detailed diagnostics are written only to the run log.", stage="demo")
        log.capture_output("Example child-process output (no model was started)", stage="demo.child")
        if args.demo_error:
            try:
                try:
                    raise ValueError("Simulated underlying exception for logging verification only")
                except ValueError as cause:
                    raise IRISError("DEMO_ERROR", "This is a simulated error for the logging demonstration.",
                                    stage="demo", details={"simulation": True}) from cause
            except IRISError as error:
                log.report_error(error)
        log.info("Logging demonstration completed.", stage="demo",
                 details={"run_log": log.run_log, "project_log": log.project_log})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
