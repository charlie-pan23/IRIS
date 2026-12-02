"""Logging contracts tested in temporary projects; no models or archive reads."""

from concurrent.futures import ThreadPoolExecutor
import io
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import iris_paths
from tools import IRISError, create_logger, format_error, report_startup_error
from tools.errors import build_error_report
from tools.log_save import LockedFileHandler


SOURCE_ROOT = Path(__file__).resolve().parents[1]


class LoggingContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="iris_logging_test_")
        self.addCleanup(self.temporary.cleanup)
        self.project = Path(self.temporary.name) / "IRIS"
        self.project.mkdir()
        self.root_patch = patch.object(iris_paths, "PROJECT_ROOT", self.project)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        self.console = io.StringIO()

    def open_log(self, **kwargs):
        log = create_logger(console_stream=self.console, **kwargs)
        self.addCleanup(log.close)
        return log

    def isolated_project(self):
        shutil.copytree(SOURCE_ROOT / "tools", self.project / "tools",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copy2(SOURCE_ROOT / "iris_paths.py", self.project / "iris_paths.py")
        return self.project

    def test_two_sinks_levels_context_and_unicode(self):
        log = self.open_log()
        log.debug("Encoder diagnostics", stage="dr", details={"precision": "fp32"})
        log.info("Starting vessel analysis %s", "left eye (oeil gauche: œ)", stage="automorph.vessels")
        log.warning("Supplementary measurements are unavailable", stage="automorph.disc_cup")
        run = log.run_log.read_text(encoding="utf-8")
        project = log.project_log.read_text(encoding="utf-8")
        self.assertIn("Encoder diagnostics", run)
        self.assertNotIn("Encoder diagnostics", project)
        self.assertNotIn("Encoder diagnostics", self.console.getvalue())
        for output in (run, project, self.console.getvalue()):
            self.assertIn("Starting vessel analysis left eye (oeil gauche: œ)", output)
            self.assertIn(log.run_id, output)
            self.assertIn("stage=automorph.vessels", output)
            self.assertRegex(output, r"\d{4}-\d\d-\d\dT.*\+00:00")

    def test_exception_chain_full_in_files_not_console(self):
        log = self.open_log()
        try:
            try:
                raise FileNotFoundError("Missing weights: rétina.pth")
            except FileNotFoundError as cause:
                raise IRISError("MODEL_WEIGHTS_MISSING", "Quality model weights are missing.", stage="quality",
                                details={"path": Path("weights/rétina.pth")}) from cause
        except IRISError as error:
            report = log.report_error(error)
        terminal = self.console.getvalue()
        self.assertIn("ERROR [MODEL_WEIGHTS_MISSING]", terminal)
        self.assertIn("Caused by: builtins.FileNotFoundError", terminal)
        self.assertIn("Missing weights: rétina.pth", terminal)
        self.assertIn(str(log.run_log), terminal)
        self.assertNotIn("Traceback (most recent call last)", terminal)
        for path in (log.run_log, log.project_log):
            text = path.read_text(encoding="utf-8")
            self.assertIn("Traceback (most recent call last)", text)
            self.assertIn("direct cause", text)
            self.assertEqual(text.count('"code": "MODEL_WEIGHTS_MISSING"'), 1)
        self.assertEqual(report.code, "MODEL_WEIGHTS_MISSING")
        self.assertEqual(report.causes[0]["type"], "builtins.FileNotFoundError")
        json.dumps(report.to_dict(), ensure_ascii=False, allow_nan=False)

    def test_quality_rejection_has_no_fabricated_exception(self):
        log = self.open_log()
        report = log.report_error(code="QUALITY_REJECTED", stage="quality",
                                  message="Image quality was rejected.", details={"bad_score": 0.4})
        self.assertIsNone(report.traceback)
        self.assertIsNone(report.exception_type)
        self.assertNotIn("Traceback", log.run_log.read_text(encoding="utf-8"))
        self.assertIn('"bad_score": 0.4', log.project_log.read_text(encoding="utf-8"))

    def test_invalid_numeric_diagnostics_remain_visible_and_json_valid(self):
        error = IRISError("RESULT_INVALID", "Invalid measurements", details={"fd": float("nan"),
                          "density": float("inf"), "path": Path("résumé.png")})
        report = build_error_report(error, run_id="test")
        value = json.loads(json.dumps(report.to_dict(), allow_nan=False, ensure_ascii=False))
        self.assertEqual(value["details"]["fd"], "nan")
        self.assertEqual(value["details"]["density"], "inf")
        self.assertIn("résumé.png", format_error(report))

    def test_subprocess_output_remains_file_only_even_with_debug_console(self):
        log = self.open_log(console_level=logging.DEBUG)
        text = "Traceback (most recent call last):\n  child.py\nValueError: Child-process exception"
        log.capture_output(text, stage="automorph.vessels", stream="stderr")
        self.assertIn(text, log.run_log.read_text(encoding="utf-8"))
        self.assertIn("[stderr]", log.run_log.read_text(encoding="utf-8"))
        self.assertNotIn("child.py", self.console.getvalue())
        self.assertNotIn("child.py", log.project_log.read_text(encoding="utf-8"))

    def test_existing_run_is_appended_not_truncated(self):
        directory = iris_paths.create_run_dir("IRIS")
        first = self.open_log(run_dir=directory)
        first.info("FIRST_EVENT", stage="dr")
        first.close()
        second = self.open_log(run_dir=directory)
        second.info("SECOND_EVENT", stage="quality")
        text = second.run_log.read_text(encoding="utf-8")
        self.assertEqual(text.count("FIRST_EVENT"), 1)
        self.assertEqual(text.count("SECOND_EVENT"), 1)

    def test_sessions_do_not_duplicate_or_mix_private_logs(self):
        root_handlers = list(logging.getLogger().handlers)
        first, second = self.open_log(), self.open_log()
        first.info("ONLY_FIRST", stage="dr")
        second.info("ONLY_SECOND", stage="dr")
        self.assertNotIn("ONLY_SECOND", first.run_log.read_text(encoding="utf-8"))
        self.assertNotIn("ONLY_FIRST", second.run_log.read_text(encoding="utf-8"))
        total = first.project_log.read_text(encoding="utf-8")
        self.assertEqual(total.count("ONLY_FIRST"), 1)
        self.assertEqual(total.count("ONLY_SECOND"), 1)
        self.assertEqual(logging.getLogger().handlers, root_handlers)

    def test_threads_preserve_all_events(self):
        log = self.open_log(console_level=logging.ERROR)
        def write(worker):
            for number in range(30):
                log.info("THREAD:%d:%d", worker, number, stage="test")
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(write, range(4)))
        for file in (log.project_log, log.run_log):
            tokens = re.findall(r"THREAD:(\d+):(\d+)", file.read_text(encoding="utf-8"))
            self.assertEqual(len(tokens), 120)
            self.assertEqual(len(set(tokens)), 120)

    def test_multiple_processes_append_complete_records(self):
        self.isolated_project()
        code = '''import io, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import iris_paths
iris_paths.PROJECT_ROOT = Path(sys.argv[1])
from tools import create_logger
with create_logger("Worker" + sys.argv[2], console_stream=io.StringIO()) as log:
    for number in range(40):
        token = sys.argv[2] + ":" + str(number)
        log.info("BEGIN:%s\\nDATA:%s:rétina\\nEND:%s", token, token, token, stage="test")
'''
        processes = [subprocess.Popen([sys.executable, "-B", "-X", "utf8", "-c", code,
                                      str(self.project), str(worker)], cwd=self.temporary.name,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
                     for worker in range(4)]
        outputs = []
        try:
            for process in processes:
                outputs.append(process.communicate(timeout=30))
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                for stream in (process.stdout, process.stderr):
                    if stream is not None:
                        stream.close()
        for process, (stdout, stderr) in zip(processes, outputs):
            self.assertEqual(process.returncode, 0, stdout + stderr)
        total = (self.project / "output/logs/iris.log").read_text(encoding="utf-8")
        records = re.findall(r"BEGIN:(\d+:\d+)\nDATA:\1:rétina\nEND:\1", total)
        self.assertEqual(len(records), 160)
        self.assertEqual(len(set(records)), 160)

    def test_paths_resolve_from_project_not_cwd(self):
        previous = Path.cwd()
        outside = Path(self.temporary.name) / "unrelated"
        outside.mkdir()
        try:
            os.chdir(outside)
            directory = iris_paths.create_run_dir("DR_Sort")
            log = self.open_log(run_dir=directory.relative_to(self.project))
            log.info("FROM_OTHER_CWD", stage="test")
        finally:
            os.chdir(previous)
        self.assertTrue(log.run_log.is_relative_to(self.project / "output"))
        self.assertFalse((outside / "output").exists())

    def test_rejects_outside_and_reserved_run_directories(self):
        (self.project / "output/logs").mkdir(parents=True)
        outside = Path(self.temporary.name) / "outside"
        outside.mkdir()
        for path in (outside, self.project / "output", self.project / "output/logs"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.open_log(run_dir=path)
        self.assertFalse((outside / "run.log").exists())
        self.assertFalse((self.project / "output/logs/iris.log").exists())

    def test_supplied_run_must_exist(self):
        with self.assertRaises(FileNotFoundError):
            self.open_log(run_dir="output/nonexistent")
        self.assertFalse((self.project / "output/nonexistent").exists())

    @unittest.skipUnless(os.name == "nt", "Windows extended paths")
    def test_extended_windows_prefix_is_an_equivalent_run_path(self):
        directory = iris_paths.create_run_dir("IRIS")
        log = self.open_log(run_dir=Path("\\\\?\\" + str(directory)))
        log.info("EXTENDED_PATH_EVENT", stage="test")
        self.assertEqual(log.run_dir, directory)
        self.assertIn("EXTENDED_PATH_EVENT", log.run_log.read_text(encoding="utf-8"))

    def test_partial_disk_failure_is_visible_and_keeps_other_destinations(self):
        log = self.open_log()
        original = LockedFileHandler.emit
        def fail_run(handler, record):
            if handler.path == log.run_log:
                raise OSError("Simulated disk write failure")
            return original(handler, record)
        with patch.object(LockedFileHandler, "emit", fail_run):
            with self.assertRaises(IRISError) as failure:
                log.info("SURVIVING_EVENT", stage="dr")
            self.assertEqual(failure.exception.code, "LOG_WRITE_FAILED")
            try:
                raise ValueError("Original model exception")
            except ValueError as error:
                report = log.report_error(error, code="INFERENCE_FAILED", stage="dr")
        self.assertIn("SURVIVING_EVENT", log.project_log.read_text(encoding="utf-8"))
        self.assertIn("Original model exception", log.project_log.read_text(encoding="utf-8"))
        self.assertEqual(report.code, "INFERENCE_FAILED")
        self.assertIn("logging_failure", report.details)
        self.assertIn("LOG_WRITE_FAILED", self.console.getvalue())

    def test_startup_error_is_recorded_without_a_run(self):
        try:
            raise FileNotFoundError("The configuration file does not exist")
        except FileNotFoundError as error:
            report = report_startup_error(error, code="CONFIG_MISSING", console_stream=self.console)
        text = (self.project / "output/logs/iris.log").read_text(encoding="utf-8")
        self.assertIn("CONFIG_MISSING", text)
        self.assertIn("Traceback", text)
        self.assertNotIn("Traceback", self.console.getvalue())
        self.assertEqual(report.stage, "startup")
        self.assertEqual([p.name for p in (self.project / "output").iterdir()], ["logs"])

    def test_startup_retains_original_error_when_no_log_can_be_written(self):
        (self.project / "output").mkdir()
        (self.project / "output/logs").write_text("Block creation of the log directory", encoding="utf-8")
        with self.assertRaises(OSError) as failure:
            create_logger(console_stream=self.console)
        report = report_startup_error(failure.exception, code="LOG_SETUP_FAILED",
                                      console_stream=self.console)
        self.assertEqual(report.code, "LOG_SETUP_FAILED")
        self.assertIn("logging_failure", report.details)
        self.assertIn("ERROR [LOG_SETUP_FAILED]", self.console.getvalue())
        self.assertNotIn("Traceback", self.console.getvalue())

    def test_close_is_idempotent_and_rejects_late_events(self):
        log = self.open_log()
        log.close()
        log.close()
        with self.assertRaises(RuntimeError):
            log.info("TOO_LATE")

    def test_isolated_copy_imports_without_archive_models_or_other_projects(self):
        self.isolated_project()
        code = '''import io, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
def guard(event, args):
    if event == "import" and str(args[0]).split(".")[0] in {"model_temp", "train", "torch"}:
        raise RuntimeError("Forbidden dependency: " + str(args[0]))
    if event == "open" and isinstance(args[0], (str, bytes)):
        value = str(args[0]).lower().replace("\\\\", "/")
        if "programproject_hub" in value:
            raise RuntimeError("External project read: " + value)
sys.addaudithook(guard)
import iris_paths
iris_paths.PROJECT_ROOT = Path(sys.argv[1])
root_handlers = __import__("logging").getLogger().handlers[:]
from tools import create_logger
assert not (Path(sys.argv[1]) / "output").exists(), "Import wrote output"
with create_logger(console_stream=io.StringIO()) as log:
    log.info("ISOLATED_SUCCESS", stage="test")
assert __import__("logging").getLogger().handlers == root_handlers
'''
        result = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code, str(self.project)],
                                cwd=self.temporary.name, capture_output=True, text=True,
                                encoding="utf-8", timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ISOLATED_SUCCESS", (self.project / "output/logs/iris.log").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
