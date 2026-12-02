"""The shipped command-line entry point is exercised in fresh subprocesses."""

from __future__ import annotations

import os
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ENTRY = Path(__file__).resolve().parents[1] / "automorph_cli.py"


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="automorph-cli-test-")
        self.addCleanup(self.temp.cleanup)
        self.working_dir = Path(self.temp.name)

    def cli(self, *arguments: str) -> subprocess.CompletedProcess:
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
        return subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(ENTRY), *arguments],
            cwd=self.working_dir,
            input="",
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=environment,
            timeout=30,
            check=False,
        )

    def test_help_works_from_an_unrelated_working_directory(self) -> None:
        process = self.cli("--help")
        self.assertEqual(process.returncode, 0, process.stderr)
        for option in ("--images", "--source", "--resume", "--rerun", "--ground-truth", "--stop-after"):
            self.assertIn(option, process.stdout)
        self.assertEqual(list(self.working_dir.iterdir()), [])

    def test_stage_listing_does_not_execute_models_or_create_an_experiment(self) -> None:
        process = self.cli("--list-stages")
        self.assertEqual(process.returncode, 0, process.stderr)
        for stage in ("preprocess", "quality", "vessels", "artery_vein", "disc_cup", "features"):
            self.assertIn(stage, process.stdout)
        self.assertEqual(list(self.working_dir.iterdir()), [])

    def test_invalid_stage_fails_before_creating_outputs(self) -> None:
        process = self.cli("--stop-after", "invented-stage")
        self.assertEqual(process.returncode, 2)
        self.assertEqual(list(self.working_dir.iterdir()), [])

    def test_rerun_requires_an_existing_experiment(self) -> None:
        process = self.cli("--rerun", "quality")
        self.assertEqual(process.returncode, 2)
        self.assertIn("--resume", process.stderr)
        self.assertEqual(list(self.working_dir.iterdir()), [])

    def test_missing_resume_directory_is_actionable(self) -> None:
        missing = self.working_dir / "does-not-exist"
        process = self.cli("--resume", str(missing))
        self.assertEqual(process.returncode, 2)
        self.assertIn(str(missing).casefold(), process.stderr.casefold())
        self.assertEqual(list(self.working_dir.iterdir()), [])

    def test_cli_has_no_unattended_yes_bypass(self) -> None:
        process = self.cli("--yes")
        self.assertEqual(process.returncode, 2)
        self.assertIn("--yes", process.stderr)
        self.assertEqual(list(self.working_dir.iterdir()), [])

    def test_invalid_batch_size_creates_no_output_directory(self) -> None:
        output = self.working_dir / "outputs"
        process = self.cli("--batch-size", "0", "--output", str(output))
        self.assertEqual(process.returncode, 2)
        self.assertIn("batch_size", process.stderr)
        self.assertFalse(output.exists())

    def test_invalid_device_creates_no_output_directory(self) -> None:
        output = self.working_dir / "outputs"
        process = self.cli("--device", "invented-device", "--output", str(output))
        self.assertEqual(process.returncode, 2)
        self.assertIn("device", process.stderr)
        self.assertFalse(output.exists())

    def test_outside_output_resume_does_not_mutate_manifest_or_signal_owner(self) -> None:
        stages = ("preprocess", "quality", "vessels", "artery_vein", "disc_cup", "features")
        run_dir = self.working_dir / "locked-run"
        run_dir.mkdir()
        manifest = run_dir / "manifest.json"
        manifest.write_text(json.dumps({
            "schema_version": 2,
            "config": {"source": "unused-source", "run_dir": str(run_dir), "device": "auto", "batch_size": 1, "workers": 0},
            "images": [],
            "stages": {stage: {"status": "pending", "decision": None, "attempts": 0} for stage in stages},
        }), encoding="utf-8")
        before = manifest.read_bytes()
        owner = subprocess.Popen(
            [sys.executable, "-B", "-c", "import sys; sys.stdin.read()"],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            (run_dir / ".run.lock").write_text(json.dumps({"pid": owner.pid}), encoding="utf-8")
            process = self.cli("--resume", str(run_dir), "--device", "cpu")
            self.assertEqual(process.returncode, 2, process.stderr)
            self.assertEqual(manifest.read_bytes(), before)
            self.assertTrue((run_dir / ".run.lock").is_file())
            with self.assertRaises(subprocess.TimeoutExpired):
                owner.wait(timeout=0.25)
        finally:
            if owner.stdin is not None:
                owner.stdin.close()
            try:
                owner.wait(timeout=5)
            except subprocess.TimeoutExpired:
                owner.terminate()
                owner.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
