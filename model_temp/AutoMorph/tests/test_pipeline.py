"""Control-flow regression tests; these fixtures do not simulate model accuracy.

Run with ``python -B -m unittest discover -s tests -v``. Set
AUTOMORPH_TEST_SOURCE when the official checkout is in a different location.
Neural inference is replaced only through the pipeline's dependency-injection
interface, so the same state machine used by the command line is exercised.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from PIL import Image, ImageDraw

from automorph_lab.pipeline import Pipeline, STAGES, create_run
try:
    from .project_fixture import populate_weights
except ImportError:
    from project_fixture import populate_weights


SOURCE = Path(os.environ.get("AUTOMORPH_TEST_SOURCE", r"D:\ProgramProject_Hub\Fundus\AutoMorph"))


def image_fixture(path: Path, offset: int = 0) -> None:
    """A deterministic image fixture, never interpreted as medical ground truth."""
    image = Image.new("RGB", (96, 80), "black")
    draw = ImageDraw.Draw(image)
    draw.ellipse((10, 4, 86, 76), fill=(140 + offset, 75, 35))
    draw.line((22, 40, 73, 20), fill=(190, 110, 60), width=3)
    image.save(path)


def answers(*values: str):
    iterator = iter(values)

    def read(_prompt: str = "") -> str:
        try:
            return next(iterator)
        except StopIteration as exc:
            raise EOFError from exc

    return read


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (SOURCE / "M0_Preprocess").is_dir():
            raise unittest.SkipTest("Set AUTOMORPH_TEST_SOURCE to an official AutoMorph checkout")

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="automorph-pipeline-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        root_patch = patch("iris_paths.PROJECT_ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        populate_weights(self.root)
        self.images = self.root / "input"
        self.images.mkdir()
        image_fixture(self.images / "eye.png")
        self.outputs = self.root / "output"
        self.events: list[tuple[str, str]] = []
        self.messages: list[str] = []

    def new_run(self, **kwargs) -> Path:
        return create_run(SOURCE, self.images, self.outputs, **kwargs)

    def runner(self, stage: str, config: dict) -> None:
        self.events.append(("worker", stage))
        # An execution marker helps distinguish repeated execution from review.
        run_dir = Path(config["run_dir"])
        with (run_dir / "fixture-executions.txt").open("a", encoding="utf-8") as stream:
            stream.write(stage + "\n")

    def reporter(self, stage: str, run_dir: Path, source: Path, ground_truth=None) -> dict:
        self.events.append(("report", stage))
        return {
            "status": "ok",
            "message": f"Control-flow fixture reviewed: {stage}; no neural inference performed",
            "counts": {"fixture_images": 1},
            "rows": [],
            "warnings": [],
            "artifacts": {},
        }

    def pipeline(self, run_dir: Path, input_fn=None, runner=None, reporter=None) -> Pipeline:
        return Pipeline(
            run_dir,
            worker_runner=runner or self.runner,
            reporter=reporter or self.reporter,
            input_fn=input_fn or answers(),
            output_fn=self.messages.append,
        )

    def manifest(self, run_dir: Path) -> dict:
        return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    def executed(self) -> list[str]:
        return [stage for kind, stage in self.events if kind == "worker"]

    def test_new_runs_never_reuse_an_existing_run_directory(self) -> None:
        first = self.new_run()
        marker = first / "keep.txt"
        marker.write_text("earlier results", encoding="utf-8")
        second = self.new_run()
        self.assertNotEqual(first, second)
        self.assertEqual(marker.read_text(encoding="utf-8"), "earlier results")

    def test_input_manifest_keeps_original_identity_and_hash(self) -> None:
        original = self.images / "eye.png"
        before = hashlib.sha256(original.read_bytes()).hexdigest()
        run_dir = self.new_run()
        item = self.manifest(run_dir)["images"][0]
        self.assertEqual(item["source_name"], "eye.png")
        self.assertEqual(item["staged_name"], "eye.png")
        self.assertEqual(item["sha256"], before)
        self.assertEqual(hashlib.sha256(original.read_bytes()).hexdigest(), before)
        self.assertTrue((run_dir / "images" / "eye.png").is_file())

    def test_duplicate_case_insensitive_stems_are_rejected(self) -> None:
        image_fixture(self.images / "EYE.jpg")
        with self.assertRaises(ValueError):
            self.new_run()

    def test_multidot_and_unicode_names_get_distinct_safe_ids(self) -> None:
        image_fixture(self.images / "patient.left.01.png", 5)
        image_fixture(self.images / "样例.png", 10)
        run_dir = self.new_run()
        items = self.manifest(run_dir)["images"]
        staged = [item["staged_name"] for item in items]
        self.assertEqual(len(staged), len(set(name.casefold() for name in staged)))
        for name in staged:
            self.assertTrue(name.isascii())
            self.assertEqual(name.count("."), 1)
            self.assertTrue(name.endswith(".png"))
            self.assertTrue((run_dir / "images" / name).is_file())

    def test_resolution_must_be_finite_and_positive(self) -> None:
        for invalid in ("0", "-1", "nan", "inf", "not-a-number"):
            with self.subTest(value=invalid):
                resolution = self.root / "invalid_resolution.csv"
                with resolution.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(("fundus", "res"))
                    writer.writerow(("eye.png", invalid))
                with self.assertRaises(ValueError):
                    self.new_run(resolution_csv=resolution)

    def test_missing_resolution_row_does_not_silently_drop_an_image(self) -> None:
        resolution = self.root / "missing_resolution.csv"
        resolution.write_text("fundus,res\nother.png,0.01\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.new_run(resolution_csv=resolution)

    def test_eof_pauses_after_first_report(self) -> None:
        run_dir = self.new_run()
        code = self.pipeline(run_dir).run()
        self.assertEqual(code, 0)
        self.assertEqual(self.events, [("worker", "preprocess"), ("report", "preprocess")])
        stage = self.manifest(run_dir)["stages"]["preprocess"]
        self.assertEqual(stage["status"], "completed")
        self.assertNotEqual(stage.get("decision"), "continue")
        self.assertEqual(self.manifest(run_dir)["stages"]["quality"]["status"], "pending")

    def test_empty_answer_pauses_instead_of_autocontinuing(self) -> None:
        run_dir = self.new_run()
        self.assertEqual(self.pipeline(run_dir, answers("")).run(), 0)
        self.assertEqual(self.executed(), ["preprocess"])

    def test_review_is_displayed_before_requesting_next_stage(self) -> None:
        run_dir = self.new_run()

        def stop(_prompt: str = "") -> str:
            self.assertEqual(self.events[-1], ("report", "preprocess"))
            self.assertTrue(any("preprocess" in str(message) for message in self.messages))
            return "q"

        self.assertEqual(self.pipeline(run_dir, stop).run(), 0)
        self.assertEqual(self.executed(), ["preprocess"])

    def test_resume_does_not_repeat_completed_inference(self) -> None:
        run_dir = self.new_run()
        self.pipeline(run_dir, answers("q")).run()
        self.pipeline(run_dir, answers()).run()
        self.assertEqual(self.executed(), ["preprocess"])
        self.pipeline(run_dir, answers("c")).run(stop_after="quality")
        self.assertEqual(self.executed(), ["preprocess", "quality"])

    def test_stop_after_never_executes_a_later_stage(self) -> None:
        run_dir = self.new_run()
        self.assertEqual(self.pipeline(run_dir, answers("c")).run(stop_after="quality"), 0)
        self.assertEqual(self.executed(), ["preprocess", "quality"])

    def test_all_stages_run_in_dependency_order_with_explicit_continue(self) -> None:
        run_dir = self.new_run()
        self.assertEqual(self.pipeline(run_dir, answers(*(["c"] * len(STAGES)))).run(), 0)
        self.assertEqual(self.executed(), list(STAGES))
        for stage in STAGES:
            self.assertEqual(self.manifest(run_dir)["stages"][stage]["status"], "completed")

    def test_worker_failure_never_calls_reporter_or_next_stage(self) -> None:
        run_dir = self.new_run()

        def fail(stage: str, config: dict) -> None:
            self.events.append(("worker", stage))
            raise RuntimeError("fixture subprocess failure")

        self.assertNotEqual(self.pipeline(run_dir, answers("c"), runner=fail).run(), 0)
        self.assertEqual(self.events, [("worker", "preprocess")])
        manifest = self.manifest(run_dir)
        self.assertEqual(manifest["stages"]["preprocess"]["status"], "failed")
        self.assertEqual(manifest["stages"]["quality"]["status"], "pending")

    def test_missing_or_invalid_outputs_cannot_be_marked_successful(self) -> None:
        run_dir = self.new_run()

        def fail_report(stage, run_dir, source, ground_truth=None):
            self.events.append(("report", stage))
            raise FileNotFoundError("fixture expected output is missing")

        self.assertNotEqual(self.pipeline(run_dir, answers("c"), reporter=fail_report).run(), 0)
        self.assertEqual(self.executed(), ["preprocess"])
        self.assertEqual(self.manifest(run_dir)["stages"]["preprocess"]["status"], "failed")

    def test_blocked_quality_report_prevents_segmentation(self) -> None:
        run_dir = self.new_run()

        def blocked_report(stage, run_dir, source, ground_truth=None):
            report = self.reporter(stage, run_dir, source, ground_truth)
            if stage == "quality":
                report["status"] = "blocked"
                report["message"] = "No images passed quality assessment"
            return report

        self.assertNotEqual(self.pipeline(run_dir, answers("c", "c"), reporter=blocked_report).run(), 0)
        self.assertEqual(self.executed(), ["preprocess", "quality"])
        self.assertEqual(self.manifest(run_dir)["stages"]["quality"]["status"], "blocked")

    def test_rerun_is_explicit_and_does_not_delete_sibling_files(self) -> None:
        run_dir = self.new_run()
        unrelated = self.root / "unrelated.txt"
        unrelated.write_text("keep", encoding="utf-8")
        self.assertEqual(self.pipeline(run_dir, answers("r", "q")).run(), 0)
        self.assertEqual(self.executed(), ["preprocess", "preprocess"])
        self.assertEqual(unrelated.read_text(encoding="utf-8"), "keep")
        self.assertEqual(self.manifest(run_dir)["stages"]["preprocess"]["attempts"], 2)

    def test_reset_archives_downstream_outputs_and_preserves_prerequisites(self) -> None:
        run_dir = self.new_run()
        pipeline = self.pipeline(run_dir, answers(*(["c"] * len(STAGES))))
        self.assertEqual(pipeline.run(), 0)
        prerequisite = run_dir / "Results" / "M0" / "crop_info.csv"
        stale_outputs = [
            run_dir / "Results" / "M1" / "results_ensemble.csv",
            run_dir / "Results" / "M2" / "binary_vessel" / "old.png",
            run_dir / "Results" / "M3" / "Macular_Features.csv",
            run_dir / "review" / "features" / "summary.json",
        ]
        prerequisite.parent.mkdir(parents=True, exist_ok=True)
        prerequisite.write_text("preprocessing prerequisite", encoding="utf-8")
        for output in stale_outputs:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text("stale result", encoding="utf-8")
        pipeline.reset_from("quality")
        self.assertEqual(prerequisite.read_text(encoding="utf-8"), "preprocessing prerequisite")
        for output in stale_outputs:
            self.assertFalse(output.exists())
            archives = list((run_dir / "history").glob("*/" + output.relative_to(run_dir).as_posix()))
            self.assertEqual(len(archives), 1)
            self.assertEqual(archives[0].read_text(encoding="utf-8"), "stale result")
        manifest = self.manifest(run_dir)
        self.assertEqual(manifest["stages"]["preprocess"]["status"], "completed")
        for stage in STAGES[1:]:
            self.assertEqual(manifest["stages"][stage]["status"], "pending")
            self.assertIsNone(manifest["stages"][stage]["decision"])

    def test_modified_staged_input_is_rejected_before_model_execution(self) -> None:
        run_dir = self.new_run()
        image_fixture(run_dir / "images" / "eye.png", 20)
        with self.assertRaisesRegex(ValueError, "输入|modified|changed"):
            self.pipeline(run_dir).run()
        self.assertEqual(self.executed(), [])

    def test_live_run_lock_does_not_signal_or_terminate_the_owner(self) -> None:
        run_dir = self.new_run()
        owner = subprocess.Popen(
            [sys.executable, "-B", "-c", "import sys; sys.stdin.read()"],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        def finish_owner() -> None:
            if owner.stdin is not None:
                owner.stdin.close()
            try:
                owner.wait(timeout=5)
            except subprocess.TimeoutExpired:
                owner.terminate()
                owner.wait(timeout=5)

        self.addCleanup(finish_owner)
        (run_dir / ".run.lock").write_text(json.dumps({"pid": owner.pid}), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.pipeline(run_dir).run()
        # os.kill(pid, 0) can terminate processes on Windows; a lock check must not.
        with self.assertRaises(subprocess.TimeoutExpired):
            owner.wait(timeout=0.25)
        self.assertEqual(self.executed(), [])

    def test_feature_rerun_preserves_disc_stage_prerequisite_csvs(self) -> None:
        run_dir = self.new_run()
        pipeline = self.pipeline(run_dir)
        seeds = []
        for centered in ("Disc_centred", "Macular_centred"):
            seed = run_dir / "Results" / "M3" / centered / "Disc_cup_results.csv"
            seed.parent.mkdir(parents=True, exist_ok=True)
            seed.write_text("Name,Disc_width\neye.png,100\n", encoding="utf-8")
            seeds.append(seed)
        stale = run_dir / "Results" / "M3" / "Macular_Features.csv"
        stale.write_text("old feature result", encoding="utf-8")
        pipeline.reset_from("features")
        self.assertFalse(stale.exists())
        for seed in seeds:
            self.assertEqual(seed.read_text(encoding="utf-8"), "Name,Disc_width\neye.png,100\n")

    def test_disc_rerun_preserves_segmentations_but_invalidates_regions(self) -> None:
        run_dir = self.new_run()
        pipeline = self.pipeline(run_dir)
        keep = [
            run_dir / "Results" / "M2" / "binary_vessel" / "binary_process" / "eye.png",
            run_dir / "Results" / "M2" / "artery_vein" / "resized" / "eye.png",
        ]
        derived = [
            run_dir / "Results" / "M2" / "binary_vessel" / "disc_centred_binary_process" / "eye.png",
            run_dir / "Results" / "M2" / "artery_vein" / "macular_centred_artery_process" / "eye.png",
            run_dir / "Results" / "M2" / "optic_disc_cup" / "resized" / "eye.png",
        ]
        for output in keep + derived:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text("stage output", encoding="utf-8")
        pipeline.reset_from("disc_cup")
        for output in keep:
            self.assertEqual(output.read_text(encoding="utf-8"), "stage output")
        for output in derived:
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
