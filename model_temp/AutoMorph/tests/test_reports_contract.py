"""Reporting tests use explicit synthetic masks, not claimed clinical results."""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from automorph_lab.reports import evaluate_vessel_references, inspect_stage


SOURCE = Path(os.environ.get("AUTOMORPH_TEST_SOURCE", r"D:\ProgramProject_Hub\Fundus\AutoMorph"))


class ReportContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="automorph-review-test-")
        self.addCleanup(self.temp.cleanup)
        self.run_dir = Path(self.temp.name)
        self.results = self.run_dir / "Results"
        image = Image.new("RGB", (96, 80), "black")
        draw = ImageDraw.Draw(image)
        draw.ellipse((10, 4, 86, 76), fill=(160, 80, 40))
        draw.line((20, 40, 75, 22), fill=(220, 140, 60), width=3)
        self.original = image
        self.save_image(self.run_dir / "images" / "eye.png", image)
        self.save_image(self.results / "M0" / "images" / "eye.png", image)
        (self.run_dir / "resolution_information.csv").write_text("fundus,res\neye.png,1\n", encoding="utf-8")
        pd.DataFrame({"Name": ["eye.png"]}).to_csv(self.results / "M0" / "crop_info.csv", index=False)

    def save_image(self, path: Path, image: Image.Image) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)

    def save_mask(self, path: Path, mask: np.ndarray) -> None:
        self.save_image(path, Image.fromarray(mask.astype(np.uint8)))

    def approve(self, name: str = "eye.png") -> None:
        self.save_image(self.results / "M1" / "Good_quality" / name, self.original)

    def vessel_output(self, mask: np.ndarray, name: str = "eye.png") -> None:
        self.approve(name)
        self.save_mask(self.results / "M2" / "binary_vessel" / "binary_process" / name, mask)

    def test_missing_required_csv_is_an_actionable_failure(self) -> None:
        (self.results / "M0" / "crop_info.csv").unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            inspect_stage("preprocess", self.run_dir, SOURCE)

    def test_preprocessing_saves_review_artifacts_and_real_coverage(self) -> None:
        report = inspect_stage("preprocess", self.run_dir, SOURCE)
        self.assertEqual(report["counts"]["input_images"], 1)
        self.assertEqual(report["counts"]["processed_images"], 1)
        self.assertEqual(report["counts"]["missing_images"], 0)
        for key in ("html", "json", "preview", "data_csv"):
            self.assertTrue(Path(report["artifacts"][key]).is_file())
        summary = json.loads(Path(report["artifacts"]["json"]).read_text(encoding="utf-8"))
        self.assertEqual(summary["stage"], "preprocess")
        self.assertTrue(any("uncalibrated" in item for item in summary["warnings"]))

    def test_silently_dropped_preprocessing_image_blocks_continuation(self) -> None:
        self.save_image(self.run_dir / "images" / "missing.png", self.original)
        report = inspect_stage("preprocess", self.run_dir, SOURCE)
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["counts"]["missing_images"], 1)

    def test_unrelated_preprocessing_output_cannot_count_as_current_data(self) -> None:
        self.save_image(self.results / "M0" / "images" / "stale.png", self.original)
        report = inspect_stage("preprocess", self.run_dir, SOURCE)
        self.assertEqual(report["status"], "blocked")

    def test_empty_vessel_mask_has_zero_density_and_unavailable_fd(self) -> None:
        self.vessel_output(np.zeros((64, 64), dtype=np.uint8))
        report = inspect_stage("vessels", self.run_dir, SOURCE)
        self.assertEqual(report["status"], "warning")
        self.assertEqual(report["counts"]["empty_masks"], 1)
        self.assertEqual(report["rows"][0]["density_whole_array"], 0)
        self.assertIsNone(report["rows"][0]["fractal_dimension"])
        serialized = Path(report["artifacts"]["json"]).read_text(encoding="utf-8")
        self.assertNotIn("NaN", serialized)
        self.assertNotIn("Infinity", serialized)

    def test_255_encoded_mask_is_counted_as_binary_foreground(self) -> None:
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[10:20, 20:30] = 255
        self.vessel_output(mask)
        report = inspect_stage("vessels", self.run_dir, SOURCE)
        row = report["rows"][0]
        self.assertEqual(row["vessel_pixels"], 100)
        self.assertAlmostEqual(row["density_whole_array"], 100 / (64 * 64))
        self.assertNotIn("reference_metrics", report)
        self.assertNotIn("reference_summary", report)
        self.assertTrue(any("Dice and IoU are unavailable" in warning for warning in report["warnings"]))

    def test_missing_mask_cannot_be_counted_as_a_success(self) -> None:
        self.vessel_output(np.eye(64, dtype=np.uint8) * 255)
        self.approve("missing.png")
        report = inspect_stage("vessels", self.run_dir, SOURCE)
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["counts"]["eligible_images"], 2)
        self.assertEqual(report["counts"]["output_images"], 1)
        self.assertEqual(report["counts"]["missing_images"], 1)

    def test_all_quality_rejections_are_reported_as_blocked(self) -> None:
        rejected = self.results / "M1" / "Bad_quality" / "eye.png"
        self.save_image(rejected, self.original)
        pd.DataFrame({
            "Name": [str(self.results / "M0" / "images" / "eye.png")],
            "Prediction": [2], "softmax_good": [0.01],
            "softmax_usable": [0.04], "softmax_bad": [0.95],
        }).to_csv(self.results / "M1" / "results_ensemble.csv", index=False)
        report = inspect_stage("quality", self.run_dir, SOURCE)
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["counts"]["accepted_images"], 0)
        self.assertEqual(report["counts"]["rejected_images"], 1)

    def test_quality_folder_overlap_is_rejected(self) -> None:
        self.approve()
        self.save_image(self.results / "M1" / "Bad_quality" / "eye.png", self.original)
        pd.DataFrame({
            "Name": [str(self.results / "M0" / "images" / "eye.png")],
            "Prediction": [0], "softmax_good": [0.9],
            "softmax_usable": [0.08], "softmax_bad": [0.02],
        }).to_csv(self.results / "M1" / "results_ensemble.csv", index=False)
        report = inspect_stage("quality", self.run_dir, SOURCE)
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["counts"]["overlapping_dispositions"], 1)

    def test_unrelated_quality_image_cannot_replace_an_expected_disposition(self) -> None:
        self.approve("stale.png")
        pd.DataFrame({
            "Name": [str(self.results / "M0" / "images" / "eye.png")],
            "Prediction": [0], "softmax_good": [0.9],
            "softmax_usable": [0.08], "softmax_bad": [0.02],
        }).to_csv(self.results / "M1" / "results_ensemble.csv", index=False)
        report = inspect_stage("quality", self.run_dir, SOURCE)
        self.assertEqual(report["status"], "blocked")

    def test_extra_segmentation_mask_is_reported_as_stale_data(self) -> None:
        self.vessel_output(np.eye(64, dtype=np.uint8) * 255)
        self.save_mask(self.results / "M2" / "binary_vessel" / "binary_process" / "stale.png", np.eye(64, dtype=np.uint8) * 255)
        report = inspect_stage("vessels", self.run_dir, SOURCE)
        self.assertEqual(report["status"], "blocked")

    def reference_fixture(self) -> tuple[Path, object, np.ndarray]:
        prep_file = SOURCE / "M0_Preprocess" / "fundus_prep.py"
        if not prep_file.is_file():
            self.skipTest("Set AUTOMORPH_TEST_SOURCE to test exact reference geometry")
        spec = importlib.util.spec_from_file_location("test_auto_fundus_prep", prep_file)
        assert spec is not None and spec.loader is not None
        prep = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prep)
        reference = np.zeros((80, 96), dtype=np.uint8)
        reference[30:34, 25:70] = 1
        transformed, _, _, transformed_gt, *_ = prep.process_without_gb(
            np.asarray(self.original).copy(), reference.copy(), [], [], []
        )
        self.save_image(self.results / "M0" / "images" / "eye.png", Image.fromarray(transformed))
        self.save_image(self.results / "M1" / "Good_quality" / "eye.png", Image.fromarray(transformed))
        self.save_mask(self.results / "M2" / "binary_vessel" / "raw_binary" / "eye.png", transformed_gt * 255)
        reference_dir = self.run_dir / "references"
        self.save_mask(reference_dir / "eye.png", reference * 255)
        return reference_dir, prep, transformed_gt

    def test_verified_transform_scores_perfect_masks_exactly(self) -> None:
        references, _, _ = self.reference_fixture()
        rows = evaluate_vessel_references(self.run_dir, SOURCE, references)
        self.assertEqual(rows[0]["status"], "evaluated")
        self.assertEqual(rows[0]["dice"], 1)
        self.assertEqual(rows[0]["iou"], 1)
        self.assertEqual(rows[0]["fp"], 0)
        self.assertEqual(rows[0]["fn"], 0)

    def test_mismatched_reference_is_not_resized_into_a_score(self) -> None:
        references, _, _ = self.reference_fixture()
        self.save_mask(references / "eye.png", np.zeros((40, 48), dtype=np.uint8))
        row = evaluate_vessel_references(self.run_dir, SOURCE, references)[0]
        self.assertEqual(row["status"], "unavailable")
        self.assertIsNone(row["dice"])
        self.assertIsNone(row["iou"])
        self.assertIn("differs", row["reason"])

    def test_interpolated_reference_values_do_not_count_as_labels(self) -> None:
        references, _, _ = self.reference_fixture()
        invalid = np.zeros((80, 96), dtype=np.uint8)
        invalid[30, 30] = 128
        self.save_mask(references / "eye.png", invalid)
        row = evaluate_vessel_references(self.run_dir, SOURCE, references)[0]
        self.assertEqual(row["status"], "unavailable")
        self.assertIsNone(row["dice"])
        self.assertIn("binary", row["reason"])

    def test_saved_preprocessing_mismatch_prevents_accuracy_claim(self) -> None:
        references, _, _ = self.reference_fixture()
        self.save_image(self.results / "M0" / "images" / "eye.png", Image.new("RGB", (32, 32), "white"))
        row = evaluate_vessel_references(self.run_dir, SOURCE, references)[0]
        self.assertEqual(row["status"], "unavailable")
        self.assertIsNone(row["dice"])
        self.assertIn("alignment", row["reason"])


if __name__ == "__main__":
    unittest.main()
