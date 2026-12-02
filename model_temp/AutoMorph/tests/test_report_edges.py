"""Coverage, calibration and reference-format regression checks using synthetic data."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from automorph_lab.reports import _images, _resolution_warnings, evaluate_vessel_references, inspect_stage


class ReportEdgeTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="automorph-report-edges-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.image = np.full((48, 48, 3), (120, 65, 35), dtype=np.uint8)
        self.save("images/eye.png", self.image)
        self.save("Results/M0/images/eye.png", self.image)
        self.write_csv("resolution_information.csv", {"fundus": ["eye.png"], "res": [0.008]})
        self.write_csv("Results/M0/crop_info.csv", {"Name": ["eye.png"]})

    def save(self, relative: str, array: np.ndarray) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(path)

    def write_csv(self, relative: str, data: dict) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(data).to_csv(path, index=False)

    def test_crop_rows_must_match_inputs_even_when_every_png_exists(self) -> None:
        self.write_csv("Results/M0/crop_info.csv", {"Name": ["unrelated.png"]})
        report = inspect_stage("preprocess", self.root, self.root / "source")
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["counts"]["missing_images"], 0)
        self.assertEqual(report["counts"]["missing_crop_records"], 1)
        self.assertEqual(report["counts"]["extra_crop_records"], 1)

    def test_invalid_disc_localization_and_undeclared_scale_are_not_valid_measurements(self) -> None:
        self.save("Results/M1/Good_quality/eye.png", self.image)
        segmentation = np.zeros((48, 48, 3), dtype=np.uint8)
        segmentation[12:28, 12:28, 0] = 255
        segmentation[17:22, 17:22, 2] = 255
        self.save("Results/M2/optic_disc_cup/resized/eye.png", segmentation)
        values = {"Name": ["eye.png"]}
        values.update({name: [-1.0] for name in ("Disc_height", "Disc_width", "Cup_height", "Cup_width", "CDR_vertical", "CDR_horizontal")})
        self.write_csv("Results/M3/Macular_centred/Disc_cup_results.csv", values)
        manifest = {"config": {"calibrated": False}}
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        report = inspect_stage("disc_cup", self.root, self.root / "source")
        self.assertEqual(report["status"], "warning")
        self.assertEqual(report["counts"]["invalid_measurement_rows"], 1)
        self.assertEqual(report["rows"][0]["localization_status"], "unavailable")
        self.assertIsNone(report["rows"][0]["CDR_vertical"])
        self.assertEqual(report["disc_cup_measurements"][0]["Disc_height"], -1)
        self.assertTrue(any("uncalibrated" in warning for warning in report["warnings"]))
        self.assertFalse(report["calibration"]["user_declared"])
        serialized = Path(report["artifacts"]["json"]).read_text(encoding="utf-8")
        self.assertNotIn("NaN", serialized)
        manifest["config"]["calibrated"] = True
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        self.assertTrue(any("user-declared" in warning for warning in _resolution_warnings(self.root)))

    def test_gif_reference_matches_original_name_without_becoming_colour_input(self) -> None:
        staged = "img000001.png"
        original_name = "Original.Scan.jpeg"
        self.save("images/" + staged, self.image)
        self.save("Results/M0/images/" + staged, self.image)
        self.save("Results/M1/Good_quality/" + staged, self.image)
        reference = np.zeros((48, 48), dtype=np.uint8)
        reference[12:18, 8:31] = 255
        self.save("references/Original.Scan.gif", reference)
        self.save("Results/M2/binary_vessel/raw_binary/" + staged, reference)
        manifest = {"images": [{"staged_name": staged, "source_name": original_name}]}
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        source = self.root / "source"
        module = source / "M0_Preprocess" / "fundus_prep.py"
        module.parent.mkdir(parents=True)
        module.write_text("def imread(path):\n from PIL import Image\n import numpy as np\n return np.asarray(Image.open(path).convert('RGB'))\ndef process_without_gb(image, label, a, b, c):\n return image, [], None, label, a, b, c\n", encoding="utf-8")
        rows = evaluate_vessel_references(self.root, source, self.root / "references")
        self.assertEqual(rows[0]["status"], "evaluated")
        self.assertEqual(rows[0]["dice"], 1.0)
        self.assertTrue(rows[0]["reference"].endswith("Original.Scan.gif"))
        self.assertEqual(_images(self.root / "references"), [])


if __name__ == "__main__":
    unittest.main()
