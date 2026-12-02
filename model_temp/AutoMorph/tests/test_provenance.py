"""Configuration immutability tests using fixtures; no neural inference is performed."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from automorph_lab.pipeline import EXPECTED_WEIGHTS, Pipeline, create_run
from automorph_lab.weights import WEIGHT_DIRS
try:
    from .project_fixture import populate_weights
except ImportError:
    from project_fixture import populate_weights


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="automorph-provenance-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        root_patch = patch("iris_paths.PROJECT_ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        populate_weights(self.root)
        self.source = self.root / "source"
        for name in ("M0_Preprocess", "M3_feature_whole_pic/retipy", "M3_feature_zone/retipy", *EXPECTED_WEIGHTS):
            (self.source / name).mkdir(parents=True, exist_ok=True)
        self.code = self.source / "M0_Preprocess/fundus_prep.py"
        self.code.write_text("# fixture source; not executed\n", encoding="utf-8")
        self.images = self.root / "images"
        self.images.mkdir()
        Image.new("RGB", (32, 32), "red").save(self.images / "eye.png")
        self.run_dir = create_run(self.source, self.images, self.root / "output")
        self.executed = []

    def pipeline(self, input_fn=lambda _: "q"):
        return Pipeline(self.run_dir, worker_runner=lambda stage, config: self.executed.append(stage),
                        reporter=lambda *args: {"status": "ok", "message": "fixture", "counts": {},
                                                "rows": [], "warnings": [], "artifacts": {}},
                        input_fn=input_fn, output_fn=lambda _: None)

    def test_changed_resolution_table_cannot_reuse_results(self):
        (self.run_dir / "resolution_information.csv").write_text("fundus,res\neye.png,0.01\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "分辨率"):
            self.pipeline().run()
        self.assertEqual(self.executed, [])

    def test_changed_source_is_rejected_before_execution(self):
        self.code.write_text("# changed fixture source\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "源码"):
            self.pipeline().run()
        self.assertEqual(self.executed, [])

    def test_changed_weight_inventory_is_rejected_before_execution(self):
        weight = next((self.root / "weights" / WEIGHT_DIRS["M2_Vessel_seg"]).glob("*.pth"))
        stamp = weight.stat()
        os.utime(weight, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 2_000_000_000))
        with self.assertRaisesRegex(ValueError, "权重"):
            self.pipeline().run()
        self.assertEqual(self.executed, [])

    def test_scale_change_at_review_boundary_prevents_next_stage(self):
        def mutate(_):
            path = self.run_dir / "resolution_information.csv"
            path.write_text("fundus,res\neye.png,0.02\n", encoding="utf-8")
            return "c"
        with self.assertRaisesRegex(ValueError, "分辨率"):
            self.pipeline(mutate).run()
        self.assertEqual(self.executed, ["preprocess"])
        manifest = json.loads((self.run_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["stages"]["quality"]["status"], "pending")
