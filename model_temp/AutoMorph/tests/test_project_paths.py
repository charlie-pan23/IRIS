"""Global path, timestamp and checkpoint routing contracts; no model inference."""

import ast
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from automorph_lab import cli
from automorph_lab.pipeline import create_run, validate_source
from automorph_lab.project import create_run_dir, output_parent, project_path
from automorph_lab.weights import EXPECTED_WEIGHTS, WEIGHT_DIRS, resolve_weights_root
from automorph_lab.worker_support import install_checkpoint_compatibility, transform_source
try:
    from .project_fixture import populate_weights
except ImportError:
    from project_fixture import populate_weights


class ProjectFixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="iris-path-policy-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "IRIS"
        self.root.mkdir()
        root_patch = patch("iris_paths.PROJECT_ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)


class ProjectPathTests(ProjectFixture):
    def test_relative_paths_ignore_the_working_directory(self):
        original = Path.cwd()
        try:
            os.chdir(self.root.parent)
            expected = (self.root / "datasets" / "eye.png").resolve()
            self.assertEqual(project_path("datasets/eye.png"), expected)
            self.assertEqual(project_path("output/previous_AutoMorph"), self.root / "output" / "previous_AutoMorph")
        finally:
            os.chdir(original)

    def test_absolute_input_paths_are_preserved(self):
        external = self.root.parent / "outside" / "eye.png"
        self.assertEqual(project_path(external), external.resolve())

    def test_output_override_cannot_escape_output_tree(self):
        for value in ("../elsewhere", "datasets", self.root.parent / "outside", "output/../../outside"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                output_parent(value)
        self.assertFalse((self.root / "output").exists())

    def test_nested_output_override_stays_inside_output(self):
        path = create_run_dir("AutoMorph", "output/pilot")
        self.assertEqual(path.parent, self.root / "output" / "pilot")
        self.assertRegex(path.name, r"^\d{8}T\d{6}\.\d{6}Z_AutoMorph$")

    def test_same_clock_value_does_not_overwrite_an_existing_run(self):
        with patch("iris_paths.datetime") as clock:
            clock.now.return_value = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
            first = create_run_dir("AutoMorph")
            (first / "keep.txt").write_text("first", encoding="utf-8")
            second = create_run_dir("AutoMorph")
        self.assertNotEqual(first, second)
        self.assertEqual(first.name, "20261119T120000.000000Z_AutoMorph")
        self.assertEqual(second.name, "20261119T120000.000001Z_AutoMorph")
        self.assertEqual((first / "keep.txt").read_text(encoding="utf-8"), "first")

    def test_model_names_cannot_write_arbitrary_paths(self):
        for value in ("../AutoMorph", "AutoMorph/x", "", "A B"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                create_run_dir(value)

    def test_weight_overrides_stay_inside_iris_weights(self):
        self.assertEqual(resolve_weights_root(), self.root / "weights")
        with self.assertRaises(ValueError):
            resolve_weights_root(self.root.parent / "original-models")

    @unittest.skipUnless(os.name == "nt", "Windows drive-relative syntax")
    def test_windows_drive_relative_paths_are_rejected(self):
        with self.assertRaises(ValueError):
            project_path("C:relative-image.png")


class CentralWeightTests(ProjectFixture):
    def setUp(self):
        super().setUp()
        populate_weights(self.root)
        self.source = self.root / "source"
        for name in ("M0_Preprocess", "M3_feature_whole_pic/retipy", "M3_feature_zone/retipy"):
            (self.source / name).mkdir(parents=True, exist_ok=True)
        (self.source / "M0_Preprocess/fundus_prep.py").write_text("# fixture\n", encoding="utf-8")

    def test_source_checkout_needs_no_local_checkpoint_files(self):
        inventory = validate_source(self.source)
        self.assertEqual({name: len(rows) for name, rows in inventory.items()}, EXPECTED_WEIGHTS)
        self.assertFalse(list(self.source.rglob("*.pth")))
        for stage, rows in inventory.items():
            self.assertTrue(all(row["path"].startswith(WEIGHT_DIRS[stage] + "/") for row in rows))

    def test_missing_central_weight_does_not_fall_back_to_original_checkout(self):
        folder = self.root / "weights" / WEIGHT_DIRS["M2_Vessel_seg"]
        next(folder.glob("*.pth")).unlink()
        legacy = self.source / "M2_Vessel_seg"
        legacy.mkdir()
        for index in range(10):
            (legacy / f"fixture_{index}.pth").write_bytes(b"legacy" * 300)
        with self.assertRaisesRegex(ValueError, "M2_VesselSeg"):
            validate_source(self.source)

    def test_transformed_checkpoint_expressions_point_to_correct_groups(self):
        expressions = {
            "M1_Retinal_Image_quality_EyePACS": "path = './{}/{}/{}/7_seed_28/best_loss_checkpoint.pth'.format('Retinal_quality', 'EyePACS_quality', 'efficientnet')",
            "M2_Vessel_seg": "path = './Saved_model/train_on_{}/{}_savebest_randomseed_{}/G_best_F1_epoch.pth'.format('ALL-SIX', 'job', 24)",
            "M2_Artery_vein": "path = './ALL-AV/{}_28/Discriminator_unet/CP_best_F1_A.pth'.format('job')",
            "M2_lwnet_disc_cup": "path = './experiments/wnet_All_three_1024_disc_cup/28/model_checkpoint.pth'",
        }
        for stage, text in expressions.items():
            with self.subTest(stage=stage):
                patched, _ = transform_source(text, Path(stage) / "test.py", self.source, self.root / "weights")
                namespace = {}
                exec(compile(ast.parse(patched), "fixture", "exec"), namespace)
                checkpoint = Path(namespace["path"])
                self.assertTrue(checkpoint.is_relative_to(self.root / "weights" / WEIGHT_DIRS[stage]))
                self.assertFalse(checkpoint.is_relative_to(self.source))

    def test_checkpoint_guard_accepts_only_centralized_tree(self):
        import torch
        central = next((self.root / "weights" / "M1_ImageQuality").glob("*.pth"))
        with patch.object(torch, "load", return_value="loaded") as loader:
            install_checkpoint_compatibility(self.root / "weights")
            self.assertEqual(torch.load(central), "loaded")
            self.assertFalse(loader.call_args.kwargs["weights_only"])
            with self.assertRaises(ValueError):
                torch.load(self.source / "legacy.pth")
        self.assertIsNot(torch.load, loader)

    def test_cli_resolves_all_input_arguments_from_iris(self):
        data = self.root / "datasets"
        data.mkdir()
        Image.new("RGB", (32, 32), "red").save(data / "eye.png")
        (data / "scale.csv").write_text("fundus,res\neye.png,0.008\n", encoding="utf-8")
        (data / "masks").mkdir()
        original = Path.cwd()
        try:
            os.chdir(self.root.parent)
            with patch.object(cli, "Pipeline") as pipeline:
                pipeline.return_value.run.return_value = 0
                code = cli.main(["--source", "source", "--images", "datasets/eye.png",
                                 "--ground-truth", "datasets/masks", "--resolution-csv", "datasets/scale.csv",
                                 "--weights-root", "weights", "--output", "output"])
            self.assertEqual(code, 0)
        finally:
            os.chdir(original)
        runs = list((self.root / "output").iterdir())
        self.assertEqual(len(runs), 1)
        self.assertTrue(runs[0].name.endswith("_AutoMorph"))
        manifest = json.loads((runs[0] / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(Path(manifest["config"]["weights_root"]), self.root / "weights")
        self.assertEqual(Path(manifest["config"]["ground_truth"]), data / "masks")
        self.assertEqual(Path(manifest["config"]["resolution_csv"]), data / "scale.csv")
        self.assertEqual(Path(manifest["images"][0]["source_path"]), data / "eye.png")

    def test_dr_recording_uses_the_same_output_factory(self):
        from train.DR.recording import RunRecord
        cfg = {"experiment": "fixture", "model": {"algorithm": "GDRNet"}}
        record = RunRecord(cfg, kind="path-test", root=self.root)
        try:
            self.assertEqual(record.path.parent, self.root / "output")
            self.assertTrue(record.path.name.endswith("_GDRNet"))
            self.assertEqual(json.loads((record.path / "run.json").read_text(encoding="utf-8"))["experiment"], "fixture")
        finally:
            record.close()

    def test_resolution_table_beside_selected_images_has_priority(self):
        images = self.root / "datasets" / "samples"
        images.mkdir(parents=True)
        Image.new("RGB", (32, 32), "red").save(images / "eye.png")
        (images / "resolution_information.csv").write_text("fundus,res\neye.png,0.008\n", encoding="utf-8")
        (images.parent / "resolution_information.csv").write_text("fundus,res\neye.png,1\n", encoding="utf-8")
        run = create_run(self.source, images, self.root / "output")
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["images"][0]["resolution"], 0.008)
        self.assertEqual(Path(manifest["config"]["resolution_csv"]), images / "resolution_information.csv")

    def _retfound_entry(self):
        path = Path(__file__).resolve().parents[3] / "model_temp" / "RETFound_dinov2_meh" / "infer.py"
        spec = importlib.util.spec_from_file_location("_iris_retfound_path_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_retfound_relative_inputs_use_the_same_fixed_root(self):
        module = self._retfound_entry()
        self.assertEqual(module.project_path("datasets/eye.png"), self.root / "datasets" / "eye.png")
        self.assertIs(module.create_run_dir, create_run_dir)

    def test_retfound_output_escape_is_rejected_before_model_loading(self):
        module = self._retfound_entry()
        with self.assertRaisesRegex(ValueError, "Output"):
            module.main(["--image", "datasets/eye.png", "--output-dir", "outside-output"])
