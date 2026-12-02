"""Workflow/error contracts and real subprocess tests, without model execution."""
import ast
import io
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import iris_paths
from tools import IRISError, create_logger
from inference import pipeline
from inference.automorph import measure_mask, run_script
from inference.results import RunContext, resource_path


ROOT = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.temp = tempfile.TemporaryDirectory(prefix="iris_workflow_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "IRIS"
        self.root.mkdir()
        p = patch.object(iris_paths, "PROJECT_ROOT", self.root)
        p.start()
        self.addCleanup(p.stop)
        shutil.copy2(ROOT / "config.json", self.root / "config.json")
        self.image = Path(self.temp.name) / "user_rétina.png"
        Image.new("RGB", (64, 64), (100, 40, 30)).save(self.image)
        self.stream = io.StringIO()
        self.called = []
        self.real_validator = pipeline.validate_deployment
        self.real_file_hash = pipeline.file_hash
        self.patches = [patch.object(pipeline, "check_cuda", return_value={"cuda_available": True}),
                        patch.object(pipeline, "validate_deployment", return_value={"schema_version": 2, "integrity": {"weight_integrity": "partial", "weights": []}}),
                        patch.object(pipeline, "file_hash", return_value="test-manifest-hash"),
                        patch.object(pipeline.automorph, "prepare_and_assess_quality", side_effect=self.quality)]
        for patcher in self.patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        self.runners = {"dr": self.dr, "automorph": self.vessels}

    def quality(self, ctx):
        self.called.append("quality")
        return {"accepted": True, "predicted_class": "good", "class_scores": {"good": 0.9, "usable": 0.05, "bad": 0.05}}

    def dr(self, ctx):
        self.called.append("dr")
        self.assertNotEqual(ctx.original_image, ctx.model_image)
        return {"status": "COMPLETED", "grade": 1, "label": "Mild non-proliferative DR"}

    def vessels(self, ctx):
        self.called.append("automorph")
        return {"status": "COMPLETED", "measurements": {"density_fraction": 0.05, "fractal_dimension": 1.4}}

    def run_image(self, **kwargs):
        return pipeline.analyze_image(self.image, console_stream=self.stream, analysis_runners=self.runners, **kwargs)

    def test_success_preserves_identity_separate_inputs_and_stage_order(self):
        events = []
        result = self.run_image(on_progress=events.append)
        self.assertEqual(result["status"], "COMPLETED")
        self.assertEqual(self.called, ["quality", "dr", "automorph"])
        saved = json.loads((Path(result["run_directory"]) / "result.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["image"]["source_name"], self.image.name)
        self.assertEqual(saved["image"]["sha256"], __import__("hashlib").sha256(self.image.read_bytes()).hexdigest())
        self.assertEqual(saved["status"], "COMPLETED")
        self.assertIn("finished_at", saved)
        self.assertEqual([e["name"] for e in events if e["status"] == "COMPLETED"],
                         ["configuration", "cuda", "input", "preflight", "quality", "dr", "automorph"])

    def test_quality_rejection_never_runs_downstream_and_has_no_fake_traceback(self):
        with patch.object(pipeline.automorph, "prepare_and_assess_quality", return_value={
            "accepted": False, "predicted_class": "bad", "class_scores": {"bad": 0.8}}):
            result = self.run_image()
        self.assertEqual(result["status"], "ERROR")
        self.assertEqual(result["error"]["code"], "QUALITY_REJECTED")
        self.assertNotIn("dr", self.called)
        self.assertNotIn("automorph", self.called)
        self.assertIsNone(result["error"]["exception_type"])

    def test_execution_failure_retains_completed_analysis_and_detailed_error(self):
        def fail(ctx):
            try:
                raise OSError("Detailed model subprocess failure")
            except OSError as cause:
                raise IRISError("AUTOMORPH_EXECUTION_FAILED", "Subprocess failed", stage="automorph.vessels") from cause
        self.runners["automorph"] = fail
        result = self.run_image()
        self.assertEqual(result["status"], "ERROR")
        self.assertIn("dr", result["analyses"])
        self.assertIn("Detailed model subprocess failure", self.stream.getvalue())
        self.assertNotIn("Traceback", self.stream.getvalue())
        saved = json.loads((Path(result["run_directory"]) / "result.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["error"]["stage"], "automorph.vessels")
        self.assertIn("Traceback", (Path(result["run_directory"]) / "run.log").read_text(encoding="utf-8"))

    def test_normal_supplementary_unavailability_is_warning(self):
        def supplementary(ctx):
            value = self.vessels(ctx)
            ctx.warn("automorph.disc_cup", "Disc/cup results are unavailable")
            return value
        self.runners["automorph"] = supplementary
        result = self.run_image(mode="full")
        self.assertEqual(result["status"], "COMPLETED")
        self.assertEqual(result["warnings"][0]["message"], "Disc/cup results are unavailable")

    def test_cuda_unavailable_stops_before_quality_and_reports_reason(self):
        failure = IRISError("CUDA_UNAVAILABLE", "CUDA is unavailable; analysis cannot start.", stage="cuda",
                            details={"cuda_available": False})
        with patch.object(pipeline, "check_cuda", side_effect=failure):
            result = self.run_image()
        self.assertEqual(result["error"]["code"], "CUDA_UNAVAILABLE")
        self.assertEqual(self.called, [])
        self.assertIn("CUDA is unavailable", self.stream.getvalue())

    def test_missing_input_is_error_with_saved_run(self):
        self.image.unlink()
        result = self.run_image()
        self.assertEqual(result["error"]["code"], "INPUT_NOT_FOUND")
        self.assertEqual(self.called, [])
        self.assertTrue((Path(result["run_directory"]) / "result.json").exists())

    def test_grayscale_is_rejected(self):
        from PIL import Image
        Image.new("L", (64, 64)).save(self.image)
        result = self.run_image()
        self.assertEqual(result["error"]["code"], "INPUT_INVALID")
        self.assertEqual(self.called, [])

    def test_multi_page_image_is_not_silently_reduced_to_first_eye(self):
        from PIL import Image
        self.image = self.image.with_suffix(".tiff")
        Image.new("RGB", (64, 64), "red").save(self.image, save_all=True,
                                                append_images=[Image.new("RGB", (64, 64), "blue")])
        result = self.run_image()
        self.assertEqual(result["error"]["code"], "INPUT_INVALID")
        self.assertEqual(self.called, [])

    def test_cancellation_has_clear_reason_and_preserves_record(self):
        self.runners["automorph"] = lambda ctx: (_ for _ in ()).throw(KeyboardInterrupt())
        result = self.run_image()
        self.assertEqual(result["error"]["code"], "USER_CANCELLED")
        self.assertEqual(result["error"]["message"], "Analysis was cancelled by the user.")
        self.assertIn("dr", result["analyses"])

    def test_additional_independent_analysis_can_be_registered(self):
        self.runners["new_analysis"] = lambda ctx: {"status": "COMPLETED", "same_image": ctx.result["image"]["image_id"]}
        result = self.run_image()
        self.assertEqual(result["analyses"]["new_analysis"]["same_image"], result["image"]["image_id"])

    def test_analysis_cannot_claim_overall_success_with_failed_result(self):
        self.runners["automorph"] = lambda ctx: {"status": "ERROR"}
        result = self.run_image()
        self.assertEqual(result["status"], "ERROR")
        self.assertEqual(result["error"]["code"], "ANALYSIS_RESULT_INVALID")
        self.assertEqual(result["stages"][-1]["status"], "ERROR")

    def test_resources_reject_archive_and_external_paths(self):
        for path in (self.root / "model_temp/encoder.py", Path(self.temp.name) / "other/model.py"):
            with self.subTest(path=path), self.assertRaises(IRISError):
                resource_path(path)

    def test_core_preflight_uses_only_required_central_weights(self):
        import hashlib
        def asset(relative):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"test fixture; not a real model")
            return hashlib.sha256(path.read_bytes()).hexdigest()
        entries = []
        for group, count in (("M1_ImageQuality", 8), ("M2_VesselSeg", 10)):
            for i in range(count):
                relative = f"{group}/seed_{i}.pth"
                digest = asset("weights/" + relative)
                entries.append({"group": group, "path": relative, "sha256": digest, "bytes": len(b"test fixture; not a real model")})
        manifest = {"schema_version": 2, "automorph_weights": entries,
                    "dr": {"encoder_sha256": asset("weights/DR/encoder.pth"),
                           "head_sha256": asset("weights/DR/head.pth"),
                           "encoder_bytes": len(b"test fixture; not a real model"),
                           "head_bytes": len(b"test fixture; not a real model")}}
        path = self.root / "fixture_manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        cfg = {"mode": "core", "deployment_manifest": str(path),
               "dr": {"encoder": "weights/DR/encoder.pth", "head": "weights/DR/head.pth"}}
        # Call the real validator, not the fixture stub used by workflow tests.
        validator = self.real_validator
        with patch.object(pipeline, "file_hash", self.real_file_hash):
            self.assertEqual(validator(cfg)["schema_version"], 2)
            missing = self.root / "weights" / entries[0]["path"]
            missing.unlink()
            asset("AutoMorph/unused_duplicate.pth")
            with self.assertRaises(IRISError) as failure:
                validator(cfg)
        self.assertEqual(failure.exception.code, "MODEL_WEIGHTS_INVALID")

    def context(self):
        log = create_logger(console_stream=self.stream)
        self.addCleanup(log.close)
        return RunContext({"stage_timeout_seconds": 10, "cpu_threads": 1}, {}, "core", "cuda:0", log,
                          {"warnings": [], "analyses": {}})

    def test_real_child_output_and_failure_are_captured_without_terminal_traceback(self):
        source = self.root / "AutoMorph/test_child.py"
        source.parent.mkdir()
        source.write_text('import os,sys\nprint("Child-process output")\nprint(os.getcwd())\nraise ValueError("Actual child-process error")\n', encoding="utf-8")
        ctx = self.context()
        with self.assertRaises(IRISError) as result:
            run_script(ctx, "test_child.py", [], "test.child")
        self.assertEqual(result.exception.code, "AUTOMORPH_EXECUTION_FAILED")
        self.assertIn("Actual child-process error", result.exception.details["last_output"])
        text = ctx.log.run_log.read_text(encoding="utf-8")
        self.assertIn("Child-process output", text)
        self.assertIn("Traceback", text)
        self.assertIn(str(ctx.auto_dir / "work/test_child"), text)
        self.assertNotIn("Traceback", self.stream.getvalue())

    def test_original_metrics_known_diagonal_mask_and_empty_case(self):
        import numpy as np
        from PIL import Image
        source = self.root / "AutoMorph/M2_Vessel_seg/FD_cal.py"
        source.parent.mkdir(parents=True)
        shutil.copy2(ROOT / "AutoMorph/M2_Vessel_seg/FD_cal.py", source)
        mask = self.root / "mask.png"
        Image.fromarray(np.eye(64, dtype=np.uint8) * 255).save(mask)
        result = measure_mask(mask)
        self.assertAlmostEqual(result["density_fraction"], 1/64)
        self.assertAlmostEqual(result["fractal_dimension"], 1.0)
        Image.new("L", (64, 64), 0).save(mask)
        with self.assertRaises(IRISError):
            measure_mask(mask)


class DeploymentTests(unittest.TestCase):
    def test_formal_python_sources_have_no_archived_or_training_imports(self):
        for path in (ROOT / "inference").glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            for node in ast.walk(tree):
                names = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
                for name in names:
                    self.assertNotIn(name.split(".")[0], {"model_temp", "train"}, str(path))

    def test_trained_head_contract_and_normalization_are_preserved(self):
        import torch
        from inference.dr import validate_contract
        manifest = json.loads((ROOT / "deployment_manifest.json").read_text(encoding="utf-8"))
        config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        head = torch.load(ROOT / config["dr"]["head"], map_location="cpu", weights_only=True)
        signature = validate_contract(head, manifest["dr"])
        self.assertEqual(signature, head["feature_signature"])
        changed = dict(head)
        changed["class_to_label"] = {"nodr": 1}
        with self.assertRaises(ValueError):
            validate_contract(changed, manifest["dr"])

    def test_no_full_model_weights_required_by_core(self):
        manifest = json.loads((ROOT / "deployment_manifest.json").read_text(encoding="utf-8"))
        self.assertNotIn("source_files", manifest)
        self.assertEqual({e["group"] for e in manifest["automorph_weights"] if e["group"] in pipeline.automorph.CORE_GROUPS},
                         {"M1_ImageQuality", "M2_VesselSeg"})


if __name__ == "__main__":
    unittest.main()
