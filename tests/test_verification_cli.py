"""Standalone verification exits without image selection or GPU initialization."""
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import iris_paths
from inference import cli, pipeline

ROOT = Path(__file__).resolve().parents[1]


class VerificationCommandTests(unittest.TestCase):
    def test_cli_verification_does_not_prompt_or_analyze_an_image(self):
        with patch.object(cli, "verify_installed_weights", return_value={"status": "COMPLETED"}) as verify, \
                patch.object(cli, "analyze_image") as analyze, patch("builtins.input") as prompt:
            self.assertEqual(cli.main(["--verify-weights"]), 0)
        verify.assert_called_once_with(config_path="config.json")
        prompt.assert_not_called()
        analyze.assert_not_called()

    def test_verification_rejects_conflicting_image_analysis_options(self):
        stream = io.StringIO()
        with patch.object(cli, "report_startup_error") as report, patch.object(cli, "verify_installed_weights") as verify:
            self.assertEqual(cli.main(["--verify-weights", "--image", "eye.png"]), 1)
        self.assertEqual(report.call_args.args[0].code, "ARGUMENT_INVALID")
        verify.assert_not_called()

    def test_verification_saves_a_result_without_cuda_or_image_stages(self):
        with tempfile.TemporaryDirectory(prefix="iris_verify_") as temporary:
            root = Path(temporary)
            shutil.copy2(ROOT / "config.json", root / "config.json")
            (root / "deployment_manifest.json").write_text("{}", encoding="utf-8")
            integrity = {"source_integrity": "not_checked", "weight_integrity": "verified",
                         "scope": "full", "weights": [{"status": "verified"}] * 52}
            stream = io.StringIO()
            with patch.object(iris_paths, "PROJECT_ROOT", root), \
                    patch.object(pipeline, "validate_deployment", return_value={"integrity": integrity}) as validate, \
                    patch.object(pipeline, "check_cuda") as cuda, \
                    patch.object(pipeline, "prepare_input") as image:
                result = pipeline.verify_installed_weights(console_stream=stream)
            self.assertEqual(result["status"], "COMPLETED")
            self.assertEqual(result["operation"], "verify_weights")
            self.assertEqual(result["integrity"]["scope"], "full")
            self.assertEqual(len(result["integrity"]["weights"]), 52)
            saved = json.loads((Path(result["run_directory"]) / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "COMPLETED")
            self.assertIn("finished_at", saved)
            self.assertEqual(validate.call_args.kwargs, {"verify_weights": True, "all_modes": True})
            cuda.assert_not_called()
            image.assert_not_called()

    def test_verification_failure_is_structured_and_persisted(self):
        from tools import IRISError
        with tempfile.TemporaryDirectory(prefix="iris_verify_error_") as temporary:
            root = Path(temporary)
            shutil.copy2(ROOT / "config.json", root / "config.json")
            with patch.object(iris_paths, "PROJECT_ROOT", root), \
                    patch.object(pipeline, "validate_deployment", side_effect=IRISError(
                        "MODEL_WEIGHTS_INVALID", "Checkpoint verification failed.", stage="preflight")):
                stream = io.StringIO()
                result = pipeline.verify_installed_weights(console_stream=stream)
            self.assertEqual(result["status"], "ERROR")
            self.assertEqual(result["error"]["code"], "MODEL_WEIGHTS_INVALID")
            self.assertNotIn("Traceback", stream.getvalue())
            self.assertTrue((Path(result["run_directory"]) / "result.json").is_file())


if __name__ == "__main__":
    unittest.main()
