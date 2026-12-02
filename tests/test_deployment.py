"""Registered-weight checks use temporary files; no models, images or CUDA."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import iris_paths
from inference import deployment
from tools import IRISError


ROOT = Path(__file__).resolve().parents[1]


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="iris_weight_contract_")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "IRIS"
        self.root.mkdir()
        root_patch = patch.object(iris_paths, "PROJECT_ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.config = {"schema_version": 2, "mode": "core", "deployment_manifest": "deployment_manifest.json",
                       "dr": {"encoder": "weights/DR/encoder.pth", "head": "weights/DR/head.pth"}}
        self.manifest = {"schema_version": 2, "dr": {"training_feature_signature": {"fingerprint": "history"}},
                         "automorph_weights": []}
        for role in ("encoder", "head"):
            data = (role + " baseline").encode()
            self.weight(self.config["dr"][role], data)
            self.manifest["dr"][role + "_sha256"] = hashlib.sha256(data).hexdigest()
            self.manifest["dr"][role + "_bytes"] = len(data)
        for group, count in deployment.WEIGHT_COUNTS.items():
            for index in range(count):
                name = f"{group}/seed_{index}/checkpoint.pth"
                data = f"{group} checkpoint {index}".encode()
                self.weight("weights/" + name, data)
                self.manifest["automorph_weights"].append({"group": group, "path": name,
                    "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        self.save_manifest()

    def weight(self, relative, data):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def save_manifest(self):
        (self.root / self.config["deployment_manifest"]).write_text(json.dumps(self.manifest), encoding="utf-8")

    def assert_error(self, code, **kwargs):
        with self.assertRaises(IRISError) as caught:
            deployment.validate_deployment(self.config, **kwargs)
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(caught.exception.stage, "preflight")
        return caught.exception

    def test_daily_hashes_only_head_and_records_partial_identity(self):
        before = deepcopy(self.manifest)
        with patch.object(deployment, "file_hash", wraps=deployment.file_hash) as hashing:
            result = deployment.validate_deployment(self.config)
        hashing.assert_called_once_with(self.root / self.config["dr"]["head"])
        integrity = result["integrity"]
        self.assertEqual(integrity["scope"], "core")
        self.assertEqual(integrity["source_integrity"], "not_checked")
        self.assertEqual(integrity["weight_integrity"], "partial")
        self.assertEqual(len(integrity["weights"]), 20)
        verified = [entry for entry in integrity["weights"] if entry["status"] == "verified"]
        self.assertEqual([(entry["group"], entry["role"]) for entry in verified], [("DR", "head")])
        for entry in integrity["weights"]:
            self.assertEqual(entry["bytes"], (self.root / entry["path"]).stat().st_size)
            if entry["role"] != "head":
                self.assertIsNone(entry["actual_sha256"])
                self.assertEqual(entry["status"], "not_checked")
        self.assertEqual(self.manifest, before)

    def test_same_size_encoder_change_is_unverified_daily_and_detected_by_full_hash(self):
        path = self.root / self.config["dr"]["encoder"]
        path.write_bytes(b"X" * path.stat().st_size)
        result = deployment.validate_deployment(self.config)
        encoder = next(entry for entry in result["integrity"]["weights"] if entry["role"] == "encoder")
        self.assertIsNone(encoder["actual_sha256"])
        self.assertEqual(encoder["status"], "not_checked")
        error = self.assert_error("MODEL_WEIGHTS_INVALID", verify_weights=True)
        self.assertNotEqual(error.details["expected_sha256"], error.details["actual_sha256"])

    def test_same_size_automorph_change_is_detected_by_explicit_verification(self):
        entry = self.manifest["automorph_weights"][0]
        (self.root / "weights" / entry["path"]).write_bytes(b"X" * entry["bytes"])
        self.assertEqual(deployment.validate_deployment(self.config)["integrity"]["weight_integrity"], "partial")
        self.assert_error("MODEL_WEIGHTS_INVALID", verify_weights=True)

    def test_changed_head_is_rejected_during_daily_run(self):
        path = self.root / self.config["dr"]["head"]
        path.write_bytes(b"X" * path.stat().st_size)
        self.assert_error("MODEL_WEIGHTS_INVALID")

    def test_uppercase_registered_dr_digests_return_canonical_identity(self):
        original = deepcopy(self.manifest["dr"])
        for role in ("encoder", "head"):
            self.manifest["dr"][role + "_sha256"] = self.manifest["dr"][role + "_sha256"].upper()
        self.save_manifest()
        result = deployment.validate_deployment(self.config, verify_weights=True)
        for role in ("encoder", "head"):
            self.assertEqual(result["dr"][role + "_sha256"], original[role + "_sha256"])

    def test_nonstring_weight_group_has_a_structured_inventory_error(self):
        for group in ([], {}, None):
            with self.subTest(group=group):
                self.manifest["automorph_weights"][0]["group"] = group
                self.save_manifest()
                self.assert_error("MODEL_INVENTORY_INVALID")

    def test_full_inventory_verification_checks_all_52_on_a_core_configuration(self):
        with patch.object(deployment, "file_hash", wraps=deployment.file_hash) as hashing:
            result = deployment.validate_deployment(self.config, verify_weights=True, all_modes=True)
        integrity = result["integrity"]
        self.assertEqual(hashing.call_count, 52)
        self.assertEqual(integrity["scope"], "full")
        self.assertEqual(integrity["weight_integrity"], "verified")
        self.assertEqual(len(integrity["weights"]), 52)
        self.assertTrue(all(item["status"] == "verified" and item["expected_sha256"] == item["actual_sha256"]
                            for item in integrity["weights"]))

    def test_configured_dr_paths_can_relocate_inside_the_dr_group(self):
        for role in ("encoder", "head"):
            old = self.root / self.config["dr"][role]
            new = "weights/DR/deployed/v2/" + role + ".pth"
            self.weight(new, old.read_bytes())
            old.unlink()
            self.config["dr"][role] = new
        result = deployment.validate_deployment(self.config, verify_weights=True)
        self.assertEqual(result["dr"]["encoder"], self.config["dr"]["encoder"])
        self.assertEqual(result["dr"]["head"], self.config["dr"]["head"])
        self.assertNotIn("encoder", self.manifest["dr"])

    def test_missing_checkpoint_and_size_change_fail_even_without_hashing(self):
        path = self.root / "weights" / self.manifest["automorph_weights"][0]["path"]
        data = path.read_bytes()
        path.unlink()
        self.assert_error("MODEL_WEIGHTS_INVALID")
        path.write_bytes(data + b"extra")
        error = self.assert_error("MODEL_WEIGHTS_INVALID")
        self.assertEqual(error.details["actual_bytes"], len(data) + 5)

    def test_incorrect_selected_checkpoint_count_is_rejected(self):
        self.manifest["automorph_weights"].pop(0)
        self.save_manifest()
        error = self.assert_error("MODEL_INVENTORY_INVALID")
        self.assertEqual(error.details["actual_counts"]["M1_ImageQuality"], 7)

    def test_duplicate_checkpoint_rejected_even_when_group_count_is_unchanged(self):
        self.manifest["automorph_weights"][1] = deepcopy(self.manifest["automorph_weights"][0])
        self.save_manifest()
        self.assert_error("MODEL_INVENTORY_INVALID")

    def test_declared_digest_and_size_must_be_well_formed(self):
        original = deepcopy(self.manifest)
        for key, bad in (("sha256", "not-a-digest"), ("bytes", True), ("bytes", 0)):
            with self.subTest(key=key, value=bad):
                self.manifest = deepcopy(original)
                self.manifest["automorph_weights"][-1][key] = bad
                self.save_manifest()
                self.assert_error("MODEL_INVENTORY_INVALID")

    def test_weight_paths_cannot_escape_or_cross_registered_groups(self):
        original = deepcopy(self.manifest)
        for value in ("../outside.pth", "weights/M1_ImageQuality/head.pth", str(self.root.parent / "outside.pth")):
            with self.subTest(path=value):
                self.config["dr"]["encoder"] = value
                self.assert_error("MODEL_INVENTORY_INVALID")
        self.config["dr"]["encoder"] = "weights/DR/encoder.pth"
        self.manifest = original
        self.manifest["automorph_weights"][0]["path"] = "M2_VesselSeg/wrong.pth"
        self.save_manifest()
        self.assert_error("MODEL_INVENTORY_INVALID")

    def test_duplicate_dr_roles_cannot_point_to_the_same_file(self):
        self.config["dr"]["head"] = self.config["dr"]["encoder"]
        self.assert_error("MODEL_INVENTORY_INVALID")

    def test_daily_core_does_not_require_optional_full_weights(self):
        for entry in self.manifest["automorph_weights"]:
            if entry["group"] not in deployment.CORE_GROUPS:
                (self.root / "weights" / entry["path"]).unlink()
        self.assertEqual(len(deployment.validate_deployment(self.config)["integrity"]["weights"]), 20)
        self.assert_error("MODEL_WEIGHTS_INVALID", all_modes=True)

    def test_ordinary_source_changes_do_not_add_source_locks(self):
        source = self.root / "inference" / "ordinary.py"
        source.parent.mkdir()
        source.write_text("value = 1\n", encoding="utf-8")
        deployment.validate_deployment(self.config)
        source.write_text("value = 2\n", encoding="utf-8")
        result = deployment.validate_deployment(self.config)
        self.assertEqual(result["integrity"]["source_integrity"], "not_checked")

    def test_import_and_full_verification_do_not_import_model_dependencies(self):
        code = '''import builtins, json, sys
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'numpy', 'PIL', 'timm', 'cv2'}:
        raise AssertionError('Model dependency imported: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
import iris_paths
from pathlib import Path
iris_paths.PROJECT_ROOT = Path(sys.argv[1])
from inference.deployment import validate_deployment
cfg = json.loads(sys.argv[2])
result = validate_deployment(cfg, verify_weights=True, all_modes=True)
assert len(result['integrity']['weights']) == 52
'''
        completed = subprocess.run([sys.executable, "-B", "-c", code, str(self.root), json.dumps(self.config)],
                                   cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)


if __name__ == "__main__":
    unittest.main()
