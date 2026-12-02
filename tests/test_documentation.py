"""Training snapshots retain executable sources without duplicating docs."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import iris_paths
from train.DR.recording import RunRecord


class DocumentationSnapshotTests(unittest.TestCase):
    def test_training_snapshot_preserves_sources_and_excludes_markdown(self):
        with tempfile.TemporaryDirectory(prefix="iris_docs_snapshot_") as temporary:
            root = Path(temporary)
            source = root / "train/DR"
            source.mkdir(parents=True)
            (source / "example.py").write_text("VALUE = 7\n", encoding="utf-8")
            (source / "config.json").write_text('{"value": 7}\n', encoding="utf-8")
            (source / "README.md").write_text("Legacy documentation fixture\n", encoding="utf-8")
            (source / "nested").mkdir()
            (source / "nested/UPSTREAM.md").write_text("Attribution fixture\n", encoding="utf-8")
            with patch.object(iris_paths, "PROJECT_ROOT", root), contextlib.redirect_stdout(io.StringIO()):
                record = RunRecord({"experiment": "documentation-regression", "model": {"algorithm": "GDRNet"}}, root=root)
                try:
                    record.snapshot_code(root=root)
                    snapshot = record.path / "code_snapshot"
                    self.assertEqual((snapshot / "train/DR/example.py").read_bytes(), (source / "example.py").read_bytes())
                    self.assertEqual((snapshot / "train/DR/config.json").read_bytes(), (source / "config.json").read_bytes())
                    self.assertEqual(list(snapshot.rglob("*.md")), [])
                    hashes = json.loads((snapshot / "sha256.json").read_text(encoding="utf-8"))
                    self.assertEqual(set(hashes), {"train/DR/example.py", "train/DR/config.json"})
                finally:
                    record.close()


if __name__ == "__main__":
    unittest.main()
