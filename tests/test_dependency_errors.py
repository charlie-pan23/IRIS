"""Missing NumPy must report the actual dependency and interpreter."""
import builtins
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from inference.pipeline import check_cuda
from tools import IRISError


class DependencyErrorTests(unittest.TestCase):
    def test_missing_numpy_is_a_dependency_error_with_interpreter_details(self):
        original = builtins.__import__
        def missing_numpy(name, *args, **kwargs):
            if name == "numpy":
                raise ModuleNotFoundError("No module named 'numpy'", name="numpy")
            return original(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=missing_numpy), self.assertRaises(IRISError) as caught:
            check_cuda({"device": "cuda:0"})
        self.assertEqual(caught.exception.code, "DEPENDENCY_MISSING")
        self.assertEqual(caught.exception.stage, "environment")
        self.assertEqual(caught.exception.details["module"], "numpy")
        self.assertEqual(caught.exception.details["python_executable"], sys.executable)
        self.assertIsInstance(caught.exception.__cause__, ModuleNotFoundError)


if __name__ == "__main__":
    unittest.main()
