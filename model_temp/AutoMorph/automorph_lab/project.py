"""Import the shared IRIS path policy for direct scripts and subprocess workers."""

from pathlib import Path
import sys


_module_project = Path(__file__).resolve().parents[3]
if str(_module_project) not in sys.path:
    sys.path.insert(0, str(_module_project))

from iris_paths import PROJECT_ROOT, create_run_dir, output_parent, project_path

__all__ = ["PROJECT_ROOT", "create_run_dir", "output_parent", "project_path"]
