"""Temporary IRIS layout for control-flow tests; dummy weights are never inferred."""

from automorph_lab.weights import EXPECTED_WEIGHTS, WEIGHT_DIRS


def populate_weights(project_root):
    for stage, count in EXPECTED_WEIGHTS.items():
        folder = project_root / "weights" / WEIGHT_DIRS[stage]
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            (folder / f"fixture_{index}.pth").write_bytes(b"fixture-not-a-model-checkpoint" * 80)
