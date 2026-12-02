"""One explicit mapping between upstream model stages and IRIS checkpoint groups."""

from pathlib import Path

from .project import project_path


WEIGHT_DIRS = {
    "M1_Retinal_Image_quality_EyePACS": "M1_ImageQuality",
    "M2_Vessel_seg": "M2_VesselSeg",
    "M2_Artery_vein": "M2_ArteryVein",
    "M2_lwnet_disc_cup": "M2_DiscCup",
}
EXPECTED_WEIGHTS = {
    "M1_Retinal_Image_quality_EyePACS": 8,
    "M2_Vessel_seg": 10,
    "M2_Artery_vein": 24,
    "M2_lwnet_disc_cup": 8,
}


def resolve_weights_root(value: str | Path | None = None) -> Path:
    base = project_path("weights")
    path = project_path(value if value is not None else "weights")
    if path != base and base not in path.parents:
        raise ValueError(f"AutoMorph 权重目录必须位于 {base}: {path}")
    return path


def stage_weights(weights_root: Path, stage: str) -> Path:
    return weights_root / WEIGHT_DIRS[stage]
