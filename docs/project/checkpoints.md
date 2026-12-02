# Centralized Model Checkpoints (`weights/`)

All 52 runtime checkpoints are stored under `weights/` and never duplicated inside source trees or run directories.

## Inventory

| Group | Directory | Task | Files | Mode |
|---|---|---|---:|---|
| DR Encoder | `weights/DR/RETFound_dinov2_meh.pth` | Frozen ViT-L/14 feature extractor | 1 | `core`, `full` |
| DR Head | `weights/DR/DR_Sort_linear5.pth` | Epoch-30 5-class `Linear(1024, 5)` head | 1 | `core`, `full` |
| `M1_ImageQuality` | `weights/M1_ImageQuality/` | EfficientNet-B4 quality ensemble | 8 | `core`, `full` |
| `M2_VesselSeg` | `weights/M2_VesselSeg/` | Binary retinal vessel ensemble | 10 | `core`, `full` |
| `M2_ArteryVein` | `weights/M2_ArteryVein/` | Artery/vein fusion (8 groups × 3 networks) | 24 | `full` |
| `M2_DiscCup` | `weights/M2_DiscCup/` | Optic disc/cup W-Net ensemble | 8 | `full` |

- `core` mode uses **20 checkpoints** (2 DR + 8 quality + 10 binary vessel); `full` mode uses all **52 checkpoints**.
- `weights/DR/APTOS2019.pth` is a retained legacy evaluation checkpoint and is not used by `main.py`.

## Registration & provenance

- DR encoder and head paths are configured in `config.json` (schema 2).
- Expected byte sizes, SHA-256 digests and historical DR training provenance are registered in `deployment_manifest.json` (schema 2).
- Upstream AutoMorph checkpoint origin paths and hashes are recorded in [../upstream/automorph-checkpoints-index.json](../upstream/automorph-checkpoints-index.json).
- For lightweight runtime checks vs full `--verify-weights` hashing, see [cli.md](cli.md).
