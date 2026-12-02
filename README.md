# IRIS

Local analysis of one standard colour fundus photograph: shared image-quality screening, five-class DR grading and AutoMorph retinal vessel analysis. Windows and an NVIDIA CUDA GPU are required by the current release.

## Environment setup

Create a Python 3.12 Conda environment and install dependencies from [requirements.txt](requirements.txt) (using the CUDA 13.0 PyTorch wheel index on Windows):

```powershell
conda create -n iris python=3.12.15 -c conda-forge
conda activate iris
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 -r requirements.txt
python -B -X utf8 main.py --verify-weights
```

## Quick start

```powershell
conda activate iris
python -B -X utf8 main.py
# Full AutoMorph analysis (adds A/V, disc/cup and regional measurements):
python -B -X utf8 main.py --image "datasets/AutoMorph_samples/100.png" --full
# Verify all 52 checkpoints without an image or CUDA:
python -B -X utf8 main.py --verify-weights
```

When `--image` is omitted, IRIS prompts for an image path. Results and logs are written under `output/<UTC timestamp>_IRIS/`. Patient explanations/reports, a graphical UI and bilateral sessions remain deferred.

## Documentation

- **Project logbook**: [docs/logbook.md](docs/logbook.md) (chronological milestones, dataset audits, DR baseline evaluation and system changes)
- **Development rules**: [AGENTS.md](AGENTS.md)
- **License**: [LICENSE](LICENSE) (Apache 2.0; Retipy components under [GPL 3.0](docs/upstream/retipy-GPL-3.0.md))

### Formal IRIS system (`docs/project/`)
- [CLI usage, modes and results](docs/project/cli.md)
- [Shared logging and structured errors](docs/project/logging.md)
- [Architecture, Python API and extension seams](docs/project/architecture.md)
- [Centralized model checkpoints](docs/project/checkpoints.md)

### Testing and verification (`docs/testing/`)
- [Test suite, scripts and verification guide](docs/testing/testing.md)
- [First-release integration verification](docs/testing/integration.md) ([JSON](docs/testing/integration.json))
- [Lightweight verification and cleanup acceptance](docs/testing/optimization-20261202.md) ([JSON](docs/testing/optimization-20261202.json))

### Upstream models and training (`docs/upstream/`)
- [DGDR & DR_Sort training tools](docs/upstream/dgdr.md)
- [AutoMorph upstream reference and patches](docs/upstream/automorph.md) ([patches](docs/upstream/automorph-patches.json), [checkpoint index](docs/upstream/automorph-checkpoints-index.json))
- [RETFound model card and provenance](docs/upstream/retfound.md)
