# Architecture, Python API & Extension Seams

## Module layout

| File or directory | Responsibility |
|---|---|
| `main.py` | Thin executable launcher for `inference.cli.main()` |
| `iris_paths.py` | Project-root discovery (`PROJECT_ROOT`), IRIS-relative resolution and unique `output/` run allocation |
| `config.json` | Schema 2 runtime settings: mode, CUDA device, CPU threads, seed, timeout, pixel scale and DR encoder/head paths |
| `deployment_manifest.json` | Schema 2 checkpoint registry (expected byte sizes/SHA-256) and historical DR training provenance |
| `inference/cli.py` | Argument parsing, interactive image prompt and process exit status |
| `inference/pipeline.py` | Config loading, CUDA/dependency checks, preflight validation, stage orchestration and overall status |
| `inference/results.py` | Image identity, immutable input copy, `RunContext` and atomic JSON writes |
| `inference/dr.py` | Trained DR feature contract, frozen RETFound feature extraction and 5-class linear inference |
| `inference/retfound.py` | Byte-preserved deployed RETFound ViT-L/14 encoder and evaluation transform |
| `inference/automorph.py` | Shared quality gate, supervised AutoMorph child processes, vessel metrics and optional full analysis |
| `tools/` | Shared terminal/file logging and structured errors ([logging.md](logging.md)) |
| `AutoMorph/` | Fixed local upstream source with documented one-time patches ([../upstream/automorph-patches.json](../upstream/automorph-patches.json)) |
| `weights/` | Centralized runtime checkpoints ([checkpoints.md](checkpoints.md)) |
| `train/` | Offline training and evaluation utilities (`train/DR`, `train/DR_Sort`), independent of `main.py` |
| `model_temp/` | Sealed experimental archive, excluded from formal runtime dependencies |
| `tests/` | Automated workflow, model-contract, logging and documentation-snapshot tests ([../testing/testing.md](../testing/testing.md)) |

## Execution sequence

```text
configuration -> cuda -> input -> preflight -> quality (gate) -> dr -> automorph
```

1. **Self-contained root:** Paths resolve relative to the directory containing `iris_paths.py`, independent of shell working directory.
2. **Shared quality gate:** AutoMorph M0 preprocessing + M1 EyePACS quality screening runs first. Quality rejection terminates the workflow with `ERROR / QUALITY_REJECTED` before DR or vessel segmentation runs.
3. **Independent sequential analyses:** DR grading and AutoMorph vessel analysis are logically independent and run sequentially to control GPU memory. Each preserves its own preprocessing (DR reads the immutable original image copy; AutoMorph uses M0 FOV preprocessing).
4. **Fixed upstream source:** AutoMorph scripts run directly as isolated child processes with per-run working directories under `output/<run>/automorph/work/`; source files are neither copied nor AST-rewritten at runtime.
5. **Development rules & lightweight checks:** See [../../AGENTS.md](../../AGENTS.md) and [cli.md](cli.md).

## Python API & extension seams

```python
from inference import analyze_image

result = analyze_image("datasets/AutoMorph_samples/100.png", mode="core")
```

- `analyze_image()` performs no terminal prompting and opens no image viewers, making it directly reusable by a future GUI or service wrapper.
- Pass `on_progress=callback` to receive stage lifecycle updates (`RUNNING` / `COMPLETED`).
- Pass `analysis_runners` (or extend `default_analyses()` in `inference/pipeline.py`) to register additional independent analyses that accept a `RunContext` and return a structured result dictionary after the shared quality gate.
- Simultaneous GPU execution, bilateral sessions, patient reports and a graphical UI are intentionally deferred from the current release.
