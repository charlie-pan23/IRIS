# Running IRIS (CLI & Results)

Local DR grading and retinal vessel analysis for one standard colour fundus photograph. The current release targets Windows, Python 3.12 (`conda iris`) and an available NVIDIA CUDA GPU. Patient explanations/reports, a graphical UI and bilateral sessions remain deferred.

## Usage

```powershell
conda activate iris
python -B -X utf8 main.py
```

The program prompts for one image path, runs quality screening, DR grading and core vessel analysis, prints the summary and output location, then exits. Quality rejection, unavailable CUDA or any execution failure produces `ERROR` with structured terminal diagnostics; full Python tracebacks are retained in the log files.

An image path can also be supplied directly. Relative image and configuration paths resolve from the IRIS project root:

```powershell
python -B -X utf8 main.py --image "datasets/AutoMorph_samples/100.png"
python -B -X utf8 main.py --image "D:\MyImages\eye.jpg" --full
```

- **Core mode (default, `--mode core`):** shared quality gate, five-class DR grading, binary vessel mask, vessel density and fractal dimension.
- **Full mode (`--full` or `--mode full`):** adds artery/vein segmentation, optic disc/cup segmentation and whole-image/regional morphology measurements. Supplementary measurements unavailable after normal execution are marked explicitly as warnings while valid core results are retained. Execution exceptions in any requested stage produce overall `ERROR` with completed artifacts preserved.
- **Pixel scale (`--pixel-size-mm`):** optional known original-image mm/pixel for full mode. Without it, raw CSVs are preserved for reproducibility, physical widths/sizes/calibres remain uncalibrated, and `physical_measurements_calibrated` is `false`.
- **Device selection (`--device`):** defaults to `cuda:0` from `config.json`. CUDA is required; there is no silent CPU fallback. Target input is a directly exported standard colour fundus photograph (ultra-widefield images and device screenshots are not validated).

See `python main.py --help` for all options.

## Checkpoint verification

```powershell
python -B -X utf8 main.py --verify-weights
```

Verifies existence, registered byte sizes and SHA-256 digests of all 52 centralized checkpoints without requiring an image, model imports or CUDA. Writes a structured report to `output/<UTC timestamp>_IRIS_Verify/result.json`.

Normal inference performs lightweight checks on selected checkpoints (paths, existence, exact byte sizes and counts), hashes the small DR linear head, and enforces the full DR feature/preprocessing/label contract. Because large checkpoints are not re-hashed on every run, `integrity.weight_integrity` is recorded as `partial` (`verified` for the DR head, `not_checked` with `actual_sha256=null` for large weights). Run `--verify-weights` after installation, checkpoint updates and before formal evaluation.

## Results

```text
output/<UTC timestamp>_IRIS/
    result.json                    Overall status, input identity, quality, analyses and errors
    run.log                        Complete run log, including child-process output
    input/                         Byte-for-byte copy of the original image
    quality.json
    dr/classification.json         Grade, English label, five class scores and model identity
    dr/features.npy
    automorph/vessels.json
    automorph/vessel_overlay.png
    automorph/Results/              Upstream-format masks, geometry, tables and intermediates
    automorph/work/                 Per-stage child working directories and temporary files
```

The project-level log is `output/logs/iris.log`. Artifact paths in `result.json` are relative to the run directory. `status` is `RUNNING`, `COMPLETED` or `ERROR`; exit code is `0` on `COMPLETED` and `1` otherwise.

### DR grade order

| Grade | Machine class | Label |
|---:|---|---|
| 0 | `nodr` | No DR |
| 1 | `mild_npdr` | Mild non-proliferative DR |
| 2 | `moderate_npdr` | Moderate non-proliferative DR |
| 3 | `severe_npdr` | Severe non-proliferative DR |
| 4 | `pdr` | Proliferative DR |

### Measurement & interpretation notes

- **Vessel density:** fraction of vessel pixels over the entire processed `binary_process` array (**the denominator includes the black background**).
- **Fractal dimension:** AutoMorph's partially occupied box-counting definition.
- **Overlays:** nearest-neighbour mask resizing in overlays is for visual display only.
- **DR scores:** softmax class scores from the epoch-30 frozen RETFound + `Linear(1024, 5)` development baseline — not calibrated clinical risk probabilities. Known grading limitations are documented in [../logbook.md](../logbook.md).
