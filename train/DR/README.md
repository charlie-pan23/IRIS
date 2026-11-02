# IRIS DR training

All relative paths are resolved from the IRIS project root. On this computer it is `D:\ProgramProject_Hub\IRIS`. The root is inferred from the installed module location, so copying the whole IRIS project to a server preserves the same convention.

## Environment test configuration

The supplied `train.json` is named and annotated `env_test`:

- Sample 1% of APTOS, DEEPDR, FGADR, MESSIDOR and RLDR.
- Sample 0.5% of DDR.
- Split each selected source pool into 70% training, 20% validation and 10% internal testing.
- Independently sample 10% of IDRID for held-out-domain testing (`ood_test`). IDRID never enters training or model selection.
- Use seeded random sampling, GDRNet/ResNet-50, batch size 8 and five epochs.
- Require CUDA instead of silently falling back to CPU.
- Initialize randomly to avoid pretrained-weight downloads on an offline server. This checks the training pipeline and devices; it is not a model-quality benchmark. Set `model.initialization` to `imagenet` for a subsequent ImageNet-initialized experiment. First use then needs the upstream ResNet weights in the PyTorch cache or an internet connection.

The fraction selects a candidate pool before the 7:2:1 split. Patient groups are indivisible, so actual counts can differ slightly from requested counts. Small partitions may lack one or more grades; the AUC is then recorded as unavailable, while macro-F1 always uses the fixed five-grade label set.

## Commands

Run these from the IRIS project root after activating `conda activate iris`.

Inspect the configuration and exact split counts without training, creating a record, preparing masks or downloading weights:

```powershell
python -m train.DR.prepare --check-only
```

Start the configured experiment:

```powershell
python -m train.DR.main
```

Alternatively, IDEs can execute `D:\ProgramProject_Hub\IRIS\train\DR\main.py` directly. Relative paths still resolve from IRIS.

Prepare data separately, then use the printed record path to start training with that frozen split:

The preparation record's configuration is reused as well; changing `train.json` does not alter an existing prepared experiment. `--device` can override its execution device.

```powershell
python -m train.DR.prepare
python -m train.DR.main --prepared-record "train/DR/records/<preparation-record>"
```

Resume an interrupted experiment. A new timestamped record is created, and the old record remains unchanged. The original configuration and split are reused; `--config` does not change resumed experiments.

```powershell
python -m train.DR.main --resume "train/DR/records/<record>/checkpoints/last.pt"
```

Re-evaluate the selected model:

```powershell
python -m train.DR.evaluate --checkpoint "train/DR/records/<record>/checkpoints/best.pt"
```

If training completed its epochs but stopped while reloading `best.pt`, use this evaluation command instead of starting training again. Evaluation creates a new timestamped record linked to the original checkpoint. The failed training record is retained as history.

New checkpoints normalize NumPy scalar metadata to native Python values. Earlier IRIS checkpoints containing NumPy metric scalars are supported through a scoped compatibility allowlist while retaining `weights_only=True`. The loader does not rewrite existing checkpoint files.

Predict an already prepared image or a folder of images:

```powershell
python -m train.DR.predict --checkpoint "train/DR/records/<record>/checkpoints/best.pt" --input "datasets/example.png"
```

For a new raw photograph, add `--raw` to apply FOV detection, cropping, square padding and 512-pixel resizing. Do not use `--raw` on already prepared dataset images.

Use `--device cpu` or `--device cuda:0` to override the execution device. Model inference automatically disables ImageNet initialization and loads the selected trained checkpoint.

## Sampling and separation

Each dataset has `fraction`, `role`, optional `sampling`, and optional `split` settings. `sampling` is `sequential`, `reverse` or `random`. Unspecified settings inherit `data.sampling` and `data.split`. Fractions are evaluated after overlap exclusions. Set a fraction to zero or omit a dataset to disable it. All datasets may be configured as sources. A source split such as `train=1, val=0, test=0` is allowed, but cannot support validation-based model selection on its own.

Sampling operates on known patient groups while approximating class proportions. Ordered modes prioritize earlier/later renamed IDs within the class-aware selection process. Random mode uses a fixed per-dataset seed derived from the experiment seed. DataLoader batch shuffling is independent of the selection mode.

Sequential/reverse selections are stored as exact consecutive ID ranges. Gaps result in multiple ranges; a single minimum/maximum pair would incorrectly include excluded samples. Random selections store explicit selected IDs. All modes are checked for sample, known patient and known source-image overlap across train, val, test and ood_test.

Known patient and source-image links are joined across active datasets before sampling. Held-out-only datasets are processed first; other datasets follow configuration order. A selected connected patient group is retained in only one dataset, and conflicting later copies are excluded and recorded. This prevents EyePACS/RLDR leakage. Patient IDs missing from the metadata cannot be reconstructed or certified independent.

Splits are generated once per new experiment, not once per epoch. Saved inventory SHA-256 hashes prevent silently replaying a split against modified metadata. Images and source metadata remain in the dataset directory; the records do not duplicate the original dataset. Keep the metadata and images when moving records to a server. This implementation verifies metadata identity and checks image availability/decodability, not cryptographic identity of every image's pixels.

## Training and records

`records/<UTC timestamp>_<experiment>_<short ID>/` contains:

- `run.json`: status, timing, ancestry, selected epoch and final metrics.
- `config.json`, `environment.json`, `code_snapshot/`: resolved settings, package/GPU information and source copies with hashes.
- `data/splits.json`, `summary.json`, `exclusions.json`: exact selections, class counts, achieved proportions, grouping checks and exclusions.
- `data/fov_masks/`, `mask_paths.json`, `preprocessing.json`: generated training FOV masks and preparation results. Masks share the current image coordinates and do not recrop existing images.
- `checkpoints/best.pt`, `last.pt`: model, optimizer, scheduler, method buffers, epoch, random states, history and split fingerprint. Completed runs additionally export `best_model.pth` and `best_classifier.pth` for compatibility with the original two-file inference convention.
- `logs/run.log`, `steps.jsonl`, `devices.jsonl`: progress, losses, gradient norms, iteration timing, PyTorch CUDA memory, host/process memory and available NVIDIA device statistics.
- `logs/exception.txt`: failure/interruption details when applicable. Failed runs are retained.
- `history.csv`, `history.json`, `figures/`, `tensorboard/`: epoch data, learning curves, mask previews and TensorBoard events.
- `evaluation/`: validation predictions and metrics for each evaluated epoch; final train/val/internal-test/OOD metrics and predictions for the selected model, with per-dataset confusion matrices.

Validation macro-F1 selects `best.pt`. Test and OOD predictions are generated only after selection. If no validation data exist, `best.pt` tracks the last epoch and the record explicitly says that no validation-based selection was performed. The GDRNet alpha follows the original epoch-based schedule; an interrupted run resumes at the next epoch after its latest completed checkpoint. Work from an incomplete epoch is repeated.

Device monitoring uses standard system interfaces, PyTorch and optional `nvidia-smi`. It does not require psutil. NVIDIA logs include all physical devices with UUIDs because CUDA-visible indices may be remapped. CPU process percentage is summed across logical cores and can exceed 100%. A CUDA out-of-memory or nonfinite loss/gradient stops the run with an error record rather than silently changing the batch size or algorithm.

For closer numerical replay use the same software, device, worker count and data. Checkpoints preserve randomness, but portability between devices and nondeterministic kernels does not imply bitwise identical training.
