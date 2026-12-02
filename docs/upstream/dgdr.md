# DGDR & DR_Sort Training Tools (`train/`)

Offline DR grading training utilities independent of formal inference (`main.py`). All relative paths resolve from the IRIS root via `iris_paths.py`, and records write under `output/`.

---

## 1. `train/DR` — DGDR / ResNet Training Framework

Adapted from [chehx/DGDR](https://github.com/chehx/DGDR) (Che et al., *Towards Generalizable Diabetic Retinopathy Grading in Unseen Domains*, MICCAI 2023).

### Upstream attribution (`train/DR/gdrnet/`)

- `resnet.py`: reused from `modeling/resnet.py`.
- `fundusaug.py`: reused from `dataset/fundusaug.py` (credits [HzFu/EyeQ_Enhancement](https://github.com/HzFu/EyeQ_Enhancement)); device follows input tensor, integer random bounds fixed for Python 3.12.
- `contrastive.py`: `SupConLoss` from `modeling/losses.py` (credits [HobbitLong/SupContrast](https://github.com/HobbitLong/SupContrast)); input device respected, log denominator clamped.
- `fov.py`: FOV detection extracted from `GDRBench/codes/rvsize.ipynb`.
- `algorithms.py` & `losses.py`: ERM/GDRNet training paths adapted to compute domain/class statistics dynamically from the active training split instead of hard-coded tables.

*Note:* IRIS uses renamed datasets, configurable sampling, known-patient grouping, validation macro-F1 selection and final-only held-out evaluation; results are not directly equivalent to the paper's fixed-split benchmark.

### Commands

```powershell
conda activate iris
python -m train.DR.prepare --check-only                                          # Inspect split counts without writing
python -m train.DR.main                                                          # Run train/DR/train.json (default: env_test)
python -m train.DR.prepare                                                       # Prepare frozen split & FOV masks only
python -m train.DR.main --prepared-record "output/<preparation-record>"          # Train from prepared split
python -m train.DR.main --resume "output/<record>/checkpoints/last.pt"           # Resume into a new record
python -m train.DR.evaluate --checkpoint "output/<record>/checkpoints/best.pt"   # Re-evaluate saved partitions
python -m train.DR.predict --checkpoint "output/<record>/checkpoints/best.pt" --input "datasets/example.png" [--raw]
```

- Uses `manifest.json` and `rename/*.json` (never legacy split TXT files); prevents known patient/source-image overlap across train/val/test/OOD partitions (including EyePACS/RLDR links).
- Default `train.json` is `env_test` (small 5-epoch randomly initialised ResNet-50 smoke check requiring CUDA). Each run writes `output/<UTC timestamp>_GDRNet/` (or `_ERM/`) with splits, FOV masks, checkpoints (`best.pt`, `last.pt`, `best_model.pth`, `best_classifier.pth`), metrics, TensorBoard logs and code snapshot.

---

## 2. `train/DR_Sort` — Frozen RETFound + Five-Class Linear Probe

Freezes local `RETFound_dinov2_meh.pth` (ViT-L/14, 1024-D CLS features) and trains a `Linear(1024, 5)` head (5,125 trainable parameters). Produces the current formal development baseline (epoch-30 `best.pth`, copied to `weights/DR/DR_Sort_linear5.pth`; see [../logbook.md](../logbook.md) for full metrics and baseline comparison).

### Commands

```powershell
conda activate iris
python -B -m train.DR_Sort.prepare                                               # Cache float32 N×1024 features under datasets/FundusDG_ready/vectors/
python -B -m train.DR_Sort.train                                                 # Train linear head (default config: train/DR_Sort/config.json)
python -B -m train.DR_Sort.evaluate --checkpoint "output/DR_Sort/<RUN>/best.pth" --partition test
python -B -m train.DR_Sort.predict --checkpoint "output/DR_Sort/<RUN>/best.pth" --image "datasets/FundusDG_ready/images/APTOS/nodr/APTOS_000001.png" --device cuda:0
```

### Key design & data protocol

- **Default datasets:** APTOS, DDR, DEEPDR, FGADR and MESSIDOR (`21,769` images before dedup; IDRID, RLDR and EYEPACS excluded). Known patient IDs, source IDs and exact SHA-256 hashes are grouped before deduplication (excluding conflicting-label duplicates and keeping one deterministic copy of same-grade duplicates), then split ~70/20/10 with seed `20261129`.
- **Feature cache (`datasets/FundusDG_ready/vectors/`):** Stores per-dataset/grade `features.npy` (`float32`, `N × 1024`) and `index.json`, pinned by weight/code/preprocessing/library fingerprints and SHA-256 checksums. Re-running `prepare` resumes unfinished rows; `.prepare.lock` prevents concurrent writes.
- **Training:** AdamW (`lr=0.001`, `weight_decay=0.001`, batch size `256`, max `50` epochs, patience `10`), train-only feature standardisation, `domain_class` balancing, validation Macro-F1 selection (tie-broken by validation cross-entropy).
- **Outputs:** `output/DR_Sort/<UTC timestamp>_DR_Sort_train/` containing `best.pth` (head + normaliser + class map + partition IDs + cache signatures), `last.pth`, per-partition metrics, confusion matrices and `summary.json`.
