# Logbook

> **IRIS** — An Integrated Retinal Interpretation System for Diabetes-Related Risk Assessment  
> **Author:** Mochi Pan  
> **Supervised by:** Yalin Zheng, Yaochun Shen, Qinkai Yu

---

## Milestone Summary

| Date | Milestone | Key Outcome |
|---|---|---|
| 2026.10.29 | Dataset reorganisation (`FundusDG_ready`) | Standardised 8 public datasets (112,575 images) by source and DR grade 0–4 |
| 2026.11.02 | DGDR training framework (`train/DR`) | Adapted GDRNet/ResNet pipeline; passed local 5-epoch `env_test` on RTX 4070 Laptop |
| 2026.11.19 | Shared path rules, RETFound & AutoMorph pilots | Fixed project-root path policy (`iris_paths.py`); verified `RETFound_dinov2_meh` and 6-stage AutoMorph reproduction |
| 2026.11.20 | `FundusDG_ready` reuse check for AutoMorph | Confirmed image format compatibility; defined pilot and expert-mask evaluation needs |
| 2026.11.29 | Data audit, `APTOS2019` eval & `DR_Sort` baseline | Verified 112,575-image integrity; quantified legacy `APTOS2019` mild→0 collapse; trained frozen-RETFound + `Linear(1024,5)` baseline (Test Macro-F1 `0.5345`, QWK `0.7598`) |
| 2026.11.30 | Formal single-image inference release | Delivered `main.py`, `inference/`, `tools/` logging/errors, one-time AutoMorph patches; passed 36 contracts and real CUDA core/full checks |
| 2026.12.01 | Repository runtime audit | Audited 1,583 repo files; confirmed 141 runtime-required files and identified 50 duplicate AutoMorph weights (~1.66 GiB) |
| 2026.12.02 | Lightweight verification & duplicate cleanup | Removed source SHA-locking and 50 duplicate `.pth` files (~1.66 GiB freed); added `--verify-weights`; preflight reduced from 1.60–2.44 s to ~0.08 s |
| 2026.12.02 | Documentation consolidation | Removed redundant backup archives; reorganised `docs/` into `project/`, `testing/`, `upstream/` + `logbook.md` |

---

## 1. Dataset Preparation & DGDR Training Pipeline

### 1.1 Dataset Reorganisation (`2026.10.29`)

- Reorganised eight public fundus datasets (**112,575 images**) under `datasets/FundusDG_ready/` by source and five-level DR grade (`0`–`4`).
- Standardised filenames (e.g., `APTOS_100012.png` for grade 1, image 12), resetting numbering within each dataset and grade.
- Preserved original filenames, labels and available patient associations in per-dataset JSON files under `rename/`; retained `manifest.json` as a compact configuration and index.

### 1.2 DR Training Scripts (`train/DR`, `2026.11.02`)

- Developed `train/DR` based on the [DGDR repository](https://github.com/chehx/DGDR), reusing and adapting its ResNet backbone, `FundusAug`, `DahLoss` and contrastive loss. Domain/class weighting statistics are computed from the selected training data.
- Standardised path handling around the IRIS project root (`D:\ProgramProject_Hub\IRIS`). Supports configurable dataset combinations, sampling fractions, train/val/test ratios, and sequential/reverse/seeded random selection while preventing known patient/source-image overlap across partitions.
- Each run creates a timestamped directory under `train/DR/records/` containing configuration, exact splits, code snapshot, device monitoring, training history, weights, predictions and evaluation metrics. Supports checkpoint resumption, standalone evaluation and inference.
- Detailed usage and module layout are documented in [upstream/dgdr.md](upstream/dgdr.md).

### 1.3 Local `env_test` Smoke Verification (`2026.11.02`)

- Configured `env_test` in `train/DR/train.json`: 1% each of APTOS, DEEPDR, FGADR, MESSIDOR and RLDR plus 0.5% of DDR (requested 70/20/10 split), plus a random 10% of IDRID for held-out-domain testing; EyePACS excluded. Used seed 42, GDRNet + randomly initialised ResNet-50, batch size 8, `224 × 224`, FP32, 5 epochs.
- Ran in `conda iris` on an RTX 4070 Laptop GPU (~8 GB VRAM; PyTorch `2.12.1+cu130`, torchvision `0.27.1+cu130`). Selected 117 train, 34 val, 20 internal-test and 52 IDRID images (all 223 passed preparation; 117 aligned training FOV masks generated).
- **Issue found & fixed:** In the first run, NumPy scalar metrics in saved checkpoints failed restricted PyTorch loading. Updated metric/checkpoint serialisation and added compatibility for existing checkpoints, then repeated the run.
- Repeated run completed 5 epochs (75 updates) in ~52 s with peak allocated VRAM ~1.59 GiB and no NaN/OOM/monitoring errors. Scores are preliminary due to tiny sample size, random init and 5 epochs.
- Record: `train/DR/records/20261102T130049.860808Z_env_test_9b2d50/`.

---

## 2. Shared Runtime Conventions & Standalone Component Pilots

### 2.1 Global Runtime Path Policy (`2026.11.19`)

- Introduced `iris_paths.py` anchoring the project root to its own directory (`D:\ProgramProject_Hub\IRIS`) so relative image, config and checkpoint paths resolve identically regardless of terminal or IDE working directory.
- Standardised generated runtime outputs under `output/<UTC timestamp>_<model name>/` via `create_run_dir()`.
- Centralised AutoMorph's 50 official checkpoints under `weights/M1_ImageQuality`, `M2_VesselSeg`, `M2_ArteryVein` and `M2_DiscCup` with a SHA256/source index ([upstream/automorph-checkpoints-index.json](upstream/automorph-checkpoints-index.json)).

### 2.2 RETFound Feature Extraction & Model Inspection (`2026.11.19`)

- Built standalone inspection scripts under `model_temp/RETFound_dinov2_meh` (later sealed as archive) based on the official [RETFound](https://github.com/rmaphoh/RETFound) and [DINOv2](https://github.com/facebookresearch/dinov2/blob/main/dinov2/layers/dino_head.py) implementations.
- Inspected `weights/DR/RETFound_dinov2_meh.pth`: contains a `teacher` state with backbone and DINO/iBOT pretraining heads; all 342 inference-backbone tensors load strictly.
- **Discrepancy noted:** Actual tensor shapes and official code confirm a `14 × 14` patch embedding (ViT-L/14), despite the supplied model-card JSON stating patch size 16. For `224 × 224` input, the `37 × 37` positional grid interpolates bicubically to `16 × 16`.
- Preserved evaluation preprocessing: RGB conversion, short-edge resize to 256, centre crop to 224, ImageNet normalisation (no FOV crop). Confirmed this checkpoint is a pretrained 1024-D feature extractor rather than a trained 5-class DR classifier.
- Verified CPU vs RTX 4070 Laptop GPU inference on `APTOS_000001.png` (`512 × 512` RGB): bitwise-identical against independent reference calculations on CPU/same-device GPU; CPU vs GPU max absolute feature difference ~`1.6e-5`. Full FP32 run (`--save-blocks --include-pretraining-heads`) took ~0.39 s inference (~10.8 s total including load/export), peak GPU memory ~1.94 GiB.

### 2.3 AutoMorph Staged Reproduction (`2026.11.19`)

- Adapted the official [AutoMorph repository](https://github.com/rmaphoh/AutoMorph) into a 6-stage reviewable CLI under `model_temp/AutoMorph` (no retraining/fine-tuning) covering M0 preprocessing, M1 image quality, M2 binary vessel, M2 artery/vein, M2 optic disc/cup + region prep, and M3 Retipy morphology.
- Adapted legacy checkpoint loading, EfficientNet init, Python 3.12 compatibility and Windows paths; isolated each model stage in subprocesses loading all 50 centralised weights. Passed 69 regression tests.
- Ran all 6 stages on the three official sample images (RTX 4070 Laptop, batch size 1, 0 workers):
  - Quality gate accepted `100.png` and `11.png`, rejected `1.png`.
  - Both eligible samples produced nonempty binary vessel and A/V masks; `100.png` produced valid disc/cup metrics, whereas `11.png` produced an empty disc/cup mask (leaving CDR and dependent regional fields explicitly unavailable — 54 missing/nonfinite cells across the two 73-column macular-centred rows).
  - Whole-array predicted vessel measurements (pixel scale `res=1`, uncalibrated; density denominator includes black background):

| Sample | Vessel Density | Fractal Dimension | Disc/Cup Status |
|---|---:|---:|---|
| `100.png` | `0.0589195714` | `1.4443980564` | Valid (`CDR_vertical = 0.3053435115`) |
| `11.png` | `0.0531004732` | `1.4665922644` | Empty mask; dependent fields unavailable |

- Retained reference run: `output/20261119T193529.867237Z_AutoMorph/`.

### 2.4 `FundusDG_ready` Reuse Assessment for AutoMorph (`2026.11.20`)

- Confirmed `datasets/FundusDG_ready` images are compatible with AutoMorph inference (DR labels are ignored by AutoMorph). Spot-checked one image from each of the 8 sources: all RGB, seven `512 × 512`, FGADR `1280 × 1280`.
- Noted that prior resampling history may affect fine-vessel detail and that formal Dice/IoU evaluation requires an expert-annotated vessel mask dataset (to be agreed with supervisor; DR grade labels cannot serve as pixel-level vessel ground truth).

---

## 3. Data Integrity Audit, Legacy DR Baseline Evaluation & `DR_Sort` Training (`2026.11.29`)

### 3.1 `FundusDG_ready` Original-vs-Reformatted Integrity Audit

To rule out data-preparation errors as a cause of severe mild-NPDR undergrading observed in earlier checks, all 112,575 images were cross-checked byte-for-byte (SHA-256) and label-by-label against `D:\ProgramProject_Hub\Fundus\FundusDG_mini` (`DOMAIN_train.txt`, `DOMAIN_crossval.txt`, original folders and MESSIDOR CSV).

| Dataset | Original Images | Reformatted Images | SHA-256 Matches | Label Errors |
|---|---:|---:|---:|---:|
| APTOS | 3,662 | 3,662 | 3,662 | 0 |
| DDR | 12,521 | 12,521 | 12,521 | 0 |
| DEEPDR | 2,000 | 2,000 | 2,000 | 0 |
| EYEPACS | 88,697 | 88,697 | 88,697 | 0 |
| FGADR | 1,842 | 1,842 | 1,842 | 0 |
| IDRID | 516 | 516 | 516 | 0 |
| MESSIDOR | 1,744 | 1,744 | 1,744 | 0 |
| RLDR | 1,593 | 1,593 | 1,593 | 0 |
| **Total** | **112,575** | **112,575** | **112,575** | **0** |

- **Conclusion:** 0 missing images, 0 unknown files, 0 byte modifications, 0 label errors, 0 JSON/directory mismatches. Mild→0 errors were not caused by renaming or directory reorganisation.
- **Pre-existing upstream dataset anomalies documented (preserved verbatim):**
  1. **IDRID** contains 3 cross-grade byte-identical pairs (6 files: `nodr/IDRiD_118.jpg = severe_npdr/IDRiD_064.jpg`, `mild_npdr/IDRiD_021.jpg = moderate_npdr/IDRiD_391.jpg`, `severe_npdr/IDRiD_327.jpg = pdr/IDRiD_028.jpg`) plus 3 same-grade duplicates.
  2. **RLDR & EyePACS** share all 1,593 original image IDs across different image files (all 1,593 SHA-256 hashes differ), with 640 differing DR grade labels.
  3. **MESSIDOR** upstream root held 1,744 byte-identical duplicate copies of its nested `preprocess/` directory.
  4. **Legacy split files:** 30 TXT files in `ready/splits/` retain original filenames and cannot be used directly after renaming (`train/DR/data.py` loads `manifest.json` + `rename/*.json` instead).
- Artifacts: `output/20261129T185405.246498Z_FundusDG_original_reformat_audit/`.

### 3.2 Stratified Evaluation of Legacy `APTOS2019.pth` Checkpoint

Evaluated the downloaded `weights/DR/APTOS2019.pth` checkpoint on a stratified multi-source sample (up to 100 images/grade/source, full IDRID, seed `20261129`, global dedup of known patients/source IDs/exact bytes; **3,804 images**, 0 load failures).

| Source / Subset | N | Accuracy | Macro-F1 | QWK | Mild N | Mild Recall | Mild → 0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| APTOS *(diagnostic; potential train overlap)* | 500 | 57.4% | 0.5478 | — | 100 | 32.0% | 6.0% |
| IDRID | 507 | 53.5% | 0.4057 | — | 23 | 39.1% | 56.5% |
| DDR | 500 | 42.8% | 0.3766 | — | 100 | 2.0% | 89.0% |
| MESSIDOR | 410 | 39.0% | 0.3327 | — | 100 | 0.0% | 87.0% |
| RLDR | 451 | 37.5% | 0.3094 | — | 100 | 4.0% | 79.0% |
| EYEPACS | 500 | 35.6% | 0.2990 | — | 100 | 2.0% | 86.0% |
| DEEPDR | 436 | 36.9% | 0.2882 | — | 100 | 1.0% | 86.0% |
| FGADR | 500 | 27.4% | 0.2053 | — | 100 | 0.0% | 93.0% |
| **All stratified** | **3,804** | **41.5%** | **0.3526** | **0.6218** | **723** | **6.9%** *(5.3–9.0%)* | **74.6%** *(71.3–77.6%)* |
| **Non-APTOS sources** | **3,304** | **39.0%** | **0.3239** | **0.6002** | **623** | **2.9%** *(1.8–4.5%)* | **85.6%** *(82.6–88.1%)* |
| **Excl. APTOS / EyePACS / RLDR** | **2,353** | **40.1%** | **0.3269** | **0.5993** | **423** | **2.8%** *(1.6–4.9%)* | **87.0%** *(83.5–89.9%)* |

- **Findings & caveats:** Outside APTOS, `APTOS2019.pth` collapsed on mild NPDR (2.8–2.9% recall; 85.6–87.0% misclassified as grade 0). Output class order `0`–`4` is assumed (not stored in the checkpoint); post-hoc permutation checks (`[0,2,3,1,4]` 1,326 vs 1,290 correct) are diagnostic only. This severe cross-domain mild→0 failure motivated training a controlled linear-probe baseline.
- Artifacts: `output/20261129T182541.478424Z_RETFound_APTOS2019_stratified_eval/`.

### 3.3 `DR_Sort` Linear-Probe Training & Head-to-Head Assessment

- Built `train/DR_Sort` using frozen `RETFound_dinov2_meh` 1024-D CLS features + supervised `Linear(1024, 5)` (5,125 trainable parameters). Extracted features for 21,769 images across 5 sources (APTOS, DDR, DEEPDR, FGADR, MESSIDOR; IDRID, RLDR and EYEPACS excluded).
- Before splitting, automatically excluded 192 same-label exact duplicates and 38 conflicting-label duplicates. Remaining **21,539 images** formed **15,077 train / 4,308 val / 2,154 test** splits with zero cross-split leakage across IDs, known patient/source IDs, SHA-256 hashes or split groups (unknown patient IDs remain a limitation: train 12,399 / val 3,543 / test 1,771).
- Trained with AdamW, training-only feature standardisation and domain/class loss balancing. Validation Macro-F1 selected **epoch 30** (`best.pth`); early-stopped at epoch 40 (`patience = 10`). Train / val / test Macro-F1: `0.6719 / 0.5259 / 0.5345`.
- **Head-to-head on the same 2,154 held-out test images (`new` epoch-30 linear head vs `old` `APTOS2019.pth`):**

| Source | Model | N | Accuracy | Macro-F1 | QWK | Mild N | Mild Correct (Recall) | Mild → 0 | Mild Precision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All (5 sources)** | **new** | 2,154 | 61.61% | **0.5345** | **0.7598** | 170 | **75 (44.12%)** | **41 (24.12%)** | 18.34% |
| All (5 sources) | old* | 2,154 | 65.09% | 0.4285 | 0.6473 | 170 | 16 (9.41%) | 117 (68.82%) | 36.36% |
| **Non-APTOS (4 sources)** | **new** | 1,799 | 60.26% | **0.5374** | **0.7505** | 135 | **60 (44.44%)** | **39 (28.89%)** | **16.71%** |
| Non-APTOS (4 sources) | old* | 1,799 | 61.20% | 0.3765 | 0.6031 | 135 | 1 (0.74%) | 117 (86.67%) | 3.85% |
| APTOS | new / old* | 355 | 68.45% / 84.79% | 0.5068 / 0.6402 | 0.8032 / 0.9034 | 35 | 15 / 15 (42.86%) | 2 / 0 | 30.00% / 83.33% |
| DDR | new / old* | 1,242 | 60.14% / 69.40% | **0.4688** / 0.4297 | **0.7302** / 0.6323 | 63 | **32** / 0 | **21** / 57 | **12.26%** / 0.00% |
| DEEPDR | new / old* | 200 | **57.50%** / 48.50% | **0.4787** / 0.2854 | **0.7080** / 0.6704 | 24 | **7** / 1 | **9** / 15 | **20.00%** / 12.50% |
| FGADR | new / old* | 183 | **62.30%** / 18.03% | **0.5463** / 0.1709 | **0.7573** / 0.3257 | 21 | **11** / 0 | **2** / 20 | **35.48%** / 0.00% |
| MESSIDOR | new / old* | 174 | 62.07% / 62.64% | **0.4884** / 0.3293 | **0.6579** / 0.5326 | 27 | **10** / 0 | **7** / 25 | **31.25%** / 0.00% |

*\*`old` uses assumed `0`–`4` class ordering and APTOS images may overlap its upstream task training.*

- **Why `DR_Sort` outperforms the legacy `APTOS2019` checkpoint (evidence from the comparison above):**
  1. **Substantially higher balanced multi-class and ordinal grading scores (Macro-F1 & QWK):** Across all 2,154 test images, Macro-F1 rose by **+0.1060** (`0.4285 → 0.5345`) and QWK — the standard ordinal DR metric that penalises large severity-grade errors — rose by **+0.1125** (`0.6473 → 0.7598`).
  2. **Much stronger performance outside APTOS (eliminating potential train-set overlap bias):** On the 1,799 non-APTOS test images, Macro-F1 improved by **+0.1609** (`0.3765 → 0.5374`) and QWK by **+0.1474** (`0.6031 → 0.7505`). Every single non-APTOS dataset (`DDR`, `DEEPDR`, `FGADR`, `MESSIDOR`) improved in both Macro-F1 and QWK — most strikingly on `FGADR` (Macro-F1 `0.1709 → 0.5463`, QWK `0.3257 → 0.7573`, Accuracy `18.03% → 62.30%`).
  3. **Elimination of the mild-NPDR collapse:** On non-APTOS sources (`n = 135` mild cases), the legacy `APTOS2019` checkpoint effectively failed to detect mild NPDR at all (`1/135 = 0.74%` recall — `0/63` on DDR, `0/21` on FGADR, `0/27` on MESSIDOR — with `86.67%` misclassified as grade 0). `DR_Sort` raised non-APTOS mild recall to **44.44% (`60/135`)**, cut `mild → 0` under-grading from **86.67% to 28.89%**, and simultaneously improved non-APTOS mild precision from **3.85% to 16.71%**.
  4. **Interpretation of the slightly lower raw Accuracy (`65.09% → 61.61%`):** The legacy model's higher overall accuracy is confounded by (a) strong grade-0 dominance (`999/2,154 = 46.4%`), where defaulting predictions to grade 0 inflates accuracy while missing disease, and (b) its anomalously high APTOS accuracy (`84.79%` vs `68.45%`), where APTOS test images may overlap its upstream training set. Excluding APTOS, raw accuracy is nearly identical (`61.20%` vs `60.26%`), while `DR_Sort` is decisively stronger on Macro-F1, QWK and mild-NPDR detection.
  5. **Explicit class contract & provenance:** Unlike `APTOS2019.pth` (whose `0`–`4` label order had to be assumed), `DR_Sort` stores an explicit `class_to_label` mapping, standardisation tensors and feature signature verified at runtime.
- **Known remaining limitations of the `new` baseline:**
  - Across the 170 mild-NPDR test images, predicted grades 0/1/2/3/4 were `41 / 75 / 40 / 9 / 5`.
  - Overall mild precision remains low (`75 / 409 = 18.34%`): among 999 grade-0 test images, 188 (18.82%) were predicted as mild and 257 (25.73%) as non-zero (compared to 1.40% and 6.31% for `old`).
  - Within-source holdout only; unseen-domain evaluation and clinical re-annotation have not been performed.
- **Fresh-image inference consistency check:** Recomputed 270 images (269 test images including all 170 mild cases + `DEEPDR_100019`): `270/270` matched saved predictions (max probability diff `1.58e-6`). Note `DEEPDR_100019` belongs to training and is not independent test evidence.
- **Decision:** Adopted epoch-30 `best.pth` as the current **framework-development baseline**, keeping the DR module replaceable while building the integrated system.
- Artifacts: `output/DR_Sort/20261129T213408.520017Z_DR_Sort_train/summary.json`, `output/DR_Sort/20261129T213924.136571Z_DR_Sort_assessment/`, and [upstream/dgdr.md](upstream/dgdr.md).

---

## 4. Formal System Integration & Engineering Refinements

### 4.1 First-Release Single-Image Inference Integration (`2026.11.30`)

- Implemented the project-wide shared logging and structured error package under `tools/` (`log_output.py`, `log_save.py`, `errors.py`): dual-destination logging (`output/logs/iris.log` INFO+ and per-run `run.log` DEBUG+ with child stdout/stderr capture), process-safe Windows file locking, structured terminal errors without raw tracebacks (full tracebacks retained in log files). Passed 18 initial logging contract tests.
- Delivered the formal Windows/CUDA single-image workflow: thin `main.py`, `config.json`, `deployment_manifest.json`, and shallow `inference/` package (`cli.py`, `pipeline.py`, `results.py`, `dr.py`, `retfound.py`, `automorph.py`), exposing `analyze_image()` decoupled from CLI prompting for future GUI reuse.
- **Architecture decisions enforced:**
  - AutoMorph quality screening serves as a shared global gate; rejection stops DR and downstream vessel analysis with `ERROR / QUALITY_REJECTED`.
  - DR grading and AutoMorph execute sequentially as logically independent analyses on the same original image, each retaining its own preprocessing. Core mode is default; full AutoMorph (`--full`) is explicit.
  - Migrated the byte-identical RETFound encoder (`inference/retfound.py`) and copied epoch-30 head to `weights/DR/DR_Sort_linear5.pth`; sealed `model_temp/` with zero formal runtime dependencies.
  - Applied documented one-time compatibility patches to `AutoMorph/` ([upstream/automorph-patches.json](upstream/automorph-patches.json)), eliminating per-run source copying and AST rewriting.
- **Verification:** 36 automated contracts passed; isolated self-contained payload launched from an unrelated working directory passed real CUDA core/full runs (`100.png` core ~35 s, full ~76–93 s; `11.png` full retained empty disc/cup warnings; `1.png` triggered `QUALITY_REJECTED`; hidden CUDA triggered `CUDA_UNAVAILABLE`). Binary, A/V and disc/cup masks and finite measurements matched the 11-19 reference exactly; 5-grade DR migration check preserved all grades with max score diff `1.61e-6`.
- Record: [testing/integration.md](testing/integration.md) and [testing/integration.json](testing/integration.json). Patient reports (DeepSeek), GUI and bilateral sessions remain deferred.

### 4.2 Repository Runtime Audit (`2026.12.01`)

- Conducted a read-only runtime relevance audit across 1,583 files under `D:\ProgramProject_Hub\IRIS` (excluding `docs/` and `datasets/`):
  - Confirmed **141 runtime-required files** (3.16 GiB: 52 weights, 87 source/resource files, 2 configs) with 0 missing paths and 0 hash mismatches.
  - Identified **1,442 non-runtime files**, including **50 duplicate AutoMorph `.pth` checkpoints** inside `AutoMorph/` (`1,785,043,294 bytes` ≈ 1.66 GiB) proven SHA-256 identical to `weights/`, legacy `weights/DR/APTOS2019.pth` (~3.47 GiB), and historical backup/run directories.

### 4.3 Lightweight Verification Refactor & Duplicate Weight Cleanup (`2026.12.02`)

- **Problems identified during engineering review:**
  1. `deployment_manifest.json` (schema 1, 33,326 bytes) SHA-256 locked all 87 application `.py`/config files and re-hashed 2–3.16 GiB of checkpoints on every single inference call. Any ordinary code edit caused `SOURCE_INTEGRITY_FAILED`, and preflight disk hashing added unnecessary startup overhead (~1.60 s core / ~2.44 s full).
  2. The 50 verified-duplicate AutoMorph `.pth` copies inside `AutoMorph/` created clutter and wasted ~1.66 GiB of disk space.
  3. Missing third-party Python packages needed explicit `DEPENDENCY_MISSING` diagnostics distinct from CUDA initialisation failures.
- **Changes implemented:**
  1. Upgraded `config.json` and `deployment_manifest.json` to **schema 2** (manifest reduced from 33,326 to 15,346 bytes): moved DR `encoder` and `head` paths into `config.json`, removed application source-file SHA locking (tracked via Git), and retained expected checkpoint sizes/hashes and historical DR training provenance.
  2. Normal inference now performs fast path/existence/size/count checks plus DR head SHA-256 and full DR feature-contract validation (preflight dropped to **0.076 s core / 0.078 s full**), explicitly recording `weight_integrity: "partial"` (`verified` vs `not_checked`).
  3. Added standalone CPU-only `python -B -X utf8 main.py --verify-weights` to verify all 52 checkpoints without an input image or CUDA (`output/<timestamp>_IRIS_Verify/result.json`), plus explicit `DEPENDENCY_MISSING` reporting for missing packages.
  4. Removed the 50 verified-duplicate `.pth` files from `AutoMorph/` (`1,785,043,294 bytes` freed) while keeping all centralised checkpoints under `weights/` untouched.
- **Verification:** All unit tests passed (59 passed); `--verify-weights` passed without CUDA; real CUDA core (`output/20261202T010245.794653Z_IRIS`) and full (`output/20261202T010318.226811Z_IRIS`) runs matched previous baselines with `0.0` score difference and exact masks/tables.
- Record: [testing/optimization-20261202.md](testing/optimization-20261202.md) and [testing/optimization-20261202.json](testing/optimization-20261202.json).

### 4.4 Documentation Consolidation & Cleanup (`2026.12.02`)

- **Problems identified:**
  1. An earlier documentation centralisation pass collected 31 historical backup and snapshot Markdown files into `docs/archive/` (already preserved in Git), added a 461-line `documentation_inventory.json`, and split short guides across 10 fragmented subdirectories.
  2. Identical lightweight-verification policy text was duplicated across six separate documents, and `AGENTS.md` / `LICENSE` had been relocated out of project root.
  3. Separate `docs/environment/` files duplicated project-root `requirements.txt`, while `docs/history/reports/` nested historical report/HTML files under deep `output/` mirror paths.
- **Changes implemented:**
  1. Restored `AGENTS.md` and `LICENSE` (Apache 2.0) to project root alongside `README.md` and `requirements.txt` (with no additional prose docs at root).
  2. Removed backup-only `docs/archive/`, `docs/documentation_inventory.json`, redundant `docs/README.md`, `docs/environment/`, and legacy 11-19 preview HTMLs.
  3. Integrated all three 2026-11-29 evaluation/audit reports directly into this logbook with full metrics tables and links to underlying `output/` artifacts.
  4. Reorganised `docs/` into three focused groups plus `docs/logbook.md`: `project/` (formal IRIS runtime), `testing/` (test suite & verification evidence), and `upstream/` (concise DGDR, AutoMorph and RETFound references + Retipy GPL-3.0 license).
