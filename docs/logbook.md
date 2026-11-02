# Logbook
> IRIS -- An Integrated Retinal Interpretation System for Diabetes‐Related Risk Assessment
> Mochi Pan
> Supervised by Yalin Zheng, Yaochun Shen, Qinkai Yu

## DGDR
### Datasets
#### Reformat (2026.10.29)

- Reorganised eight datasets (112,575 images) by source and DR grade (0–4).
- Standardised filenames, e.g. `APTOS_100012.png` (grade 1, image 12), with numbering reset within each dataset and grade.
- Preserved original filenames, labels and available patient associations in per-dataset JSON files under `rename/`; kept `manifest.json` as a compact configuration and index.

### DR grading training
#### DR training scripts (2026.11.02)

- Developed the DR model training scripts under `train/DR`, based on the [DGDR repository](https://github.com/chehx/DGDR). Reused and adapted its ResNet backbone, FundusAug, DahLoss and contrastive loss implementations. Domain/class weighting statistics are calculated from the selected training data.
- Standardised execution around the IRIS project root, `D:\ProgramProject_Hub\IRIS`. The module supports configurable combinations of the indexed datasets, per-dataset sampling fractions, train/validation/test ratios, and sequential, reverse or seeded random selection. Available patient/source-image identities are used to prevent known overlap between partitions.
- Ordered selections are recorded as consecutive ID ranges; random selections retain the exact selected IDs. Each training attempt creates a timestamped directory in `records`, containing its configuration, dataset selections, code snapshot, device monitoring, training history, weights, predictions and evaluation results. Checkpoint resumption, separate evaluation and image inference are also supported.
- Current directory structure and script purposes:

```text
train/DR/
|-- __init__.py       # Package definition
|-- .gitignore        # Exclude generated records and caches from Git
|-- README.md         # Configuration and execution instructions
|-- train.json        # Dataset selection and training properties
|-- config.py         # Validate settings and resolve project-root paths
|-- prepare.py        # Data preparation entry and split-only inspection
|-- data.py           # Load indices, group patients and create/replay splits
|-- dataset.py        # PyTorch datasets, transforms and DataLoaders
|-- preprocess.py     # Generate FOV masks and prepare new raw images
|-- main.py           # Training entry, prepared-run selection and resumption
|-- engine.py         # Training loop, checkpoints and final evaluation
|-- metrics.py        # Classification metrics, predictions and plots
|-- evaluate.py       # Evaluate a checkpoint on its frozen data partitions
|-- predict.py        # Predict grades for an image or directory
|-- recording.py      # Timestamped records and environment/device monitoring
|-- gdrnet/
|   |-- __init__.py   # GDRNet package definition
|   |-- resnet.py     # ResNet feature extractor
|   |-- algorithms.py # ERM/GDRNet model and training-loss assembly
|   |-- fundusaug.py  # Fundus-specific image augmentation
|   |-- losses.py     # DahLoss and dynamic domain/class weighting
|   |-- contrastive.py # Contrastive loss calculation
|   |-- fov.py        # FOV detection extracted from the original notebook
|   `-- UPSTREAM.md   # Reused code sources and adaptation notes
`-- records/          # Generated training/evaluation/inference records
```

#### env_test training configuration (2026.11.02)

- Created the `env_test` training configuration in `train/DR/train.json` to check environment dependencies, device operation and the complete data preparation, training, checkpoint and evaluation workflow. It is intended for local checks and later repetition on the allocated server.
- Selected 1% each of APTOS, DEEPDR, FGADR, MESSIDOR and RLDR, plus 0.5% of DDR. Each selected source pool uses a requested 70% training, 20% validation and 10% internal-test split. A separate random 10% of IDRID is reserved for held-out-domain testing; EyePACS is excluded.
- Used seeded random sampling (seed 42), GDRNet with ResNet-50, random initialization, batch size 8, 224 x 224 input, FP32 and five epochs. Random initialization allows the server check to run without downloading ImageNet weights. Validation macro-F1 selects the best checkpoint; internal and held-out-domain tests run after selection.

#### Local test (2026.11.02)

- Ran `env_test` in the local `conda iris` environment on an RTX 4070 Laptop GPU with approximately 8 GB VRAM, using PyTorch 2.12.1+cu130 and torchvision 0.27.1+cu130.
- The selected data comprised 117 training, 34 validation, 20 internal-test and 52 IDRID images. All 223 images passed preparation, and 117 aligned training FOV masks were generated. Patient grouping and integer rounding explain the small deviation from the requested split ratios.
- Fixed a checkpoint-loading issue found in the first run: NumPy scalar metrics were incompatible with restricted loading. Updated metric/checkpoint serialization and added compatibility for existing checkpoints, then repeated the local training test.
- The repeated run completed five epochs and 75 parameter updates, successfully reloaded the best checkpoint, evaluated all four partitions, and exported the model and classifier weights. Total runtime was approximately 52 seconds. No nonfinite losses/gradients, out-of-memory errors or device-monitoring errors were recorded. Peak PyTorch allocated VRAM was approximately 1.59 GiB.
- The current local configuration therefore passed the end-to-end environment check. Scores remain preliminary because this test used very small samples, random initialization and only five epochs; formal grading performance and server compatibility remain to be tested.
- Completed test record: `train/DR/records/20261102T130049.860808Z_env_test_9b2d50/`.
