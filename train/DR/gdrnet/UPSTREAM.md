# Upstream implementations

Source repository: https://github.com/chehx/DGDR

Paper: Che et al., *Towards Generalizable Diabetic Retinopathy Grading in Unseen Domains*, MICCAI 2023.

- `resnet.py`: reused from `modeling/resnet.py`.
- `fundusaug.py`: reused from `dataset/fundusaug.py`. Device allocation follows the input tensor. Integer random bounds were corrected for Python 3.12.
- `contrastive.py`: `SupConLoss` extracted from `modeling/losses.py`; the input device is respected and the logarithm denominator is clamped for stability. The original implementation credits https://github.com/HobbitLong/SupContrast.
- `fov.py`: FOV detection functions extracted from `GDRBench/codes/rvsize.ipynb`.
- `algorithms.py` and `losses.py`: selected ERM/GDRNet training paths adapted from `algorithms.py` and `modeling/losses.py`. Training statistics are computed from the actual training split instead of the original hard-coded tables.

The upstream FundusAug implementation also credits https://github.com/HzFu/EyeQ_Enhancement.

The IRIS data protocol differs from the original benchmark: renamed images, configurable sampling, known-patient grouping, compact exact ranges for ordered selections, validation macro-F1 checkpoint selection, and final-only held-out evaluation. Results are not directly equivalent to the paper's fixed-split benchmark.
