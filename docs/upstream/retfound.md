# RETFound Model Card & Upstream Provenance

## Model summary (`RETFound_dinov2_meh.pth`)

- **Source:** Yukun Zhou and contributors — [rmaphoh/RETFound](https://github.com/rmaphoh/RETFound), [Hugging Face model card](https://huggingface.co/YukunZhou/RETFound_dinov2_meh).
- **Paper:** Zhou et al., *A foundation model for generalizable disease detection from retinal images*, *Nature* 622, 156–163 (2023) ([article](https://www.nature.com/articles/s41586-023-06555-x)).
- **License:** Creative Commons Attribution-NonCommercial 4.0 International (**CC BY-NC 4.0**).
- **Pretraining:** DINOv2 self-supervised pretraining on colour fundus photographs (CFP) from part of the Moorfields/AlzEye dataset (4 × NVIDIA A100 80 GB, 14 days).
- **Architecture & metadata note:** `ViT-Large` (`hidden_size = 1024`, `24` Transformer layers, `16` attention heads, `224 × 224` evaluation input). Although the upstream metadata JSON lists `patch_size: 16`, inspection of actual checkpoint tensors and official source confirms **`14 × 14` patch embeddings (`vit_large_patch14_dinov2.lvd142m`)**, interpolating its `37 × 37` positional grid bicubically to `16 × 16` at 224 px.

```bibtex
@article{zhou2023foundation,
  title={A foundation model for generalizable disease detection from retinal images},
  author={Zhou, Yukun and Chia, Mark A and Wagner, Siegfried K and Ayhan, Murat S and Williamson, Dominic J and Struyven, Robbert R and Liu, Timing and Xu, Moucheng and Lozano, Mateo G and Woodward-Court, Peter and others},
  journal={Nature},
  volume={622},
  number={7981},
  pages={156--163},
  year={2023},
  publisher={Nature Publishing Group UK London}
}
```

## Implementation attribution (`inference/retfound.py`)

- **RETFound ([CC BY-NC 4.0](https://github.com/rmaphoh/RETFound/blob/main/LICENSE)):**
  - `models_vit.py`: `RETFound_dinov2` architecture selection.
  - `main_finetune.py`: teacher state extraction and backbone/MLP key conversion.
  - `util/pos_embed.py`: bicubic positional-embedding interpolation (adapted from Meta MAE).
  - `util/datasets.py`: evaluation transform (RGB, short-edge resize 256, centre crop 224, ImageNet normalisation).
- **DINOv2 ([Apache 2.0](https://github.com/facebookresearch/dinov2/blob/main/LICENSE)) & timm v0.9.16 ([Apache 2.0](https://github.com/huggingface/pytorch-image-models/blob/v0.9.16/LICENSE)):** ViT backbone implementation and optional diagnostic DINO/iBOT projection-head structure.
- **IRIS adaptation:** Local-only strict checkpoint loading (no automatic downloads), identity head returning the 1024-D normalised CLS feature paired with `weights/DR/DR_Sort_linear5.pth` in `inference/dr.py`.

## Legacy `APTOS2019.pth` note

`weights/DR/APTOS2019.pth` (from RETFound `BENCHMARK.md`, MAE `vit_large_patch16`, global average patch pooling + `fc_norm`, 5-class fine-tuned head) is retained solely as a legacy evaluation baseline and is not loaded by `main.py`. It does not store an explicit class-name mapping (`0`–`4` order was assumed during diagnostic evaluation in [../logbook.md](../logbook.md)).
