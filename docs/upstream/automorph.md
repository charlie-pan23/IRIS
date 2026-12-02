# AutoMorph Upstream Reference & Patches

IRIS integrates the official [AutoMorph](https://github.com/rmaphoh/AutoMorph) retinal vascular morphology pipeline (`M0` preprocessing, `M1` image quality screening, `M2` vessel / artery-vein / optic disc-cup segmentation, and `M3` Retipy morphology measurements) without retraining or fine-tuning.

## Upstream paper & components

- **Paper:** Zhou et al., *AutoMorph: Automated Retinal Vascular Morphology Quantification Via a Deep Learning Pipeline*, *Translational Vision Science & Technology (TVST)*, 2022 ([article](https://tvst.arvojournals.org/article.aspx?articleid=2783477), [project site](https://rmaphoh.github.io/projects/automorph.html)).
- **License:** Apache 2.0 ([../../LICENSE](../../LICENSE)); bundled Retipy measurement trees under [GPL 3.0](retipy-GPL-3.0.md).
- **Upstream sub-components:**
  1. Image pre-processing: [EyeQ](https://github.com/HzFu/EyeQ.git)
  2. Vessel & A/V segmentation: [BF-Net / Learning-AVSegmentation](https://github.com/rmaphoh/Learning-AVSegmentation.git)
  3. Optic disc/cup segmentation: [lwnet](https://github.com/agaldran/lwnet.git)
  4. Morphology feature calculation: [retipy](https://github.com/alevalv/retipy.git)

```bibtex
@article{zhou2022automorph,
  title={AutoMorph: Automated Retinal Vascular Morphology Quantification Via a Deep Learning Pipeline},
  author={Zhou, Yukun and Wagner, Siegfried K and Chia, Mark A and Zhao, An and Xu, Moucheng and Struyven, Robbert and Alexander, Daniel C and Keane, Pearse A and others},
  journal={Translational vision science \& technology},
  volume={11},
  number={7},
  pages={12--12},
  year={2022},
  publisher={The Association for Research in Vision and Ophthalmology}
}
```

## IRIS local integration notes

- **One-time compatibility patches:** Fixed Python 3.12, Windows path, legacy checkpoint loading, device selection and centralized weight routing directly inside `AutoMorph/`. Exact original/patched hashes and change records are maintained in [automorph-patches.json](automorph-patches.json).
- **Centralized checkpoints:** All 50 official checkpoints live under `weights/` (see [../project/checkpoints.md](../project/checkpoints.md)); upstream source origins and hashes are indexed in [automorph-checkpoints-index.json](automorph-checkpoints-index.json).
- **Pixel resolution & missing measurements:** Width, disc/cup size and calibre metrics require physical pixel resolution (`--pixel-size-mm`); without it, raw CSVs use `res=1` and are explicitly marked uncalibrated. Invalid/unavailable measurements (e.g., empty optic disc segmentation) are recorded as `NaN` / unavailable warnings.
- **Two Retipy trees:** `AutoMorph/M3_feature_whole_pic/retipy` and `AutoMorph/M3_feature_zone/retipy` are distinct upstream implementations and must retain separate execution contexts.
