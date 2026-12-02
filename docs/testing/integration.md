# Formal inference integration — 30 November 2026

Implementation and testing use Python 3.12.15, torch 2.12.1+cu130, timm 0.9.16 and
an RTX 4070 Laptop GPU. The first-release scope is one standard colour fundus
image, Windows/CUDA, DR plus core or optional full AutoMorph. Patient explanations,
graphical UI and bilateral sessions remain deferred.

## Validation

The formal payload was tested in a separate directory containing its own source,
configuration, resources and checkpoint files, without `model_temp`, training
source or the original AutoMorph checkout. It was also launched from an unrelated
working directory. This checks the requested self-contained project execution;
installed Python libraries and GPU drivers are still runtime prerequisites.

| Case | Outcome |
|---|---|
| `100.png`, core | COMPLETED; density 0.05891957140658664; FD 1.4443980564390906 |
| `100.png`, full | COMPLETED; valid disc/cup; CDR vertical 0.3053435114503817 |
| `11.png`, full | COMPLETED; density 0.05310047322253001; FD 1.4665922644251397; unavailable disc/cup and dependent fields retained explicitly |
| `1.png`, core | ERROR / QUALITY_REJECTED; no DR or downstream vessel analysis |
| CUDA hidden for the process | ERROR / CUDA_UNAVAILABLE; explicit diagnostic, no CPU fallback |

Cold single-image standalone measurements were about 35 s for core and 76–93 s
for full on those examples. These are individual development runs, not a latency
guarantee or sustained-throughput benchmark.

Both eligible examples' binary, artery/vein and disc/cup masks were compared with
the retained 19 November run. Full measurement tables were compared numerically,
including unavailable cells. The `100.png` RETFound feature was also compared with
the retained feature array. Exact results and run IDs are in
[integration.json](integration.json).

Five fixed labelled images, one from each grade, were recomputed using only the
formal DR implementation and matched with saved fresh-image predictions. All
predicted grades matched; maximum class-score difference was 1.61e-6. This checks
migration consistency, not correctness against the true labels: the existing
classifier's known grading errors remain.

Thirty-six automated contracts cover quality gating, preserved partial results,
supplementary unavailability, required-stage failures, clear cancellation, invalid
images, additional registered analysis, central-only weights, actual child error
capture, logging persistence/concurrency and path isolation.

## Compatibility decisions

- The RETFound encoder is copied byte-for-byte into `inference/retfound.py` and
  checked against the historical trained encoder hash.
- The selected epoch-30 head is copied unchanged to `weights/DR/DR_Sort_linear5.pth`.
  Its feature standardization, label mapping and historical signature remain.
- Historical extraction/cache code digests are provenance; runtime does not read
  old source. Actual encoder/head/source/library/preprocessing identities are
  checked by the formal deployment contract.
- AutoMorph uses fixed, one-time patched source and centralized checkpoints.
  [../upstream/automorph-patches.json](../upstream/automorph-patches.json) lists
  original and patched hashes and named changes. No source is copied or
  AST-transformed during inference.
- Child cwd and temporary files live under the run; each original script is
  executed directly in a separate interpreter with project-local imports and
  absolute data/configuration locations.
- Full raw CSVs retain upstream computation. Without actual pixel scale,
  scale-dependent values remain explicitly uncalibrated.

When changing model/preprocessing behavior, retain the baseline and compare fixed
inputs before updating deployment identities. The contract tests do not measure
clinical model performance. Retained training utilities and legacy experiment
commands were not rewritten by this integration and are not dependencies of
`main.py`.

## Installed-directory acceptance

After installation in `D:\ProgramProject_Hub\IRIS`, all 36 contracts passed again.
Both CLI commands were launched from an unrelated working directory:

- [Installed core result](../../output/20261130T014506.277018Z_IRIS/result.json): COMPLETED.
- [Installed full result](../../output/20261130T014538.590098Z_IRIS/result.json): COMPLETED;
  unavailable supplementary fields retained with warnings.

Before replacement, the 24 changed existing files were backed up beneath
`output/20261130T014456.673526Z_IRIS_InstallBackup`. New files and all unchanged
runtime assets were SHA256-verified during installation; the sealed archive was
not modified.
