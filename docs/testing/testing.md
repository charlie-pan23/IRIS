# Testing, Scripts & Verification

## Automated unit & contract test suite (`tests/`)

Run the full test suite from the IRIS root (no GPU or large model weights required):

```powershell
conda activate iris
python -B -X utf8 -m unittest discover -s tests -v
```

| Test file | Scope |
|---|---|
| `tests/test_inference.py` | Workflow orchestration, quality gating, required vs supplementary failure handling, partial artifact retention, DR feature contract, path isolation and subprocess error capture |
| `tests/test_deployment.py` | Lightweight daily preflight vs full 52-checkpoint verification, DR path relocation, digest/size validation and non-source-locked edits |
| `tests/test_verification_cli.py` | Standalone `--verify-weights` CLI option handling, result persistence and structured failure reporting |
| `tests/test_dependency_errors.py` | Explicit `DEPENDENCY_MISSING` diagnostics with module name and interpreter details |
| `tests/test_tools_logging.py` | Dual log persistence (`iris.log` + `run.log`), multiline OS file-locking across processes/threads, structured terminal error formatting, startup errors, disk failure resilience and Windows extended path prefixes |
| `tests/test_documentation.py` | Verifies `train/DR` code snapshots preserve executable source/config files without duplicating Markdown docs |

Run an individual module when iterating:

```powershell
python -B -X utf8 -m unittest discover -s tests -p test_inference.py -v
python -B -X utf8 -m unittest discover -s tests -p test_tools_logging.py -v
```

## Standalone diagnostic & verification scripts

- **Full 52-checkpoint SHA-256 verification (CPU-only, no image needed):**
  ```powershell
  python -B -X utf8 main.py --verify-weights
  ```
  Writes a structured report to `output/<UTC timestamp>_IRIS_Verify/result.json`.
- **Shared logging demonstration (CPU-only, no models):**
  ```powershell
  python -B -X utf8 -m tools
  python -B -X utf8 -m tools --demo-error
  ```
  Allocates a `LoggingDemo` run under `output/` to inspect terminal vs file log output.

## Real CUDA acceptance records

Unit tests substitute lightweight runners for models and do not establish clinical accuracy. Real GPU integration runs and numerical equivalence checks against baseline outputs are recorded in:

- [First-release integration verification (2026-11-30)](integration.md) and [integration.json](integration.json)
- [Lightweight checks & duplicate-weight cleanup (2026-12-02)](optimization-20261202.md) and [optimization-20261202.json](optimization-20261202.json)
- [Project logbook](../logbook.md) (for dataset integrity audits and DR classification evaluations)
