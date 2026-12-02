# Lightweight inference checks and duplicate checkpoint cleanup

Ordinary source edits no longer require checksum-manifest regeneration. Model
paths belong to `config.json`; expected identities and exact byte sizes remain in
`deployment_manifest.json`. Historical DR feature/training metadata and the
deployed RETFound implementation are preserved.

Daily inference checks selected checkpoint files, hashes the small DR head and
enforces DR compatibility. The separate `--verify-weights` command hashes all 52
checkpoints without CUDA or an input image. Results explicitly distinguish
expected hashes, verified hashes and `not_checked` entries. No
checkpoint-verification cache or additional packaging framework is introduced.

Only the 50 source-tree `.pth` copies proven identical to centralized
checkpoints were cleanup targets. Existing source backups, configurations,
sealed code and experimental evaluation baselines were retained.

Acceptance includes temporary-fixture checks, CPU-only full verification and
real core/full CUDA runs compared with retained same-image outputs. Exact
acceptance results and the deletion receipt are recorded in
[optimization-20261202.json](optimization-20261202.json).
