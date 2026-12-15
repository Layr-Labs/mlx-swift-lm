## Qwen4-35B-A3B concurrent MTP performance and cold-cache pre-warming

- Batched cohort prefold (`CBv2MTPRequestStatefulDrafter.prefoldVerifyWindows`) and step-0 prefold consumption in `Qwen4ExpInlineMTPAssistant.draftRowsStep`, eliminating per-row serial backlog replay and redundant step-0 head reads on concurrent cohorts (`B >= 2`).
- Prefix-tiered multirow draft logits in `draftRowsTokens` / `leadingRowLogits` (using multi-token affine QMV over the shared draft vocabulary tier instead of the full 248K-row head) plus all-copied `roundCopy` short-circuiting.
- Extended `Qwen4ExpTileQMV` (`maxRows` 8 -> 16) with exact-divisor (`PARTIAL = 0`) tile geometries for composite widths `9...16` and deduplicated load-time self-check kinds by `(R, TC, PARTIAL)` (30 kinds, 0 mismatches), eliminating the `R = B * (1 + k) > 8` cliff at `B = 3, 4`.
- Added load-time `prepareConcurrentMTPKernels()` / `prepareMTPModuleKernels()` pre-warming for `qwen4_moe*` (`DARKBLOOM_QWEN4_PREPARE_MTP_KERNELS=0` rollback) and raised `moeDefaultCohortMaximumRows` from `4` to `5` (`B = 1...4` draft by default; `DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS` preserves `4` and `2` rollback).
