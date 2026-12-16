### Gemma 4 kernel tuning: guards and M5 measurement plan (no default flips)

- Row-mapped NAX expert-bank guards now reject banks carrying `globalScales`
  for group-64/group-32 gate/up and the down projection
  (`DARKBLOOM_GEMMA4_NAX_GROUP32` remains default off, exact `1` only;
  unset/`0` keeps the parent group-64 route, and `DARKBLOOM_GEMMA4_NAX_ROW_MAP=0`
  still disables the whole route).
- `Gemma4FusedNorms` eligibility now requires the default GPU stream, exposes
  `Readiness.hasResult` and a load-time `warmUp(width:dtype:)` hook; the gate
  stays opt-in (`DARKBLOOM_GEMMA4_FUSED_NORMS=1` exact, provider M5 Ultra only,
  `=0` rollback), with no numeric change.
- `Gemma4DecodeCommandBuffers.limit(operations:)` exposes the pure
  `DARKBLOOM_GEMMA4_CB_OPS` mapping tests need without changing the default
  `100` or the `0`-means-MLX-defaults behavior; `Gemma4CompiledFeedforward`
  stays default on and its width 1...3/sorted admission comment now matches the
  code.
- `Gemma4FusedNorms` also declines custom GPU streams for the attention
  prologue rotation cache and fused routing, and `Gemma4TextModel.prepare()`
  warms the norm-chain readiness check at load when the gate is on (the
  `Gemma4Model` and `MLXVLM.Gemma4` wrappers forward `prepare()`). Decode
  command-buffer limits remain on `Gemma4TextModel` only; wrapper conformance is
  left to the gated integration work.
- Added `scripts/benchmark-gemma4-kernel-tuning.sh` and
  `docs/benchmarks/gemma4-kernel-tuning-2026-12-16/README.md` for M5 Ultra
  ABBA measurement of the `CB_OPS` sweep, MTP command-buffer toggle,
  FusedNorms/CompiledFF A/B and group-32 parity/rollback legs (same JSON output
  schema and workload keys as `benchmark-gemma4-row-mapped-nax-group32.sh`; env
  adds `BENCH_KERNEL_TUNING`/`BENCH_GROUP`/`BENCH_MTP_ENABLED`/
  `BENCH_EVIDENCE_CLASS`, sets `BENCH_HARNESS=gemma4-kernel-tuning-abba`, and
  names the candidate arm `candidate` rather than `rowmap`). No M5
  measurements have been taken yet; `--dry-run` and `--self-test` only.
