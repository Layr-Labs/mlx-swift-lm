### Gemma 4: opt-in switches for concurrent CBv2 decode scaling

- `DARKBLOOM_GEMMA4_CBV2_BATCH_DECODE_SCOPE=1` runs ordinary CBv2 decode
  forwards (`tokens [B, 1]`, `B` 2 to 8) inside `Gemma4BatchDecodeScope`, so
  every row keeps its singleton projection arithmetic and the rows share each
  dispatch. The steppable adapter wraps only its plain forward; unset keeps the
  parent path with no scope created.
- `DARKBLOOM_GEMMA4_MTP_ROW_WIDTHS=1` lets a multi-row Gemma 4 MTP
  verification round commit each row's own accepted prefix instead of cutting
  every row to the shortest row's emitted count. Unset keeps the common width.
  Gemma 4 rectangular verify is not proven row-exact against plain decode, so
  keep this off at B>1 until a row-exact verify projection scope is GPU-qualified;
  the token oracle is the common-width rectangular verify run.
- `Gemma4Model` forwards the batch-decode frame, capability and idle-wake
  conformances to its `textModel`, so `gemma4`/`gemma4_unified` LLM models
  share the switches; test-only overrides are task-scoped.
- `DARKBLOOM_GEMMA4_PARALLEL_ARGMAX=1` takes Gemma 4's argmaxes and
  decode/verify non-finite flags through `CBv2ParallelArgMax` (the same tokens
  and flags); unset keeps MLX's single-threadgroup reductions.
- `DARKBLOOM_GEMMA4_IDLE_WAKE=1` opts Gemma 4 into the CBv2 idle wake
  (enqueue kick and 25 ms recheck backoff); `_LONG_BACKOFF=1` and
  `_COALESCE=1` extend it to the 200 ms stage and the 0.4 ms burst window.
  Scheduling only: tokens are identical.
- `scripts/bench-gemma4-concurrent.sh` runs the existing `BenchCBv2` matrix at
  `B=1,2,4,8` per arm (one process per switch value) and sanity-checks the
  per-stream rows.
