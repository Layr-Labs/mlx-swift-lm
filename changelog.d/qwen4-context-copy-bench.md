### Qwen4 context-copy drafter qualification harness

- `scripts/bench-qwen4-context-copy.py` runs the companion provider's
  `darkbloom benchmark --runtime-generation --runtime-mtp` path in fresh
  processes per cell for the shipped default (`DARKBLOOM_QWEN4_MTP_CONTEXT_COPY`
  unset, on for `qwen4_moe*`) and the parent path (`=0`), in ABBA/BAAB order
  over prompt strata. It checks exact generated-token identity across arms and
  repeats, derives decode TPS, TTFT, draft acceptance, committed tokens per
  round and the `controllerFallbacks.context_copy` witness, validates
  model/backend/weight/runtime constancy, excludes failed cells from stats while
  keeping a partial summary, scrubs inherited `DARKBLOOM_*` incl. MTP controls,
  and gates on a copy witness. `--self-test` exercises parsing, guard, env,
  validation, parity and summary logic against a stub without a model or GPU.
- `docs/qwen4/context-copy-bench.md` records the current implementation and
  scope gate, existing telemetry gaps, the qualification protocol and runbook,
  and static risks (prefix-restore dropping copy history confirmed on the
  production warm-restore path; switch absent from `prefixCheckpointCodecID`;
  B>1 `batchMarginalDepth` never calls `copiedDraftDepth`). No production
  behavior, switch default or model/engine code changes; the real M3/M5
  measurement remains unrun.
