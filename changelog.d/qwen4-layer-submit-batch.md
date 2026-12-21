### Qwen4 batched layer submission (opt-in)

- `DARKBLOOM_QWEN4_LAYER_SUBMIT_BATCH=1` groups two Qwen4 target layers per
  `asyncEval` submit (a plain integer 2–8 groups that many) on exact model types
  `qwen4_moe` / `qwen4_moe_text` and M5-family GPUs only, on the GPU device,
  while `DARKBLOOM_QWEN4_LAYER_ASYNC_EVERY` is unset and no deferred-host-fill
  scope is open. It cuts the per-call submission cost of the Qwen4 graph build
  (the dominant host stage in `DARKBLOOM_QWEN4_DECODE_PROFILE=build`) without
  changing kernels, inputs, layer order or tokens; the engine keeps its final
  checked evaluation roots. Verify-layer throttling counts the layers each group
  consumes and the final group always submits. Every other model type (including
  `qwen4_exp`/`qwen4_exp_text`), GPU family or step shape keeps the parent
  per-layer cadence. Off by default; forwarded to the launchd provider job and
  setting it drops the reviewed serving profile. Tests:
  `Qwen4LayerSubmitBatchPolicyTests`, `Qwen4LayerSubmitBatchPlanTests`.
