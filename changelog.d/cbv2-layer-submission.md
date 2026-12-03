### CBv2 early layer submission (opt-in)

- A step that does not chain (an MTP round or an unchained decode step; a
  step with prompt work only when `DARKBLOOM_CBV2_LAYER_SUBMIT_PREFILL=1`) can
  submit its graph at every N-th attention layer while the engine builds it,
  so the GPU starts on the first layers instead of waiting for the whole
  graph. The stride is per engine (`CBv2EngineLoopConfig.layerSubmissionStride`);
  nil takes `DARKBLOOM_CBV2_LAYER_SUBMIT`, and unset or `0` keeps whole-graph
  submission. The design premise is that kernels, inputs and the order of
  every paged slab access are fixed by graph edges, so output should not
  change; the per-family stride 0 / 1 / 2 token tests check it. Native-tracked
  engines, step-owned paged attention, native paged bindings and attention
  capture keep whole-graph submission; a paged write fault stops submission
  for the rest of the step.
  Tests: `CBv2LayerSubmissionTests` and the Gemma 4, Inkling 2 and Qwen 3.5
  `CBv2LayerSubmission…EngineTests`.
- Decode-only by default: unless
  `CBv2EngineLoopConfig.layerSubmissionIncludesPrefill` is true (nil takes
  `DARKBLOOM_CBV2_LAYER_SUBMIT_PREFILL`; only `1`, `true`, `yes` or `on` is
  true), every step with prompt work keeps whole-graph submission, so only
  decode work (MTP rounds, unchained decode steps) submits early.
  Tests: `CBv2LayerSubmissionDecodeOnlyTests`, including seeded sampled rows.
