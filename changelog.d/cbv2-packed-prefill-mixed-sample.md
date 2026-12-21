### CBv2 mixed-sample packed prompt prefill (opt-in)

- `CBv2EngineLoopConfig.packedPrefillMixesSamples` (default off;
  `DARKBLOOM_CBV2_PACKED_PREFILL_MIXED_SAMPLE` accepts `1`, `true`, `yes` or
  `on`) lets equal-length prompt chunks share one packed rectangular
  `[B, chunk]` forward when only some of them reach their prompt frontier and
  sample this step. The sampling rows are sliced out for the sampler and the
  non-sampling rows ride the same trunk and keep their KV writes; a small
  output slice keeps their evaluation root. Off (or any other value) restores
  the parent `(length, samples)` grouping exactly: chunks with different
  samples flags never pack.
  Tests: `CBv2PackedPrefillMixedSampleTests` and
  `CBv2PackedPrefillBatchingTests`.
