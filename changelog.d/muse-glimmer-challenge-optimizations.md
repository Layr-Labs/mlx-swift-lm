### Port production-safe Muse Glimmer challenge inference optimizations

- Ports fused verify norms and QK/RoPE (`VerifyFusedNorms`, `VerifyFusedQK`),
  row-exact NVFP4/FP8 small and grouped verify projections, fused top-two
  verify readout, one-pass paged attention (`PagedOnePassAttention`), batched
  in-place KV slot compaction (`PagedSegmentTransfers.copySlotsInPlace`),
  opt-in bounded parameter residency (`CBv2ParameterResidency`), and DFlash
  drafter speedups onto the multimodal Muse Glimmer baseline.
- Strips all contest-only throttling and duplicated slow-path artifacts
  (`acceptanceCeilingDepth`, `_rec` / `Record` kernels, partial
  `promptArithmeticLayers` / `promptAttentionLayers`, `CBv2PacingFloors`).
- Adds production safety guards: explicit `supportsDynamicTreeVerify(rows:)`
  target capability gating (preventing silent mis-masking when fused norms or
  QK are disabled), thread-local per-round `CBv2DraftRegime.RoundContext`
  isolation, opt-in capped `CBv2ParameterResidency` with `EngineV2.shutdown()`
  and model `deinit` teardown, `B > 1` batched fallbacks, and full-logits
  fallback for `temperature > 0`, `logitBias`, penalties, or `topLogprobs > 0`.
