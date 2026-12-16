### Long-context proof and harness for opt-in paged segment binding cache

- Added `CBv2PagedSegmentBindingCacheLongContextTests` covering 64K-256K+
  token rows and 17-300+ paged segments: multi-batch metadata parity, leading
  batch reuse across growth, ON/OFF byte parity for covering, selected, block
  and bound-rows gathers, rollback/rewrite and released-segment reuse against
  live storage, 256-entry FIFO eviction, concurrent lookups, and pinned
  production layout constants. `DARKBLOOM_SW32_LONG_CONTEXT_TOKENS` extends the
  tested row length for a hardware lane.
- Added `benchmarks/sw32-binding-cache-long-context/` host and hardware
  harness. Host mode compiles the production `PagedSegmentBindingCache.swift`
  unchanged against a host-only `MLXArray` shim, models segment size classes
  and 17-segment batches, and emits a JSON receipt with cache occupancy and
  host lookup vs fresh-construction timings; hardware mode runs the Swift suite
  for each requested token length on an assigned lane/CI. Host receipt covers
  128K-1M token Qwen4 geometries and shows the 256-entry bound is far above
  production batch counts, while fragmented tiny segments thrash above 4,352
  segments. Host timings exclude MLX upload and GPU kernel time; hardware runs
  are UNRUN until a lane is assigned.
- Production cache behavior, the exact-`1` default-off switch and the parent
  path are unchanged.
