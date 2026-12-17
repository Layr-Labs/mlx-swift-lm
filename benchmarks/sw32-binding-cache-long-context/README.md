# SW-32 paged segment binding cache long-context harness

Proves `PagedSegmentBindingCache` (`DARKBLOOM_CBV2_PAGED_SEGMENT_BINDING_CACHE=1`,
default off) at long context in two complementary parts:

- **Swift tests** — `Tests/MLXLMTests/CBv2PagedSegmentBindingCacheLongContextTests.swift`
  drive the real segmented paged backend and hooked gather paths at 64K–256K+
  tokens / 17–300 segments: multi-batch metadata parity, leading-batch reuse
  across growth, covering/selected/block/bound-rows ON vs OFF byte parity,
  rollback/rewrite and released-segment reuse with live storage, FIFO eviction
  at the 256-entry bound, and concurrent lookups. `DARKBLOOM_SW32_LONG_CONTEXT_TOKENS`
  selects a larger token length (for example `262144` or `524288`) on a
  hardware lane; default is `131072`.
- **Host harness** — `Harness.swift` compiles the production
  `PagedSegmentBindingCache.swift` unchanged against `MLXShim.swift` (a
  host-only `MLXArray` shim), models `PagedKVSegmentLayout`'s power-of-two size
  classes and 17-segment binding batches, and emits a JSON receipt of cache
  occupancy, bounded-entry behavior and host-side cold/warm cache lookup vs
  fresh metadata construction timing. It measures host metadata/key work only;
  it excludes MLX buffer allocation/upload and GPU kernel time. The layout
  constants it relies on are pinned against the production `PagedKVSegmentLayout`
  in the Swift test suite.

## Run

```sh
# Host-only receipt (CPU; no Metal/GPU work).
benchmarks/sw32-binding-cache-long-context/run.sh host --output /tmp/sw32-host-receipt.json

# Hardware proof: requires an assigned T3-HW lane/CI with a working SwiftPM
# Metal toolchain. One suite at a time; separate process per token length.
benchmarks/sw32-binding-cache-long-context/run.sh hardware --output /tmp/sw32-hw-logs 131072 262144 524288
```

On this baseline (Mac Studio M3 Ultra, no assigned GPU lane) only the host
mode and Swift static/typecheck gates have been run; the Swift test execution
and hardware timings are marked **UNRUN** until a lane/CI runs the suite.
