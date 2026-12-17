### Busy-time CBv2 allocator pressure governor and step graph-root release (opt-in)

- SW-37 trims MLX's freed-buffer cache when every CBv2 engine has idled 5 s.
  This adds the busy-time complement, default off:
  `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR=1` (also `true`, `yes`, `on`; trimmed,
  case-insensitive; read once per process). Knobs:
  `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR_CACHE_HIGH_MB` (default 2048),
  `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR_RESOURCE_HIGH_PERCENT` (default 80) and
  `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR_COOLDOWN_MS` (default 1000).
- At each finalized step boundary on the engine queue, after the native
  shutdown commit lock is released: release the finalized step's lazy graph
  roots (evaluation targets, sampled/readback arrays, MTP payloads, logprob and
  diagnostic gathers, normally-nil attention metadata; native roots stay with
  native tracking), then read MLX's allocator snapshot. When
  `Memory.cacheMemory` crosses the byte high-water or `Memory.numResources`
  crosses the resource-count high-water, clear the unowned freed-buffer cache
  outside the policy lock under the cooldown and request
  `CBv2RetainedKVSegments.requestRelease()` so retained free paged-KV backing
  drops at the next step; the step that observes that retained drop performs a
  one-time follow-up cache sweep even inside the cooldown. No default-stream
  synchronize is added, so chained decode overlap is not stalled. Active
  weights, KV slabs and in-flight graph arrays are untouched; tokens are
  identical.
- Default off: unset or any non-on value parses to nil; finalize sets a false
  flag and runs only an inert defer, never entering the governor hook or any
  new code. No cache-limit or memory-limit setting changes. Provider LaunchAgent
  forwarding is a follow-up.
- Tests: `CBv2AllocatorGovernorTests` (parsing, checked thresholds, cooldown,
  two-phase retained sweep, hook order, idempotent graph-root release) and a
  GPU-gated churn harness (`CBv2AllocatorGovernorMemoryHarnessTests` run by
  `scripts/cbv2-allocator-memory-harness.sh` via `xcodebuild test`) that records
  off/on allocator receipts and asserts token parity. Hardware receipt: UNRUN
  (no GPU lane).
