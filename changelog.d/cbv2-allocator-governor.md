### Busy-time CBv2 allocator pressure governor and step graph-root release

- SW-37 trims MLX's freed-buffer cache when every CBv2 engine has idled 5 s.
  This adds the busy-time complement, opt-in with `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR=1` (default off pending A/B):
  `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR=1` (also `true`, `yes`, `on`; trimmed,
  case-insensitive; read once per process). Knobs:
  `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR_CACHE_HIGH_MB` (default 2048),
  `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR_RESOURCE_HIGH_PERCENT` (default 80) and
  `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR_COOLDOWN_MS` (default 1000).
- At each finalized step boundary on the engine queue, after the native
  shutdown commit lock is released: release the finalized step's lazy graph
  roots (evaluation targets, sampled/readback arrays, MTP payloads, logprob and
  diagnostic gathers, normally-nil attention metadata; native roots stay with
  native tracking), then sample the allocator every 50 ms. When
  cached bytes cross the threshold under 80% MLX memory pressure or `Memory.numResources`
  crosses the resource-count high-water, clear the unowned freed-buffer cache
  outside the policy lock under the cooldown and request
  `CBv2RetainedKVSegments.requestRelease()` so retained free paged-KV backing
  drops at the next step; the step that observes that retained drop performs a
  one-time follow-up cache sweep even inside the cooldown. No default-stream
  synchronize is added, so chained decode overlap is not stalled. Active
  weights, KV slabs and in-flight graph arrays are untouched.
- A valid explicit cache threshold checks every step independently of byte
  pressure. Set the governor to `0` to disable the entire hook.
- Tests: `CBv2AllocatorGovernorTests` (parsing, checked thresholds, cooldown,
  two-phase retained sweep, hook order, idempotent graph-root release) and a
  GPU-gated churn harness (`CBv2AllocatorGovernorMemoryHarnessTests` run by
  `scripts/cbv2-allocator-memory-harness.sh` via `xcodebuild test`) that records
  off/on allocator receipts and asserts token parity. Hardware receipt: UNRUN
  (no GPU lane).
