# CBv2 allocator pressure governor and step graph-root release

Status: **default off, opt-in, not ON-ready.** Code, unit tests and a GPU memory
harness ship together; the hardware arm has not been run for this change (no
GPU lane assigned), so no memory or throughput number is claimed.

SW-37 (`docs/engine-v2/allocator-cache-trim.md`,
`DARKBLOOM_CBV2_IDLE_ALLOCATOR_CACHE_TRIM`) returns MLX's freed-buffer cache
once every registered CBv2 engine has been idle for 5 s. This change covers the
complementary busy regime and graph ownership; it does not replace SW-37 and
does not change the idle trim.

## Why it is needed

- MLX stores freed buffers in a process-wide, byte-keyed cache up to
  `Memory.cacheLimit`. A provider may set an 8 GiB cap (`MLXMemoryGuard`), but
  embedded CBv2 hosts have no such ceiling and a busy engine never reaches the
  idle branch. Sustained prefill/decode churn can park freed activations and KV
  backing in the cache while requests continue.
- The Metal **resource-count** limit (`Memory.resourceLimit`, about 499k live
  buffers) is independent of byte usage. Freed buffers of many distinct shapes
  can drive `Memory.numResources` toward the limit while bytes stay modest. The
  corrected byte cache limit does not bound that count.
- Retained free paged-KV segments (`PagedKVPoolConfig.retainedFreeSegmentBytes`)
  are allocator-active backing outside every grant. A cache flush cannot reach
  them; `CBv2RetainedKVSegments.requestRelease()` lets each engine-queue-confined
  pool drop them at its next step top, and their freed buffers then enter the
  MLX cache and need a second reclaim sweep.
- A finalized `CBv2InFlightStep` keeps its lazy graph roots until the step is
  deallocated. Native retirement (`nativeShutdownState`) deliberately retains a
  step as an owner past finalization, so those roots can outlive the step's
  readback. Only paged-attention steps cleared their holders at finalize
  (`step.pagedAttentionWork != nil`); ordinary, mixed and MTP steps kept
  `evalTargets`, sampled arrays, MTP payloads and metadata references.

## Switch

`DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR` accepts `1`, `true`, `yes` or `on` (trimmed,
any case). Unset or any other value is off. Read once per process through a
`static let`; the `EngineLoopV2` finalize hook checks one optional static and
returns before releasing the step, taking a lock, reading MLX or calling any
hook.

Optional limits (plain unsigned decimal integers; an invalid value keeps the
default):

| variable | default | accepted range | meaning |
|---|---|---|---|
| `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR_CACHE_HIGH_MB` | 2048 | 1...1048576 | Reclaim when `Memory.cacheMemory >= MiB` |
| `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR_RESOURCE_HIGH_PERCENT` | 80 | 1...100 | Clear when `Memory.numResources >= floor(resourceLimit * percent / 100)` (at least 1; limit 0 disables) |
| `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR_COOLDOWN_MS` | 1000 | 0...600000 | Minimum interval between pressure decisions |

## What happens at one finalized step (switch on)

1. **Release the step's lazy graph roots.** `releaseRetainedGraphRoots()` drops
   `evalTargets`, `sampledTokens`, `sampledReadback`, `constrainedRedraw`,
   `logprobSegments`, `logitDiagnostics`, closes and drops `pagedAttentionWork`
   and `nativePagedMTPWork`, and drops `attentionPacket`, `attentionMetadata`,
   `mtpRound`, `mtpOrdinaryHistory` and the retired `mimoKeyRangeWork` array.
   `nativeRootIDs` is scalar bookkeeping and stays. This runs before the
   allocator snapshot so buffers released by these references are visible to
   the same sweep. The step's readback, token accounting, checkpoint copies,
   deferred releases and terminal delivery have already completed at the end of
   `finalize`; the method is idempotent. Steps that return early from
   `finalize` on a native fault are not reached: their graph roots remain owned
   by native tracking until existing retirement, unchanged from the parent.
2. **Read the allocator once.** `Memory.snapshot()` (consistent allocator-lock
   `activeMemory`, `cacheMemory`, `peakMemory`), `Memory.numResources`,
   `Memory.resourceLimit`, and `CBv2RetainedKVSegments.retainedBytes`.
3. **Evaluate the pure pressure policy under a lock** (arithmetic only):
   - If a prior pressure decision requested a retained-KV release and
     `retainedBytes` has since dropped below the recorded baseline, clear the
     cache now (`retainedSweep`), bypassing the cooldown, once per request. If
     retained bytes grew instead, the baseline moves up to cover the new
     backing.
   - Otherwise, pressure is `cacheBytes >= cacheHighWater` or
     `numResources >= resourceHighWaterCount`. If pressure holds:
     - Clear the cache when `cacheHighWater` or `cacheBytes > 0`.
     - Request a retained-KV release when `retainedBytes > 0`; remember its
       baseline for the follow-up sweep.
     - A resource-count high-water with zero cached buffers and no retained
       backing does nothing and does not consume the cooldown.
     - Inside the cooldown a pressure decision is suppressed and counted.
4. **Run hooks outside the lock.** `CBv2RetainedKVSegments.requestRelease()` and
   `Memory.clearCache()` run after the lock is dropped. The governor never
   stores an engine, step or tensor.

There is deliberately no `StreamOrDevice.default.stream.synchronize()` in the
pressure path. A finalized chained step overlaps the successor's GPU graph;
a default-stream sync here would stall that pipeline. `Memory.clearCache()`
returns only unowned cached buffers under MLX's eval lock (the allocator's own
count-aware reclaim also clears the free cache without a stream sync). Active
weights, KV slabs, retained segments still referenced by a pool, and in-flight
graph arrays are not in the cache and are untouched.

## Telemetry and tests

`CBv2AllocatorGovernor.stats()` exposes counters (`reclaimCount`,
`cacheReclaimCount`, `resourceReclaimCount`, `retainedSweepCount`,
`releaseRetainedRequestCount`, `cooldownSuppressedCount`, pending follow-up and
last reclaim time); it is a process-local debug/test read, not an exported
metric.

- `Tests/MLXLMTests/CBv2AllocatorGovernorTests.swift`: switch parsing and
  invalid-knob fallback, checked high-water math, below-threshold no-op, cache
  and resource reclaim, cooldown boundary, two-phase retained release and
  follow-up sweep, executor hook order and lock-free MLX calls, complete and
  idempotent step graph-root release.
- `Tests/MLXLMTests/CBv2AllocatorGovernorMemoryHarnessTests.swift` plus
  `scripts/cbv2-allocator-memory-harness.sh`: runs an 8-request scripted churn
  workload (a no-weight model whose forward materializes a 4 MiB throwaway
  buffer) twice in separate processes, governor off then on with a 1 MiB cache
  high-water, compares emitted token arrays, and writes one JSON receipt with
  per-request allocator samples and governor counters. The script refuses to
  run without `DARKBLOOM_CBV2_HARNESS_ACK_LANE=1` because it is a GPU test; run
  it on an assigned lane:

  ```sh
  DARKBLOOM_CBV2_HARNESS_ACK_LANE=1 scripts/cbv2-allocator-memory-harness.sh /tmp/cbv2-allocator-governor-receipt.json
  ```

  The receipt is the evidence for any cache drop or resource-count claim. Until
  that run, hardware behaviour and throughput are **UNRUN**; the unit tests
  alone must not be cited as memory savings.

## Scope, co-residency and rollback

- Scope: every CBv2 model on every chip when the switch is on. Off runs the
  parent path unchanged for every model/chip and emits identical tokens; on
  changes no tensor values, kernels, evaluation order or scheduling, so tokens
  are expected to be identical (the harness checks this on its scripted workload;
  real-model parity has not been run here).
- The MLX buffer cache is process-wide. A pressure trim by one engine can drop
  reusable buffers of any other MLX user in the process (CBv2 or not) that it
  could have reused; it never drops active allocations. Hosts that own a cache
  cap (`MLXMemoryGuard`/`DARKBLOOM_MLX_CACHE_LIMIT_GB`) keep their cap; the
  governor only clears free buffers earlier. SW-37's idle trim and this
  governor are independent and may both be enabled; disabling either leaves
  the other working.
- Provider forwarding: the d-inference LaunchAgent does not forward these keys
  yet. The provider already applies `MLXMemoryGuard`, its pressure monitor and
  `KVPoolReclaimer`; forwarding and foreground/installed-service parity tests
  are a provider follow-up outside this SDK unit.
- Rollback: unset `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR` (or set `0`). The static
  configuration parses to nil, `CBv2AllocatorGovernor.shared` is nil, and every
  finalize reaches only the one-line optional guard; no step mutation, lock,
  snapshot, retained-release request, cache clear or graph-root release runs.
