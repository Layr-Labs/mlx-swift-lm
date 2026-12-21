# CBv2 allocator pressure governor and step graph-root release

Status: **opt-in (`DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR=1`), pressure gated; default off until B4/64K decode and TTFT A/B**. The former unconditional 2 GiB cache
threshold coincided with 6–8% lower B4 decode throughput and 10% higher cold
64K time to first token on M5 Ultra. The revised policy needs device qualification.

The sibling SW-37 idle trim (`DARKBLOOM_CBV2_IDLE_ALLOCATOR_CACHE_TRIM`,
PR #639) returns MLX's freed-buffer cache once every registered CBv2 engine has
been idle for 5 s. This change covers the complementary busy regime and graph
ownership; it does not replace SW-37 and does not change the idle trim.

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
- A finalized `CBv2InFlightStep` keeps its lazy graph roots on the step object
  until deallocation, and native completion tracking retains the step as an
  owner during finalization. Only paged-attention steps cleared their holders at
  finalize (`step.pagedAttentionWork != nil`); ordinary, mixed and MTP steps
  left `evalTargets`, sampled arrays and MTP payloads on the step until release.
  Attention metadata/packet holders are normally already consumed/nil by the
  finalize helpers; clearing them here is defensive.

## Switch

Unset or `1`, `true`, `yes` and `on` (trimmed, case-insensitive) enable it.
Set `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR=1` before startup to enable it.
Empty and unknown values disable it. The process reads the configuration once.

Optional limits (plain unsigned decimal integers; an invalid value keeps the
default):

| variable | default | accepted range | meaning |
|---|---|---|---|
| `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR_CACHE_HIGH_MB` | 2048 under pressure | 1...1048576 | An explicit valid threshold reclaims at that many MiB regardless of byte pressure. |
| `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR_RESOURCE_HIGH_PERCENT` | 80 | 1...100 | Clear when `Memory.numResources >= floor(resourceLimit * percent / 100)` (at least 1; limit 0 disables) |
| `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR_COOLDOWN_MS` | 1000 | 0...600000 | Minimum interval between pressure decisions |

## What happens at one finalized step (switch on)

The finalize hook is registered as a `defer` at the top of `finalize`, before
the profiler, retirement-depth and native-commit defers, so it runs last: after
the native shutdown commit lock is unlocked and the retirement group depth is
decremented. `Memory.clearCache()` therefore never runs under
`CBv2NativeShutdownState`'s commit lock.

1. **Release the step's lazy graph roots.** `releaseRetainedGraphRoots()` drops
   `evalTargets`, `sampledTokens`, `sampledReadback`, `constrainedRedraw`,
   `logprobSegments`, `logitDiagnostics`, closes and drops `pagedAttentionWork`
   and `nativePagedMTPWork`, and drops `attentionPacket`, `attentionMetadata`,
   `mtpRound`, `mtpOrdinaryHistory` and the retired `mimoKeyRangeWork` array.
   `nativeRootIDs` is scalar bookkeeping and stays. This runs before the
   allocator snapshot so buffers released by these references are visible to
   the same sweep. The step's readback, token accounting, checkpoint copies,
   deferred releases and terminal delivery have already completed; the method
   is idempotent; attention packet/metadata holders are normally already nil
   and paged work already closed. Steps that return early from `finalize`
   (native faults or failed required work) do not set the completion flag: no
   governor call runs and roots stay with the step/native tracking until
   existing teardown, unchanged from the parent.
2. **Sample the allocator.** By default sample at most once per 50 ms across
   engines. An explicit valid cache threshold or pending retained sweep uses
   every finalized step. Read `Memory.memoryLimit`, `Memory.snapshot()` (consistent allocator-lock
   `activeMemory`, `cacheMemory`, `peakMemory`), `Memory.numResources`,
   `Memory.resourceLimit`, and `CBv2RetainedKVSegments.retainedBytes`.
3. **Evaluate the pure pressure policy under a lock** (arithmetic only):
   - If a prior pressure decision requested a retained-KV release and
     `retainedBytes` has since dropped below the recorded baseline, clear the
     cache now (`retainedSweep`), bypassing the cooldown, once per request. If
     retained bytes grew instead, the baseline moves up to cover the new
     backing.
   - By default, require at least 2 GiB cached and active plus cached bytes at
     least 80% of the positive MLX memory limit. Resource-count pressure
     (`numResources >= resourceHighWaterCount`) remains independent. If pressure holds:
     - Clear the cache when `cacheHighWater` or `cacheBytes > 0`.
     - Request a retained-KV release when `retainedBytes > 0`; remember its
       baseline for the follow-up sweep.
     - A resource-count high-water with zero cached buffers and no retained
       backing does nothing and does not consume the cooldown.
     - Inside the cooldown a pressure decision is suppressed and counted.
4. **Run hooks outside the lock.** `CBv2RetainedKVSegments.requestRelease()` and
   `Memory.clearCache()` run after the lock is dropped. The governor never
   stores an engine, step or tensor.

The policy lock covers sampling decisions and policy arithmetic; hooks run after it is
released. There is deliberately no `StreamOrDevice.default.stream.synchronize()`
in the pressure path. A finalized chained step overlaps the successor's GPU
graph; a default-stream sync here would stall that pipeline. `Memory.clearCache()`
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
  follow-up sweep, executor hook order (the snapshot observes the step's roots
  already released; suppression runs no reclaim hook), complete and idempotent
  step graph-root release. The CPU test proves ordering only; lock scope and
  real-module/GPU behavior are not exercised here.
- `Tests/MLXLMTests/CBv2AllocatorGovernorMemoryHarnessTests.swift` plus
  `scripts/cbv2-allocator-memory-harness.sh`: runs an 8-request scripted churn
  workload (a no-weight model whose forward materializes a 4 MiB throwaway
  buffer) twice in separate processes, governor off then on with a 1 MiB cache
  high-water, compares emitted token arrays, and writes one JSON receipt with
  per-request allocator samples and governor counters. The script refuses to
  run without `DARKBLOOM_CBV2_HARNESS_ACK_LANE=1` because it is a GPU test; run
  it on an assigned lane. The script uses `xcodebuild test -scheme
  mlx-swift-lm-Package -destination 'platform=macOS' -skipPackagePluginValidation
  -only-testing:MLXLMTests/CBv2AllocatorGovernorMemoryHarnessTests` per
  `AGENTS.md` (xcodebuild compiles the Metal shaders; no direct `swift test`):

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
- The provider LaunchAgent forwards explicit values for all four keys.
  `MLXMemoryGuard`, the provider pressure monitor and `KVPoolReclaimer`
  operate independently of the governor.
- Rollback: leave `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR` unset or set it to `0`. The static
  configuration parses to nil, `CBv2AllocatorGovernor.shared` is nil, and
  `finishAllocatorGovernorStep` returns immediately, so no governor step mutation, lock,
  snapshot, retained-release request, cache clear or graph-root release runs.
