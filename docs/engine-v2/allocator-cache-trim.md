# CBv2 idle allocator cache trim

Status: **default on**, with kill-switch rollback through
`DARKBLOOM_CBV2_IDLE_ALLOCATOR_CACHE_TRIM` (`0`, `false`, `no`, `off`, trimmed
and case-insensitive). The switch is read once per process at first use and is
listed in [`docs/qwen4-kill-switches.md`](../qwen4-kill-switches.md).

## Audit summary

MLX splits its unified-memory footprint into active allocations and a
process-wide freed-buffer cache (`Memory.activeMemory` and
`Memory.cacheMemory`). Freed buffers stay reusable up to
`Memory.cacheLimit`; they are returned to the OS only by
`Memory.clearCache()` (or by shrinking the limit). Active weights, KV
storage and live graphs are never cleared.

Before this change, the SDK had no idle trim for that cache:

- `EngineLoopV2`'s idle branch drops eager cache row bindings
  (`releaseBoundRows`) and lets a paged pool release its retained free KV
  segments after `retainedFreeSegmentIdleSeconds` (default 30 s). That
  releases live MLX arrays, whose backing then lands in the MLX cache.
- A running provider (`d-inference`) already configures a memory ceiling and
  an 8 GiB buffer-cache cap (`MLXMemoryGuard`) and has its own
  `KVPoolReclaimer` idle sweep: with `DARKBLOOM_TTFT_IDLE_CACHE_SWEEP`
  on (default), a whole-Mac-idle window of 5 s flushes the MLX cache when the
  reclaimable pool is at least 2 GiB, with pressure and startup/shutdown
  flushes as well. An embedded CBv2 host has no such reclaimer, and a small
  idle pool below the provider threshold is left cached.
- Review of the idle state found no unbounded lazy graph pinned by the idle
  loop: step graphs evaluate before the next step, the idle branch drops
  bound row caches, the sampler reuses its per-row state, and the paged layer
  cache's per-row metadata tables are small. This change does not alter model,
  graph or KV lifetimes; it only returns already-freed buffers to the OS.

## Behavior

With the switch on, every running `EngineLoopV2` registers with a
process-wide ledger on start and unregisters on stop or deinit.

- **Busy:** before a step with scheduled work, an in-flight request or
  draining, the engine marks itself busy. A step while suspended or a drain
  therefore holds back the trim.
- **Idle:** the existing idle branch marks the engine idle. A trim is claimed
  only when every registered engine has been continuously idle for 5 s
  (`CBv2IdleAllocatorCacheTrimConfig.idleDelayNanoseconds`), so a
  co-resident engine that is serving keeps its reusable buffers.
- **One trim per idle span:** the first eligible engine claims the trim,
  synchronizes the default MLX stream and calls `Memory.clearCache()`; other
  idle rechecks see the span already trimmed and do nothing. New work marks
  the engine busy and starts a fresh idle span.
- **Retained KV release:** when the 30 s idle release of retained paged KV
  backing drops bytes during an already-trimmed span, the ledger starts a
  fresh 5 s window so the newly freed backing is also returned to the OS.
- The trim runs on the engine queue with no engine-wide lock held; the
  coordinator lock covers only ledger arithmetic.
- No `Memory.cacheLimit` or `Memory.memoryLimit` is changed, and no tensor
  value or evaluation order changes: greedy tokens are identical.

## Rollback and scope

Setting `0`, `false`, `no`, or `off` leaves `idleAllocatorCacheTrimNanos`
at zero. Registration, busy marking, the idle hook and the retained-segment
window reset all return before touching the coordinator or MLX, so the idle
branch runs the parent calls unchanged and the MLX buffer cache is untouched.
The trim applies to every CBv2 model and chip family in the process; it does
not gate any model arithmetic.

The provider's LaunchAgent forwards only variables on its allowlist, and the
d-inference provider does not yet list this key (it has its own idle sweep
above). Provider forwarding and its installed-service/foreground parity test
are a follow-up outside this SDK change; enable it there only with that
allowlist entry and test.

## Tests

`Tests/MLXLMTests/CBv2IdleAllocatorCacheTrimTests.swift` covers:

- switch parsing (default on; `0`/`false`/`no`/`off` disable, trimmed, case-insensitive);
- the pure ledger: whole-process idle delay, one trim per span, busy engine
  holds back idle siblings, unregister/release windows;
- default-on arming and explicit `=0` kill-switch rollback: no trim when disabled;
- once-per-span trim with identical greedy tokens across three requests;
- co-resident engines: an engine suspended with queued work holds back the
  idle sibling's trim; once both are idle exactly one trim is claimed;
- GPU-gated memory proof (`DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`): a
  freed 64 MiB temporary stays in `Memory.cacheMemory` until the idle trim
  drops it, active memory does not grow, and greedy tokens are unchanged.

Run CPU-only:

```sh
MLX_ENABLE_TF32=0 swift test --filter CBv2IdleAllocatorCacheTrimTests
```

Run the GPU-gated memory proof alone on an assigned Mac GPU:

```sh
MLX_ENABLE_TF32=0 DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1 \
  swift test --filter CBv2IdleAllocatorCacheTrimTests
```
