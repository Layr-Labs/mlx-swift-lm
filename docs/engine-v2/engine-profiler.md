# Engine profiler and counters (CBv2)

`EngineProfilerV2` adds an opt-in, per-engine phase profiler and a fixed set
of low-cardinality counters to `EngineLoopV2`. It is **off by default** and
replaces nothing: `CBv2StepProfiler`, `CBv2ForwardShapeSnapshot`,
`CBv2RequestTiming`, and the existing `CBv2CapacitySnapshot` counters keep
their behavior unchanged.

## Activation and rollback

The profiler is enabled per engine by `CBv2EngineLoopConfig.engineProfile`:

```swift
var config = CBv2EngineLoopConfig()
config.engineProfile = .init(maxSamplesPerPhase: 4096)
let engine = EngineV2(..., loopConfig: config)
```

When `engineProfile` is `nil` (the default), the engine takes
`DARKBLOOM_CBV2_ENGINE_PROFILE`, read once per process at the first engine
that leaves `engineProfile` nil. Unset or any value other than the on words
`1`, `true`, `yes`, `on` leaves the profiler off. An explicit configuration
always wins; `CBv2EngineProfileConfig(enabled: false)` forces it off even when
the environment variable is set.

With the profiler off, `EngineLoopV2.engineProfiler` is `nil` and every hook
is one optional check with no clock read, allocation, lock, or counter update.
No engine behavior, token, scheduling decision, or existing counter changes.
Removing the configuration, or setting the environment to `0`, restores the
parent path exactly.

## Captured data

Phases record `DispatchTime` uptime nanoseconds and keep exact count, total,
min, and max plus a bounded prefix of raw samples for nearest-rank percentiles:

| phase | interval |
|---|---|
| `engine.step` | one `engineStep` invocation after its suspension guard |
| `engine.plan` | `beginMTPPlan()` through `scheduler.plan()` (chained and general paths) |
| `engine.launch.chained` | chained step graph build and submission |
| `engine.launch.general` | unchained mixed-prefill/decode step graph build and submission |
| `engine.launch.mtp` | MTP round graph build and submission |
| `engine.finalize` | one `finalize` call |
| `engine.finalize.readback` | finalize's host readback, ending at the existing `readbackDoneNanos` read |

Events are fixed, low-cardinality counters: `engine.tick`,
`engine.plan.empty`, `engine.launch.chained`, `engine.launch.general`,
`engine.launch.mtp`, `engine.launch.failed`, `engine.finalize.entered`,
`engine.finalize.readback.completed`, and `engine.preemption`.

The receipt carries two counter groups:

- Scope-local counters reset by `beginEngineProfileObservation()`:
  `plannedRows`, `plannedTokens`, `droppedPhaseSamples`, phase samples, and
  events.
- Engine-lifetime counters read from existing engine state at the snapshot:
  `stepsExecuted`, `chainedSteps`, `preemptions`, `stepWallNanosTotal`,
  `decodeRowsTotal`, `layerSubmissionScopeSteps`,
  `layerSubmissionPromptStepsKept`, `certifiedTokenSteps`,
  `certifiedTokenRows`, and `offsetChainEvalSteps`, plus optional
  `packedPrefill` and `mtp` summaries.

The receipt never contains token ids, prompts, text, request ids, provider
ids, or model/checkpoint identities.

## Capture API and boundedness

`EngineV2` exposes `@_spi(Benchmarking)` methods:

```swift
@_spi(Benchmarking) import MLXLMCommon

let engine = makeEngine() // loopConfig.engineProfile = .init(...)
let baseline = try engine.beginEngineProfileObservation() // idle engine only
// ... run requests ...
await engine.shutdown()
let receipt = engine.engineProfileReceipt()
let json = try receipt.jsonData()
```

`beginEngineProfileObservation()` throws `profilerDisabled` when the profiler
is off, `engineBusy` while the scheduler has work or a step/forward-shape
build is in flight, and `scopeExhausted` at `UInt64.max`. Snapshots synchronize
on the engine queue and set `complete` only when the engine is idle. With
profiling off, `engineProfileReceipt()` returns `.disabled`.

State is engine-queue confined; no lock or allocation is taken on the step
path. Samples are preallocated to `maxSamplesPerPhase` (1...65536, default
4096) per phase when the profiler is created. Once a phase reaches the cap,
count/total/min/max continue to accumulate, `droppedPhaseSamples` increases,
and that phase reports `samplesComplete: false`; a nonzero drop count makes
its percentiles ineligible as a full-run qualification statistic.

Failed launches increment `engine.launch.failed` and add no launch phase
sample; a finalize readback that exits before completion adds no readback
sample. `plannedRows` and `plannedTokens` count only plans for steps that
launched; an empty general step increments `engine.plan.empty`.

## Receipt schema

The JSON schema is
[`engine-profile-receipt.schema.json`](engine-profile-receipt.schema.json)
(`schemaVersion: 1`). `CBv2EngineProfileReceipt.jsonData()` encodes with
sorted keys and pretty printing; `decode(from:)` round-trips it. Phase and
event arrays are sorted by name and omit unobserved entries.

`CBv2EngineProfilerTests` (Unit/Common) pins the schema key set, enum values,
round-trip, bounds, saturation, percentile math, and disabled receipt.
`CBv2EngineProfilerEngineTests` checks the disabled path, exact token parity
with profiling off/on on the scripted engine harness, scope reset, the
`complete` flag on a post-shutdown receipt, and recorded phases/counters
against the engine's own counters. `engineBusy` and `scopeExhausted` are
currently source-verified only; the scripted harness does not exercise them.

Host-level microbenchmark measurements of the disabled hooks and schema are in
the W2-83 report; GPU/end-to-end engine overhead on real model weights requires
the assigned hardware lane and is not claimed here.
