### CBv2 engine profiler and counters (opt-in, default off)

- `CBv2EngineLoopConfig.engineProfile` (or `DARKBLOOM_CBV2_ENGINE_PROFILE`
  with `1`/`true`/`yes`/`on`) enables a new per-engine profiler in
  `EngineProfilerV2`: bounded phase samples for `engine.step`, `engine.plan`,
  chained/general/MTP launches, finalize, and finalize readback, plus nine
  fixed low-cardinality events and engine-truth counters in a versioned
  Codable receipt (`CBv2EngineProfileReceipt`, schema
  `docs/engine-v2/engine-profile-receipt.schema.json`). With it off, every
  hook is one nil-optional check with no clock read, allocation, lock, or
  counter update; engine behavior and tokens are unchanged. `EngineV2`
  exposes `@_spi(Benchmarking)` `beginEngineProfileObservation()` and
  `engineProfileReceipt()`. Tests: `CBv2EngineProfilerTests` and
  `CBv2EngineProfilerEngineTests`.
