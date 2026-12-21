# Multi-model speculative draft creation (default off)

- Adds `MultiModelSpeculativeDraftCoordinator` and
  `DARKBLOOM_MULTI_MODEL_SPECULATIVE_DRAFTS` (exact `1`; default off) to create
  auxiliary draft models for multiple co-resident main-model slots under one
  shared resident-memory budget, with priority ordering, measured-byte release,
  loader-failure fallback and slot unregistration.
- Adds `SpeculativeDecodingConfig(coordinator:slot:)`; `ChatSession` falls back
  to its parent generation path when the gate is off or the slot is deferred.
- No token, numeric, cache or checkpoint change; with the gate off no loader
  runs and the parent path is unchanged.
