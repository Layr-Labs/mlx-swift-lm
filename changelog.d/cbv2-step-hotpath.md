### CBv2: opt-in cached paged-pool metadata and argmax scalar dimensions

- `DARKBLOOM_CBV2_STEP_HOTPATH=1` reads the paged pool's ordered group keys,
  ordered groups and quantized-storage flag from values built once at pool
  construction when the switch is on (`PagedKVPool.groupKeys`,
  `PagedKVBackend.usesQuantizedStorage`, `CBv2PagedWriteBoundary`), instead of
  re-sorting dictionary keys and re-deriving the flag on every decode step.
  `CBv2ParallelArgMax.pick` reuses
  its immutable `[vocab]` and `[parts]` int32 kernel inputs through a bounded
  cache. No arithmetic, scheduling or output changes; unset runs the parent
  per-step derivation and fresh scalar arrays.
- The cache is scoped to all models reaching the shared CBv2/paged path and
  does not change any shared default.
