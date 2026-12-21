### Return idle CBv2 processes' freed MLX buffer cache (opt-in)

- MLX keeps freed buffers in a process-wide cache up to `Memory.cacheLimit`.
  A CBv2 engine's idle branch already releases eager row bindings and, after
  30 s, retained free KV segments, but nothing in the SDK returned the
  freed-buffer cache to the OS once every engine in the process was idle.
- `DARKBLOOM_CBV2_IDLE_ALLOCATOR_CACHE_TRIM=1` (also `true`, `yes`, `on`;
  trimmed, case-insensitive; read once per process) registers each running
  `EngineLoopV2`. Once every registered engine has been continuously idle
  for 5 s, with no scheduled, in-flight or draining work on any of them, one
  engine synchronizes the default stream and calls `Memory.clearCache()`,
  once per continuous all-idle span. Work resets the span; a 30 s retained-KV
  release starts a fresh window so its freed backing is returned too. Active
  weights, KV storage and graphs are untouched; tokens are identical.
- Default off: unset or any other value runs none of the new code and leaves
  the MLX cache as before. No cache-limit or memory-limit setting changes.
  The provider's LaunchAgent does not forward this key yet (its own
  whole-Mac idle sweep and 8 GiB cache cap already apply); forwarding is a
  follow-up.
- Tests: `CBv2IdleAllocatorCacheTrimTests` (switch parsing, pure ledger,
  off path, token parity, co-resident busy engine holds back the trim, and a
  GPU-gated `Memory.cacheMemory` drop proof).
