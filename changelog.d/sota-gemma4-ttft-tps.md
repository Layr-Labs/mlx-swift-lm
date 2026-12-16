### Gemma 4 TTFT and decode TPS engine optimizations

- **Single-pass Gemma 4 MTP verification (`Gemma4CBv2MTPDrafter`, `PagedLayerCache`, `PagedSegmentAttention`)**:
  - `DARKBLOOM_GEMMA4_MTP_RECT_VERIFY=1` opts the Gemma 4 26B-A4B geometry on
    M5 Ultra into `prefersBatchedRectangularAttention` and
    `batchesVerifyColumnsAsDecodeRows` together. Unset keeps the parent B-wide
    column loop, idle polling and serial argmax. `1` enables idle wake, parallel
    argmax and qualified rectangular attention. `0` or an invalid master value
    disables all three, overriding diagnostics. With the master unset, enable
    one diagnostic at a time using `DARKBLOOM_GEMMA4_IDLE_WAKE=1`,
    `DARKBLOOM_GEMMA4_PARALLEL_ARGMAX=1` or `DARKBLOOM_GEMMA4_RECT_ATTENTION=1`.
    The command-buffer knob is independent.
    Restart after changing these settings.
  - `PagedLayerCache.attendRectangularColumns` checks `PagedMTPBatchedColumns`
    (`PagedMultiQueryAttention`, single KV scan across verify columns) before
    `attendColumnsAsDecodeRows` so full-attention D=512 layers share a single
    KV pass while sliding-window D=256 layers batch all `B * L` columns into
    one segmented decode dispatch instead of `L` serial dispatches.
  - `PagedMTPBatchedColumns.eligible` explicitly guards unquantized, symmetric,
    live rows within `maxLength` alongside `PagedLayerCache`'s diagnostic/fault
    guards.
- **Gemma 4 decode command buffers:** Keep 100 operations by default. Set
  `DARKBLOOM_GEMMA4_CB_OPS=400` to measure larger buffers, `100` for the
  parent limit, or `0` for MLX defaults. This override is independent of verification.
- **Gemma 4 idle wake and parallel argmax sampling (`Gemma4TextModel`, `Gemma4Model`, `MLXVLM.Gemma4`)**:
  - Conformed `Gemma4TextModel`, `Gemma4Model`, and `MLXVLM.Gemma4` to
    `CBv2IdleWakeModel` (`cbv2WakesIdleEngine: true`,
    `cbv2IdleWakeLongBackoff: true`, `cbv2IdleWakeCoalesce: false`) so idle
    engines pick up arriving requests immediately instead of waiting on a 1 ms
    poll timer.
  - Conformed all three to `CBv2ModelCapabilityProviding` with
    `parallelArgMaxSampling = true`, routing 262K-vocab argmax and non-finite
    checks through `CBv2ParallelArgMax`.
- **Finishing waiters:** The decode-hold exemption is disabled even when
  `DARKBLOOM_CBV2_FINISHING_PROMPT_LANE` or the host enables partial-cap bypass.
  Draft width can change the winning waiter and invalidate time and KV estimates.
  Repeated admissions could also reset the hold and starve an older partial.
- **Cached SSE `JSONEncoder` (`ServerSentEventEncoder`)**:
  - `ServerSentEventEncoder.encode(_:)` now reuses a per-thread cached
    `JSONEncoder` (stored in `Thread.current.threadDictionary`, configured with
    `[.sortedKeys, .withoutEscapingSlashes]`) instead of allocating a fresh
    encoder on every streamed token.
