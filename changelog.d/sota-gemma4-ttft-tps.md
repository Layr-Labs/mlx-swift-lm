### Gemma 4 TTFT and decode TPS engine optimizations

- **Single-pass Gemma 4 MTP verification (`Gemma4CBv2MTPDrafter`, `PagedLayerCache`, `PagedSegmentAttention`)**:
  - `Gemma4CBv2MTPDrafter` now enables `prefersBatchedRectangularAttention` and
    `batchesVerifyColumnsAsDecodeRows`.
  - `PagedLayerCache.attendRectangularColumns` checks `PagedMTPBatchedColumns`
    (`PagedMultiQueryAttention`, single KV scan across verify columns) before
    `attendColumnsAsDecodeRows` so full-attention D=512 layers share a single
    KV pass while sliding-window D=256 layers batch all `B * L` columns into
    one segmented decode dispatch instead of `L` serial dispatches.
  - `PagedMTPBatchedColumns.eligible` explicitly guards unquantized, symmetric,
    live rows within `maxLength` alongside `PagedLayerCache`'s diagnostic/fault
    guards.
- **Tuned Gemma 4 decode command-buffer ops (`Gemma4DecodeCommandBuffers`)**:
  - Raised `defaultOperations` from `100` to `400` (`DARKBLOOM_GEMMA4_CB_OPS`
    remains available as an override) so ~1,800–2,000-op Gemma 4 decode steps
    commit ~4–5 command buffers instead of 18–20 and stay under MLX's
    in-flight command-buffer cap.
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
