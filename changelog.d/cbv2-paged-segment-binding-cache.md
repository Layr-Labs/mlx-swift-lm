### Opt-in cached segment binding metadata for paged gather and scatter

- Segmented paged-KV gather/scatter passes rebuilt their small `bounds` and
  `value_offsets` metadata arrays on every binding pass, layer, decode step,
  verify window, and prompt chunk. `DARKBLOOM_CBV2_PAGED_SEGMENT_BINDING_CACHE=1`
  (exact `1`, default off) reuses the pair keyed by the exact binding class and
  segment page ranges/value offsets across `PagedCoveringRangeGather`,
  `PagedSelectedGather`, `PagedSelectedBlockGather` (solo and batched),
  `PagedBoundRowsTransfer`, and `PagedQuantizedSelectedGather`. Storage and
  fences are still read from the live group; the bounded (256-entry) cache
  holds only the tiny metadata arrays. Reverting to unset or any value other
  than `1` restores the parent per-pass construction exactly; no kernel,
  numeric, or token change. GPU/M5 qualification and provider forwarding are
  not included.
