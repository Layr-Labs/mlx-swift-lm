### Co-resident mapped weight loading

- Keep `DARKBLOOM_MMAP_WEIGHTS` opt-in (default off pending the Gemma 4 gate and decode A/B). `MappedSafetensorsIndex` validates headers, dtypes and byte ranges and merges read tensors into page-aligned ranges split at about 1 GiB. Tiny Metal arguments get offset-zero storage. Malformed, empty or oversized files fall back to the stock loader.
- Dropped mappings park in a bounded LRU keyed by path, range and stat fingerprint for warm re-entry; `MappedWeightResidency` exposes active/parked counts, bytes, creations, reuses and copy-fallback bytes. `loadModelCheckpoint(urls:isRead:)` takes the mapped path only while the switch is on and the mapped loader returns a checkpoint.
- Add Unit tests for the pure index/range parser and Kernel parity/reuse tests; the Kernel suite needs the Metal library and remains unrun here.
