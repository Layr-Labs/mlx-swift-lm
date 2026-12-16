### Co-resident mapped weight loading (opt-in)

- Add default-off `DARKBLOOM_MMAP_WEIGHTS`: `MappedSafetensorsIndex` validates safetensors headers, dtypes and byte ranges and merges read tensors into page-aligned file ranges; `MappedWeightLoading` maps those ranges privately and builds zero-copy MLX tensor views, falling back to the stock loader for malformed, empty or oversized files.
- Dropped mappings park in a bounded LRU keyed by path, range and stat fingerprint for warm re-entry; `MappedWeightResidency` exposes active/parked counts, bytes, creations, reuses and copy-fallback bytes. `loadModelCheckpoint(urls:isRead:)` takes the mapped path only while the switch is on and the mapped loader returns a checkpoint.
- Add Unit tests for the pure index/range parser and Kernel parity/reuse tests; the Kernel suite needs the Metal library and remains unrun here.
