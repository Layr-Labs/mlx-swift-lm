### Paged KV allocator v2: copy-free metadata growth and fragmentation repair (default off)

- New opt-in `DARKBLOOM_CBV2_PAGED_ALLOCATOR_V2` switch for segmented paged-KV pools (accepted on words `1`, `true`, `yes`, `on`; unset and every other value keep the parent allocator).
- ON: chunked copy-free page metadata (`refCounts`, `generations`), chunked layout page map, sparse cached-page eviction queue, and per-segment bitmaps with indexed heaps for placement selection. Layout growth copies at most one bounded tail chunk per store instead of the whole page-indexed arrays; an empty cached tier owns no page-count-sized storage.
- ON: when no fully free run exists, a row layer finishes its hint segment's holes before hopping segments; parent fell through to the globally lowest free page and spread one row layer across many segments. Full-run placement order is unchanged.
- OFF: parent metadata arrays, parent layout map, parent free pages, placement order and byte-for-byte rollback. Placement changes only physical page ids; logical page order, partitions and attention arithmetic are unchanged.
- Tests: `UnitTests.PagedKVAllocatorV2Tests`; bench: `DARKBLOOM_CBV2_PAGED_ALLOCATOR_BENCH=1 swift test --filter PagedKVAllocatorV2BenchTests`; doc: `docs/engine-v2/paged-allocator-v2.md`. GPU/M5 token parity and production runs remain UNRUN (see report).
