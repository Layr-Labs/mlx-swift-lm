# Paged KV allocator v2 (default off)

Switch: `DARKBLOOM_CBV2_PAGED_ALLOCATOR_V2`. Accepted on values: `1`, `true`, `yes`, `on` (trimmed, any case). Unset and every other value keep the parent allocator byte for byte. The switch is resolved once at segmented `PagedKVPool` construction; fixed-slab pools ignore it.

## What the parent allocator does

- `PagedKVGroup.prepareGrowth` snapshots `refCounts`, `generations` and `PagedKVFreePages`; appending one segment extends three page-indexed arrays in `PagedBlockFreeQueue` (about 13 B/page even when no page is cached) plus the bitmaps and run counts, so every growth transaction copies pages proportional to the current pool size. `PagedKVSegmentLayout.adding` also copies the flat `segmentForPage` map (4 B/page) on every appended range.
- Placement fills the hint's run, then a fully free run in the hint segment, then the roomiest segment's first full run, then the globally lowest uncached page. The last fallback ignores holes in the hint's segment, so one row layer can hop across many segments when no fully free run exists anywhere.

## What v2 changes

- **Copy-free metadata.** `PagedKVPageMetadata` stores page-indexed values in 1024-entry chunks; appending new address ranges copies at most one partial tail chunk and allocates new chunks for the rest. The parent flat array remains the off mode. `PagedKVSegmentLayout(chunkedPageMap: true)` uses `PagedKVChunkedPageMap` with the same bounded tail-copy property and identical `ranges`/`segmentIndex` results.
- **Sparse cached tier.** `PagedKVBlockFreeQueueV2` keeps only dictionary links for cached pages; an empty tier allocates no page-count-sized storage. Uncached free pages live in per-segment bitsets, so extending a segment does not rewrite earlier segments' bitmaps.
- **Indexed placement.** The lowest segment with an uncached page is kept in a heap with O(log segments) updates on empty/nonempty transitions. The roomiest-segment heap is rebuilt lazily in O(segments) only when a query runs after a segment's full-run count changed, avoiding per-change heap maintenance on hot allocate/release paths.
- **Fragmentation repair.** After the parent's hint-run and same-segment full-run rules, if the hint segment has holes but no fully free run of its own, v2 fills those holes (after the hint, then before it) before moving to another segment's roomiest full run or the lowest free page. The parent skipped directly to the roomiest other segment or globally lowest free page, which could spread one row layer across many segments. This changes only the physical page id chosen for a write; the partition plan, page order, page contents and attention arithmetic are unchanged.
- **Lazy trim accounting.** `trimSegments` still retires whole free segments highest-index first while preserving reservations, cached-prefix budget and the parent's `willRetire` / generation bump order.

## Rollback and scope

- Switch off at construction selects the parent `PagedKVFreePages`, parent flat `refCounts`/`generations`, parent `segmentForPage` map and parent placement; no v2 placement, chunk or heap code runs. Fixed-slab pools always use the parent path.
- The switch is a generic segmented-pool allocator switch, not a model or chip gate: it changes physical placement and host metadata storage, not numerics. It is default off pending GPU/M5 token-parity and throughput qualification. It is not forwarded by the provider yet; d-inference `LaunchAgent` passthrough is a follow-up.
- Caveat: when no fully free run exists, hole-staying may put non-consecutive local pages of one 16-page partition in the same segment (still one segment binding). Parent would have used the lowest free page elsewhere; either way partition math is unchanged.

## CPU lab measurements (M3 Ultra host, load 65, 2026-12-16; harness over the actual allocator files, stub layout ranges)

| arm | parent | v2 | copies (values) |
|---|---|---|---|
| Metadata growth: 131,072 pages, 64 growths of 512 pages (`PagedKVPageMetadata`, best of 3) | 14.32 ms | 3.29 ms | parent estimated 8,388,608 (flat array per growth); v2 16,384 (bounded tail chunks) |
| Layout map growth: same 131,072 pages / 64 growths (`PagedKVChunkedPageMap`) | 0.049 ms | 0.016 ms | parent estimated 8,388,608; v2 16,384 |
| Recycle 50,000 allocate/release pairs, 64 segments x 1,024 usable pages | 8.52 ms | 5.75 ms | same page sequence (same_sequence=true) |
| Fragmented hint: hint=139 in segment 2, holes in segments 0 and 2 | 10 (segment 0) | 160 (segment 2) | v2 holePlacements=1 |

These are CPU host allocator numbers under shared-host load, not production serving numbers. Earlier run on the same files under load 140: metadata 11.40 ms -> 2.45 ms, layout map 0.087 ms -> 0.022 ms, recycle 6.45 ms -> 2.37 ms. Unrun: GPU/M5 token parity, Metal segment residency, full model tests, provider integration.

## Tests and bench

- Unit (CPU, no Metal): `swift test --filter UnitTests.PagedKVAllocatorV2Tests`. Covers the switch parser, fixed/two-segment parent parity, roomiest/full-run parity, fragmented-hint repair vs parent, chunked layout map parity with bounded copy counts, bounded metadata tail copies and value semantics, sparse cached queue order. The standalone CPU harness over the actual allocator source files passed the same assertions; the SwiftPM suite itself is marked UNRUN until the shared host build completes (see W2-67 report).
- Bench (CPU, opt-in): `DARKBLOOM_CBV2_PAGED_ALLOCATOR_BENCH=1 swift test --filter PagedKVAllocatorV2BenchTests`. Measures chunked vs flat metadata growth time/copy counts, layout growth copies, and placement stats on a synthetic fragmentation trace.
- GPU/M5 exactness, token parity across plain/MTP/B=1-4/restored prefixes, long-context memory and throughput are UNRUN until an assigned T3-HW lane; do not enable on a serving chip without that qualification.
