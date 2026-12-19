# Memory-mapped weight loading

> Last updated: 2026-12-19

`loadModelCheckpoint(urls:isRead:)` uses the stock concurrent loader by default.
Only `DARKBLOOM_MMAP_WEIGHTS` set to `1`, `true`, `yes` or `on` (trimmed, any
case) opts into mapping. Leave it off for Gemma 4: with mapped weights, the
26B QAT 4-bit model produced the correct first token followed by zeros.

## Index and mapping

`MappedSafetensorsIndex` reads a shard's 8-byte header length and JSON header
without mapping the payload, validates every declared dtype, shape and byte
range against the file size, and merges the tensors accepted by the
caller's `isRead` filter into page-aligned file ranges. Dtypes are the
safetensors set MLX accepts (F32, F16, BF16, I64, I32, I16, I8, U64, U32, U16,
U8, BOOL, C64 and the 8-bit float encodings, which load as raw `uint8`
payloads).

`MappedWeightLoading` maps each read range with `mmap` as clean, private,
file-backed pages and wraps the range once in an `MLXArray` over the raw
pointer. Each tensor becomes a zero-copy strided view of that array with its
own dtype and shape; where an element offset is not naturally aligned for its
dtype, the view falls back to a copy and the tensor stays correct. Data pages
fault lazily on first use and remain reclaimable clean page cache instead of
anonymous allocations. Checkpoint metadata mirrors the stock loader: file
order, later-file-wins duplicate tensors, per-tensor file metadata and the
first non-empty file metadata.

## Bounds, parking and fallback

A single mapped range or tensor byte count above Int32.max (the Swift MLX shape
limit), a zero-byte tensor, an invalid header (including header lengths rejected
as UInt64 before narrowing) or any mapping error returns `nil`, so the stock
loader performs the load and owns errors and bytes. The index also rejects JSON
booleans in numeric shape/offset fields, matching the stock parser. Active mappings are owned by the MLX array that wraps
them and unmap when the last owner is released and the mapping is retired.
Ownerless mappings park in a bounded process-wide LRU (64 ranges, 64 GiB) keyed
by path, file offset, length and stat fingerprint (device, inode, size and
mtime). A later load of the same unchanged shard reuses the parked mapping
without a new `open`/`mmap`; the OS may still evict its clean pages.
`MappedWeightResidency.releaseParkedMappings()` drops only ownerless mappings,
and `MappedWeightResidency.snapshot()` reports active/parked ranges and bytes,
mapping creations, reuses and zero-copy versus copy-fallback bytes (range-relative offset alignment bound).

## Tests and qualification

`Tests/MLXLMTests/Unit/Common/MappedSafetensorsIndexTests.swift` covers dtype
sizes, offset and range validation, page-aligned merging and fingerprint
semantics without MLX or a GPU. `Tests/MLXLMTests/Kernel/Common/MappedWeightLoadingTests.swift`
compares stock and mapped loads (array bytes, shapes, dtypes and metadata),
checks mapped range accounting and parked mapping reuse, and
checks malformed/empty fallback. The package test suite has not run in this
worktree; the standalone parser harness covers the index cases and full Metal
qualification remains a separate gate.
