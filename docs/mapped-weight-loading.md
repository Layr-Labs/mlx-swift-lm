# Memory-mapped weight loading

> Last updated: 2026-12-20

`loadModelCheckpoint(urls:isRead:)` maps supported checkpoints when `DARKBLOOM_MMAP_WEIGHTS=1` (default off pending the Gemma 4 gate and decode A/B).
Unset or `DARKBLOOM_MMAP_WEIGHTS` set to `1`, `true`, `yes` or `on` (trimmed,
any case) enables mapping. `0`, empty or invalid values select the stock loader.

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
pointer. Tensors with fewer than eight elements get their own offset-zero
storage because MLX custom Metal kernels bind them in the constant address
space. This includes Gemma 4's BF16 `layer_scalar`. Larger tensors use strided
views with their own dtype and shape; Metal copies when the byte offset is
misaligned for the dtype. Data pages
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
mapping creations, reuses and zero-copy candidates versus fallback bytes
(accounting for small arguments and range-relative offset alignment).

## Tests and qualification

`Tests/MLXLMTests/Unit/Common/MappedSafetensorsIndexTests.swift` covers dtype
sizes, offset and range validation, page-aligned merging and fingerprint
semantics without MLX or a GPU. `Tests/MLXLMTests/Kernel/Common/MappedWeightLoadingTests.swift`
compares stock and mapped loads (array bytes, shapes, dtypes and metadata),
checks mapped range accounting and parked mapping reuse, and
checks malformed/empty fallback, scalar binding and backing lifetime.
Run `Gemma4MappedDecodeTests` alone with `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`
and `DARKBLOOM_GEMMA4_MMAP_FIXTURE` pointing at the local 26B QAT checkpoint.
Full paged MTP qualification remains a separate gate.
