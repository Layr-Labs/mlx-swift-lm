### Qwen4-35B-A3B long-context prefill, decode, and MTP scaling (4K–200K+)

- **Default-enable M5 prefill NAX & pipelined GDN (`qwen4_moe` prefill)**:
  `DARKBLOOM_QWEN4_QSA_NAX`, `DARKBLOOM_QWEN4_QSA_INDEXER_NAX`, and
  `DARKBLOOM_QWEN4_GDN_PIPELINED` are now enabled by default for Qwen4 prefill
  tiles in both Debug and Release builds on NAX / Apple Silicon GPUs, matching
  production prefill throughput while keeping decode and MTP verification on
  their bit-exact kernels. Each switch remains killable via `0`/`false`/`no`/`off`.
- **Single-pass paged KV segments & O(1) page-table tracking**: Raised
  `PagedKVSegmentLayout.defaultTargetBytes` to 512 MiB (8,192 usable 32 KiB
  pages per segment, covering >222K tokens B=1 in a single gather pass), cached
  slot metadata per `(kvHead, slot)` with vectorized `vec<T, 4>` copies in
  `PagedSelectedBlockGather`, and replaced O(L/16) page-table scans/uploads
  with incremental segment refcounts and reused device page-table buffers.
- **Wide decode scorer & multi-TG 11-bit coalesced radix Top-K**: Folded the
  4-SIMD-group (8.3 KB TG memory) scorer and 1,024-thread stride-1 coalesced
  3-pass 11-bit radix + 2-stage multi-TG parallel Top-K (`N > 8,192`, scaling
  past 524K context with exact `(key desc, index desc)` tie-breaking) into
  `Qwen4ExpDecodeSelector`, `Qwen4ExpWideSelect`, and `Qwen4ExpQSAIndexer`
  (emitting ascending `.uint32` block IDs directly so `Qwen4ExpQSA` drops
  redundant `MLX.sorted` launches).
- **M5 Max batched sparse decode & multi-column MTP verify (`B > 1, L = 1...6`)**:
  Enabled `applegpu_g17s` in `Qwen4ExpBatchedSparseQSA` / `Select` / `WideSelect`
  and generalized batched sparse selection, gather (`PagedSelectedBlockBatch`),
  and attention across `L = 1...6` verify columns.
- **Long-context memory, sidecar donation, & MTP rollback**: Bounded
  `PagedLayerCache.mirrorCapacity` (16K-token steps above 32K) and
  `Qwen4ExpPooledIndex.growthCapacity` (4,096-block steps above 8,192 blocks),
  added balanced 64-aligned score-tile splits past 128K, preserved capacity
  buffers across `reconcileCommittedFrontier` and `Qwen4ExpMTP.trim`, included
  B=1 Qwen4 indexer sidecars in `innerState()` for in-place donation, and wired
  `Qwen4ExpDecodeSelector` into `Qwen4ExpGatheredQSA.attendDecode`.
