### Qwen4-35B-A3B long-context prefill, decode, and MTP scaling (4K–200K+)

- **Default-enable M5 prefill NAX & pipelined GDN (`qwen4_moe` prefill)**:
  `DARKBLOOM_QWEN4_QSA_NAX`, `DARKBLOOM_QWEN4_QSA_INDEXER_NAX`, and
  `DARKBLOOM_QWEN4_GDN_PIPELINED` default on only for A3B on M5-family GPUs.
  Changed reduction order can affect selection, recurrent state and generated
  tokens. Use `0`/`false`/`no`/`off` per switch to restore legacy arithmetic.
- **Paged KV and selected gather**: Shared segments still target 64 MiB.
  Identified long-context A3B pools can use 512 MiB on M5; set
  `DARKBLOOM_QWEN4_PAGED_SEGMENT_MIB=64` to roll back. On M5 Ultra, A3B selected gather caches
  slot metadata and vectorizes copies. Segment refcounts cost expected O(1)
  per changed page. Rewinds reuse the uploaded prefix; extension and COW
  still upload the full page table. `DARKBLOOM_QWEN4_QSA_GATHER_V2=0` restores
  the scalar fused gather and parent page-table planning.
- **Wide decode scorer & multi-TG 11-bit coalesced radix Top-K**: A3B on M5
  Ultra only; `DARKBLOOM_QWEN4_QSA_SELECTOR_V2=0` restores the parent selector.
  Folded the
  4-SIMD-group (8.3 KB TG memory) scorer and 1,024-thread stride-1 coalesced
  3-pass 11-bit radix + 2-stage multi-TG parallel Top-K (`N > 8,192`, scaling
  past 524K context with exact `(key desc, index desc)` tie-breaking) into
  `Qwen4ExpDecodeSelector`, `Qwen4ExpWideSelect`, and `Qwen4ExpQSAIndexer`
  (emitting ascending `.uint32` block IDs directly so `Qwen4ExpQSA` drops
  redundant `MLX.sorted` launches).
- **M5 Ultra batched sparse decode**: Multi-column verify (`L = 2...6`) is
  opt-in with `DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH=1` and V2. M5 Max keeps
  per-row execution.
- **Long-context memory, sidecar donation, & MTP rollback**: A3B on M5 Ultra
  uses bounded mirrors (`DARKBLOOM_QWEN4_MIRROR_BOUNDED=0` restores doubling)
  and index capacity reuse (`DARKBLOOM_QWEN4_INDEX_CAPACITY_V2=0` restores
  the parent growth, rollback and B1 evaluation policy). Bounded
  `PagedLayerCache.mirrorCapacity` (16K-token steps above 32K) and
  `Qwen4ExpPooledIndex.growthCapacity` (4,096-block steps above 8,192 blocks),
  added balanced score tiles for A3B on M5 (`DARKBLOOM_QWEN4_QSA_SCORE_BALANCE=0`
  keeps the parent budget cap), preserved capacity
  buffers across `reconcileCommittedFrontier` and `Qwen4ExpMTP.trim`, included
  B=1 Qwen4 indexer sidecars in `innerState()` for in-place donation, and wired
  `Qwen4ExpDecodeSelector` into `Qwen4ExpGatheredQSA.attendDecode`.
