# v0.10.28 SDK-proven Train-B consolidation

Stacked cleanly on `Layr-Labs/mlx-swift-lm#676` (`b15302f9`), this Train-B consolidation lands 20 SDK-proven, zero-unproven-Metal-kernel PRs and flips proven-useful cache, memory, allocator, exact-math, scheduler, and MTP optimizations **ON by default** with explicit `=0`/`false`/`no`/`off` rollback switches:

- **ZDR / Media Prefix Contract (#622 + `w6-t4-cache-mlx` slice)**: Always-on ZDR (`memoryOnly`) enforcement across all prefix tiers (including `#676`'s early prefill-completion checkpoint publication), reconciled with `#675`'s leaf-first lineage tracking and checkpoint stride, plus opt-in media block-key v2 golden vectors & feature gates.
- **Default-ON Runtime, Memory & Exact-Math Wins (with `=0`/`false` kill-switches)**:
  - `#634` (`DARKBLOOM_CBV2_HYBRID_PREFIX_DEDUP`): resident hybrid prefix publication dedup.
  - `#639` (`DARKBLOOM_CBV2_IDLE_ALLOCATOR_CACHE_TRIM`): whole-process 5 s idle MLX buffer cache trim.
  - `#665` (`DARKBLOOM_CBV2_PAGED_ALLOCATOR_V2`): copy-free chunked paged-KV metadata growth & fragmentation-aware placement.
  - `#633` (`DARKBLOOM_CBV2_PAGED_SEGMENT_BINDING_CACHE`): bounded segment binding metadata cache (bit-identical).
  - `#631` (`DARKBLOOM_QWEN4_PAGED_SEGMENT_TAIL`): bounded-quantum paged-KV segment tails for qualified M5 A3B 512 MiB pools (fixed `Comment?` compile error in `PagedKVAllocationTraceTests.swift:126`).
  - `#644` (`DARKBLOOM_PREFIX_CACHE_FAST_ROW_ENCODE`): vectorized quantized checkpoint row encode (byte-identical).
  - `#636` (`DARKBLOOM_GEMMA4_VISION_POS_GATHER`): exact 2D vision position-embedding gather (bit-identical).
  - `#627` (`DARKBLOOM_CBV2_CHAIN_PAST_DEFERRED_WAITERS`): chained decode past deferred waiters (reconciled with `#676`'s `warmShortSuffixClaimID`).
  - `#637` (`DARKBLOOM_CBV2_MTP_MIXED_CARRY_ROUNDS`): mixed carry-ready/carry-missing MTP cohorts keep their positive depth.
- **Opt-in allocator pressure governor** (`#660`, `DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR=1`): release finalized graph roots and sample pressure every 50 ms; the default cache threshold requires 80% MLX memory pressure. Default off until B4/64K decode and TTFT A/B on M5 Ultra (the ungated governor cost 6–8% B4 decode and 10% cold 64K TTFT).
- **Opt-in mapped weights** (`#646`, `DARKBLOOM_MMAP_WEIGHTS=1`): lazy `MAP_PRIVATE` safetensors loading with parked warm reuse and owned storage for tiny arguments such as Gemma 4 layer scalars. Default off until the Gemma 4 correctness gate and decode A/B.
- **CI, Proof Gate & Harnesses**:
  - `#668`: per-chip NAX kernel enablement proof ledger & probe (no-op when unset).
  - `#674`: deterministic CBv2 replay & token-exactness harness + fix for `CBv2ConcurrencyIsolationFuzzTests` gauge-drain race on seed 7.
  - `#632`: CI shard balancer & process-group timeout with rebalanced `.github/test-shards.json`.
  - `#641`, `#655`, `#658`, `#661`, `#664`: offline `.28` big-bet qualification, Qwen4 ABBA protocol, inexact-candidate quality proof, paged KV/SSD checkpoint qualification, and allocator/graph memory proof harnesses.
