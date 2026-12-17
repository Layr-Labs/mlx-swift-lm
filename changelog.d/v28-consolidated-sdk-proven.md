---
summary: Consolidate 20 SDK-proven Train-B PRs onto #676 with proven-useful features default-ON and kill-switches preserved
---

### Summary
Stacked cleanly on `Layr-Labs/mlx-swift-lm#676` (`b15302f9`), this Train-B consolidation lands 20 SDK-proven, zero-unproven-Metal-kernel PRs and flips proven-useful cache, memory, allocator, exact-math, scheduler, and MTP optimizations **ON by default** with explicit `=0`/`false`/`no`/`off` rollback switches:

- **ZDR / Media Prefix Contract (#622 + `w6-t4-cache-mlx` slice)**: Always-on ZDR (`memoryOnly`) enforcement across all prefix tiers (including `#676`'s early prefill-completion checkpoint publication), reconciled with `#675`'s leaf-first lineage tracking and checkpoint stride, plus opt-in media block-key v2 golden vectors & feature gates.
- **Default-ON Runtime, Memory & Exact-Math Wins (with `=0`/`false` kill-switches)**:
  - `#634` (`DARKBLOOM_CBV2_HYBRID_PREFIX_DEDUP`): resident hybrid prefix publication dedup.
  - `#639` (`DARKBLOOM_CBV2_IDLE_ALLOCATOR_CACHE_TRIM`): whole-process 5 s idle MLX buffer cache trim.
  - `#660` (`DARKBLOOM_CBV2_ALLOCATOR_GOVERNOR`): busy-step allocator pressure governor & finalized step graph root release.
  - `#665` (`DARKBLOOM_CBV2_PAGED_ALLOCATOR_V2`): copy-free chunked paged-KV metadata growth & fragmentation-aware placement.
  - `#633` (`DARKBLOOM_CBV2_PAGED_SEGMENT_BINDING_CACHE`): bounded segment binding metadata cache (bit-identical).
  - `#631` (`DARKBLOOM_QWEN4_PAGED_SEGMENT_TAIL`): bounded-quantum paged-KV segment tails for qualified M5 A3B 512 MiB pools (fixed `Comment?` compile error in `PagedKVAllocationTraceTests.swift:126`).
  - `#644` (`DARKBLOOM_PREFIX_CACHE_FAST_ROW_ENCODE`): vectorized quantized checkpoint row encode (byte-identical).
  - `#646` (`DARKBLOOM_MMAP_WEIGHTS`): lazy zero-copy `MAP_PRIVATE` safetensors weight loader with parked warm reuse (fixed `UInt8(truncatingIfNeeded:)` trap in `MappedSafetensorsIndexTests.rangeBytesMatchPayload()`).
  - `#636` (`DARKBLOOM_GEMMA4_VISION_POS_GATHER`): exact 2D vision position-embedding gather (bit-identical).
  - `#627` (`DARKBLOOM_CBV2_CHAIN_PAST_DEFERRED_WAITERS`): chained decode past deferred waiters (reconciled with `#676`'s `warmShortSuffixClaimID`).
  - `#637` (`DARKBLOOM_CBV2_MTP_MIXED_CARRY_ROUNDS`): mixed carry-ready/carry-missing MTP cohorts keep their positive depth.
- **CI, Proof Gate & Harnesses**:
  - `#668`: per-chip NAX kernel enablement proof ledger & probe (no-op when unset).
  - `#674`: deterministic CBv2 replay & token-exactness harness + fix for `CBv2ConcurrencyIsolationFuzzTests` gauge-drain race on seed 7.
  - `#632`: CI shard balancer & process-group timeout with rebalanced `.github/test-shards.json`.
  - `#641`, `#655`, `#658`, `#661`, `#664`: offline `.28` big-bet qualification, Qwen4 ABBA protocol, inexact-candidate quality proof, paged KV/SSD checkpoint qualification, and allocator/graph memory proof harnesses.
