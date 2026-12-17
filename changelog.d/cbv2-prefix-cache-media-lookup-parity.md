### CBv2 prefix cache: media-compatible endpoint selection and parity witnesses

- `CBv2HybridPrefixCache.lookup` now filters endpoints by `mediaIdentity` and
  `mediaTargetOnly` (the same predicate `candidate()` already uses) before
  pinning one, and `EngineV2.hybridPrefixLookup` passes the request's media
  binding. Before, the lookup could return an arbitrary first endpoint from an
  unordered set; the engine then rejected it as `skippedPolicy` and never tried
  a compatible shallower match. Compatible single-endpoint hits, KV values,
  token sequence and manifest/durable formats are unchanged; rollback is
  reverting the filter and its two call arguments.
- No new runtime flag: `CBv2SchedulerConfig.enablePrefixCache` stays default
  `false`, and `request.prefixCacheEnabled == false` (used for ZDR
  `memory_only` on slots without a private RAM-only tier) still bypasses every
  lookup, probe, adoption, publication and donation path. Wall-clock TTL stays
  provider-owned; the SDK keeps monotonic LRU/pin/byte-budget eviction.
- Tests: `Tests/MLXLMTests/T4MLX*.swift` cover incremental agentic prompt
  block-boundary hash alignment, sub-block tail continuity and paged increment
  publication, token-value parity and prompt-contract/scope separation,
  repeated vs changed media-identity binding, recency/pin eviction retention,
  and ZDR `memory_only` non-read/non-write/non-consumption across snapshot,
  hybrid RAM, complete-checkpoint and DiffusionGemma resident paths plus the
  paged resident probe and DiffusionGemma restore-budget gates.
- Opt-in switches (all default OFF, exact rollback by unsetting):
  `DARKBLOOM_PREFIX_MEDIA_BLOCK_KEYS=1` adds the prefix-preserving
  `darkbloom-block-chain-v2-media` block chain for causal media-bound resident
  paged prefix entries (pre-media blocks stay byte-identical to v1);
  `DARKBLOOM_PREFIX_SHARED_MEDIA_PREFIX=1` shares pre-image checkpoints across
  different media identities within one tenant in the hybrid RAM bank;
  `DARKBLOOM_PREFIX_RECURRENT_PROMPT_END=1` lets the resident bank capture an
  unaligned prompt-end checkpoint for growing agentic turns on
  partition-independent models only (`chunkGrid` models are refused).
  `CBv2Request.memoryOnly` (default false) and
  `DARKBLOOM_PREFIX_REQUIRE_TENANT_SALT=1` (default OFF) conservatively disable
  shared prefix caches for ZDR requests and absent tenant salts, including
  `DiffusionGemmaResidentPrefixCache` and its engine restore budget. Test
  hooks on `CBv2PrefixFeatureFlags` inject enablement without process-wide
  environment state; the v2 media block-key layout remains an SDK proposal
  pending cross-repo golden vectors.
