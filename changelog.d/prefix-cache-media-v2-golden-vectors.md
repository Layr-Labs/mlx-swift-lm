### CBv2 prefix cache: media block-key v2 golden vectors, tenant-scoped shared media and ZDR parity

- Cross-repo media block-key v2 golden contract (agreement proposal): new
  `docs/prefix-media-block-key-v2.md`, shared vectors in
  `Tests/MLXLMTests/Resources/prefix_media_block_key_v2_vectors.json`, the
  standalone Go verifier `scripts/prefix-media-block-key-v2/main.go`, and
  Swift host witnesses lock v1/pre-media byte-identity, the
  `darkbloom.prefix-block-chain.v2.media`
  chain layout (36-byte length-prefixed extra key
  `identityDigest || u32be(firstMediaToken)` after `u32be(blockIndex)`), and
  the `media-v1:` scope binding. O2-MM and O2-DINF must adopt and pass the
  same vectors before enabling media keys jointly; platform `cacheplan` HMAC
  media keys remain a separate routing-key namespace until aligned.
- `CBv2PrefixMediaKey` fails closed when `firstMediaToken > UInt32.max`
  (returns nil) instead of clamping to `UInt32.max`. This is a pure rejection
  of malformed keys; valid v1 and v2 hashes are unchanged.
- Shared media prefix tenant binding: hybrid RAM bank extra-index entries are
  inserted only when the entry's media-bound scope equals the donor checkpoint
  identity's binding for the shared tenant salt, and looked up only when both
  that donor equality and the requester scope's equality to the requester
  identity's binding under the same tenant salt hold (plus target-only class,
  donor/requester first-media offsets, and position at or before both offsets
  and `shared.through`). A non-media request's tenant scope cannot resolve a
  media-bound checkpoint through the shared extra index even with default
  lookup parameters (default `matchMedia: false` accepts only its exact bound
  scope). With `DARKBLOOM_PREFIX_REQUIRE_TENANT_SALT=1`, nil, empty and
  whitespace-only tenant salts are refused for shared caching and for shared
  media lookup/indexing. Distinct non-empty authenticated salts are still
  required for tenant isolation; the nil/empty legacy namespace is unchanged
  while the flag is off.
- `CBv2Request.prefixMediaBlockKey` also fails closed when a request carries a
  request-level `positionState`, matching the documented no-out-of-band-position
  qualification for the opt-in media block chain.
- Cross-identity shared pre-image reuse requires the same bound causal media
  qualification with no request/media `positionState` or `deepstackEmbeddings`
  in `EngineV2+HybridPrefix` / `EngineLoopV2+HybridPrefix`; inherited
  foreign-media pre-media checkpoints are restamped into the adopter's
  media-bound scope on publication so reuse survives donor eviction. Proving
  tests cover both paths.
- ZDR and tenant gates (`allowsSharedPrefixCache` / `memoryOnly`) cover legacy
  snapshot lookup/donation, resident paged probe/publication, the hybrid RAM
  bank, durable complete/historical checkpoints, MTP planning/execution and
  the DiffusionGemma resident cache/persistence/restore budget (the
  DiffusionGemma resident identity refuses blank scopes independently of the
  tenant-salt flag; its restore budget follows `allowsSharedPrefixCache`).
  Recurrent prompt-end sub-block capture stays resident-bank only and refuses
  models flagged `chunkGrid` / `alignsRecurrentCheckpointsToPrefillChunks` or
  `requiresFixedPrefillChunkGrid`; models without those flags (e.g.
  Qwen3.6-35B-A3B MoE as configured) are not qualified for the opt-in, and
  durable checkpoints remain aligned. Added host/fixture tests for gated
  feature parity and continuity in one serialized Swift Testing suite
  `T4MLXPrefixCacheV2Tests` (`T4MLXPrefixCacheV2ZDRParityTests.swift` and
  `T4MLXPrefixCacheV2ContinuityTests.swift` extensions), plus a standalone lab-only host CPU
  microbenchmark `scripts/bench-prefix-media-block-keys.swift`. No GPU, M5 or
  real-weight qualification is claimed.
- All four opt-in switches (`DARKBLOOM_PREFIX_MEDIA_BLOCK_KEYS`,
  `DARKBLOOM_PREFIX_SHARED_MEDIA_PREFIX`,
  `DARKBLOOM_PREFIX_RECURRENT_PROMPT_END`,
  `DARKBLOOM_PREFIX_REQUIRE_TENANT_SALT`) and `memoryOnly` stay default OFF;
  rollback is unsetting the environment variable or reverting the isolated
  hunks. No numeric, kernel or existing durable/manifest format change.
