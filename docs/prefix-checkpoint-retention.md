# Complete-prefix checkpoint retention

Complete checkpoints retain computed state under the existing codec, scope,
admission and retirement contracts. Demand does not prove a cache hit, create
an execution profile or supply uncaptured state.

## Captured first, target and latest

`CBv2Request.prefixCheckpointTargetTokens` names an advisory repeated-prefix
length. `CBv2CheckpointRetention(stride: nil, hintTokens:resumedAt:)` retains at
most three committed checkpoints per recurrent or native historical donor:
the first actual capture for a cold donor, the deepest captured frontier at or
below usable demand, and the rolling latest. Roles can share one checkpoint.
Nil/zero demand preserves first/latest, subject to byte pressure. A resumed
donor does not recapture a new interior first; demand at or below its restored
boundary creates no new target. Absent/refused frontiers are never invented.

Native-contiguous and native-paged historical capture still require actual
uniform, query-aligned complete chunk ends below prompt end, the issued native
profile, assistant observation and existing no-preemption/no-pack geometry.
They cannot backdate target or assistant state to an interior position.
Ordinary historical attention instead uses its existing stride and proven
ring residency for supported interior windows. The retention roles are shared;
the capture geometries remain distinct.

`commitHistorical` and `commitContiguousHistorical` pass demand and restore
position to `stageHistorical`. Publication offers deepest, then target, then
first. Store refusal or writer contention can prevent a file; three retained
roles do not guarantee three durable files.

## Bytes and retirement

Reservations precede copy graphs. Contiguous preparation uses
`CBv2ContiguousHistoricalCheckpoint.reservationFootprint` to apply the existing
slot cap before constructing arrays, including native backing and assistant
bytes. Its actual reserved footprint enters the same staging policy as paged
historical windows.

Above admission-capacity/16 the per-donor policy sheds first, then target, keeping
an already admitted latest; this is not a hard /16 limit on that checkpoint
alone. The slot policy uses admission-capacity/8 for staged/publishing payloads
plus net in-flight replacement bytes. Detached retiring copies remain charged
to `AdmissionV2` until completion even when outside those policy counters.
Neither ratio measures physical peak or RSS. Rolling a latest can temporarily
own both the replacement and retiring copy.

`retireCaptured` keeps displaced captures with their native completion owner.
Export aliases retain backing until the batch finishes and consumers drop.
Failed required native completion retains actual owners and charges; it cannot
become a successful refund or ordinary capacity refusal. A demanded target can
add a retained copy and file with real cost; the count stays within three and
transient, full-load and assistant grants stay unchanged.

## Optional demanded range creation

Retention selects captured frontiers. A separate qualified recurrent COMPLETE
policy can create one aligned interior endpoint:

| `CBv2SchedulerConfig` field | Default | Meaning |
|---|---|---|
| `demandedShortCheckpointMinimumTokens` | `nil` | Arm short-prompt capture using the caller's unchanged effective-token floor. |
| `demandedCheckpointPartitionIncludesLongPrompts` | `false` | Explicit longer-prompt qualification extension; does not qualify an architecture. |
| `demandedLatestCheckpointMinimumTokens` | `nil` | Also end one range just below the prompt end (see [End-of-prompt boundary](#end-of-prompt-boundary)). Ignored while `demandedCaptureBoundaryMinimumTokens` is set. |

The SDK exposes the long flag with default `false`; the companion provider
uses it only in typed benchmark qualification construction. The short-prompt
partition adds no production long-prompt eligibility; the end-of-prompt boundary
below is separate and applies at any prompt length. Architecture and artifact
qualification belongs to the provider, not a model-family rule in this SDK.

Actual scheduling and deadline projection share `demandedCheckpointRange`.
The count-only `demandedShortCheckpointChunk` wrapper preserves existing short
callers. The target floors `min(hint, promptLength - 1)` to compatible
hash/query alignment. Zero demand, cache-disabled/unscoped input, media/position
state, adopters, preemption and permanent capture disarm keep ordinary geometry
in the short-prompt partition. The end-of-prompt boundary also applies to a
request that adopted a prefix, above its restore point.
Native historical capture is outside this recurrent opt-in and keeps its
exact-frontier rules.

### End-of-prompt boundary

A solo recurrent donor prefills in wide stripes, so without this setting its
deepest aligned range end can sit up to a stripe below the prompt end, and the
next turn of a growing conversation re-prefills that gap. With
`demandedLatestCheckpointMinimumTokens` set, a range also ends at
`latest = ⌊(promptTokens − 1 − 64) / alignment⌋ · alignment`
(`demandedLatestPromptEndMarginTokens = 64`, `alignment` the demanded boundary
grid). The cut is made only when `latest` falls inside the range and is at least
the minimum past the range's start, so a short tail stays one ordinary range;
only for a request that allows a checkpoint, with the prefix cache on, and with
write demand (no hint, or a hint at or above the minimum). Unlike the
short-prompt partition, it needs no cache scope: an unscoped request (a local
caller's) is captured and restored under the cache-level salt, so its next turn
reuses the boundary too. The capture-boundary partition qualifies requests the
same way. The margin keeps the
boundary inside the prefix the next turn shares after the template re-renders
the generation prompt. It composes with the short-prompt partition (computed
first), and the capture-boundary partition takes precedence. A cut range is
marked for capture, which keeps it out of packed prefill. Scheduling and the
first-token projection share the rule through `demandedCheckpointRange`.

For qualified longer prompts, the policy remembers the **actual proposed
range**, rather than deriving a global stripe grid. If a range `12288..<16384`
is split at demand `14336`, its request-local continuation records the start,
target, original end and armed solo stripe. The next compatible range reaches
`16384`, preserving the later ordinary endpoint. A 16,513-token donor with a
4,096-token solo stripe therefore uses these prefill counts:

| Policy | Counts |
|---|---|
| Ordinary | `4096, 4096, 4096, 4096, 129` |
| Qualified long partition | `4096, 4096, 4096, 2048, 2048, 129` |

One actual range becomes target plus its original end, adding at most one
prefill range under compatible uninterrupted geometry. This creates no state
at an uncomputed position. An original end equal to prompt end remains a
terminal range; it does not become an exportable interior checkpoint.

Only the final assigned range commits continuation state. A reservation
fallback or actual incompatible unarmed work clears it; pause or a plan with
no assigned work preserves it. Rollback restores the exact previous optional
state. Existing adoption, preemption and monotonic capture-disarm predicates
remain authoritative, so old carry cannot re-arm a refused donor. Under changed
resource/cohort geometry the endpoint may be lost instead of being forced.

Projection copies the same state, accounts for an in-flight optimistic token
cursor and charges the target and residual once. The extra projected step is
charged without raising a stripe, token budget, capacity cap or capture byte
grant. Additional captured state and writes remain charged to their actual
owners. Only actually shortened target/residual ranges avoid packed
prefill; ordinary packing is unchanged. Future ordinary packing can still
cause conservative forecast overprediction, as in the existing projection
contract; this is not a full future-packing simulator.

The actual recurrent capture/retention contract can then select first, target
and latest from the computed frontiers. A host geometry test proves selection,
not encrypted archive publication or model parity. A target below the first ordinary stripe
can become the first actual capture. Writer/refusal and admitted-owner bounds above still apply.

## Focused validation

From the SDK root, six retention/refusal/bookkeeping, three partition/projection
and seven continuation methods are XCTest host witnesses. The continuation
methods cover actual-origin endpoints, rollback, in-flight projection, real
capacity fallback, pause versus incompatible work, preemption and disarm.
After building and staging the matching Metal library below, run:

```sh
scripts/run-nested-suite.sh \
  'CBv2NativeHistoricalRetentionTests|CBv2DemandedCheckpointPartitionTests|CBv2DemandedCheckpointContinuationTests' \
  --disable-automatic-resolution --no-parallel
```

These host witnesses do not qualify a native codec, actual model output or
speed. The actual native-contiguous selector requires an existing external
strict fixture containing `provenance.json` and `tiny-bf16/`: context at least
1,024, vocabulary at least 32, hidden size at most 64, at most four layers and
the declared three MTP heads. Preserve actual asymmetric widths/dtypes and
default 128-token query geometry; do not fabricate a paged profile or override
query geometry. Reserve an exclusive Metal lane.

Use the pinned SDK toolchain or the recorded system Apple Swift 6.3.3
comparison toolchain, with a source-matched metallib. Build before the host or
native selectors. From the SDK root, its offline helper can create the bounded
asymmetric fixture; choose fresh temporary output paths:

```sh
/usr/bin/swift build --build-tests --disable-automatic-resolution -j 4
scripts/build-metallib.sh /tmp/checkpoint-qualification.metallib
scripts/stage-test-metallib.sh /tmp/checkpoint-qualification.metallib \
  "$(/usr/bin/swift build --show-bin-path)"
python3 scripts/prepare-mimo-native-retention-fixtures.py \
  --output /tmp/mimo-native-retention --asymmetric
MIMO_V26_SERIAL_NATIVE_TESTS=1 \
MIMO_V26_SERIAL_LOAD_FIXTURES=/tmp/mimo-native-retention \
scripts/run-nested-suite.sh \
  MiMoV26NativeHistoricalRetentionTests \
  --disable-automatic-resolution --no-parallel
```

When vendored at `libs/mlx-swift-lm`, first verify that the SDK's actual Cmlx
checkout matches the companion builder's source before using the companion's
`../../scripts/stage-test-metallib.sh "$PWD/.build/arm64-apple-macosx/debug"`
helper. The SDK-local staging script takes two arguments as shown above; the
companion helper takes one. Neither substitutes a metallib from another source
revision.

The first test captures a 897-token donor with hint 512, publishes actual frontiers
896/512/128, retires the donor and reopens encoded state for a 513-token fork.
It checks 512 saved tokens, zero replay and exact 24-token greedy continuation
against independent cold execution and reservation drain. Both MTP modes run:
every completed on-engine donor, warm fork and cold reference must execute
positive serial verification rounds and drafts; off has no MTP metrics. This
transport does not qualify provider encryption, SSD durability, full-model TPS
or native-paged runtime.

A second test runs a sampled, seeded 900-token donor. Sampled rows never
speculate on MiMo, so it records prompt history through
`checkpointsNonSpeculatingRows`. It publishes 896/512/128 without drafting,
with the same manifests and tensors as a greedy donor, and a sampled fork and
a greedy fork each restore 512 with zero replay and the cold tokens.

The closed source-matched original A4 control retained 896/128 and failed
its one owning MTP-off XCTest with two expected missing-512 assertions. The
first iteration throws at the absent archive; this establishes no original
MTP-on or warm-import behavior. Preserve its source/compiler/image/metallib
receipts. The earlier disk-aborted build attempts remain separate and are not
native before results.

The fork CI runs the retention6, partition3, continuation7 and native2 XCTest selectors
through the nonempty/no-skip wrapper after successful build/Metal staging. Its
MiMo opt-in applies only to the dedicated native selector. The generic full
suite may skip optional native/reference-hardware cases; those skips do not
replace the explicit required native witness. Keep actual source, compiler,
image, Metal, test counts and failures bound to each cut. None of these small
fixtures qualifies full-model long output, encrypted SSD cost or serving
promotion.

Source: [retention](../Libraries/MLXLMCommon/ContinuousBatchingV2/Prefix/CheckpointRetention.swift),
[staging](../Libraries/MLXLMCommon/ContinuousBatchingV2/Prefix/HistoricalCheckpointStaging.swift),
[native/historical capture](../Libraries/MLXLMCommon/ContinuousBatchingV2/Prefix/EngineLoopV2+HistoricalCheckpoint.swift),
[range policy](../Libraries/MLXLMCommon/ContinuousBatchingV2/Prefix/DemandedShortCheckpointRange.swift)
and [actual-range continuation](../Libraries/MLXLMCommon/ContinuousBatchingV2/Prefix/DemandedCheckpointContinuation.swift).

## Prefix-cache hit selection, media identities and parity witnesses

The resident RAM bank (`CBv2HybridPrefixCache.lookup`) now applies the same
`mediaIdentity` / `mediaTargetOnly` filter as `candidate()` before pinning an
endpoint. A compatible checkpoint at the same or a shallower radix match is
therefore selected instead of returning a mismatched first endpoint that the
engine would reject with `skippedPolicy`. This is a correctness fix in endpoint
selection: it changes no KV values, token sequence, manifest or durable file
format, and compatible single-endpoint lookups are unchanged. Rollback is exact:
revert the `matchMedia` filter in `HybridPrefixCache.swift` and the arguments in
`EngineV2+HybridPrefix.swift` (and delete `T4MLXHybridPrefixLookupMediaTests`).

No new runtime flag is introduced. Existing prefix-cache gates keep their
defaults: `CBv2SchedulerConfig.enablePrefixCache` remains `false`, so with
prefix caching off (or with `request.prefixCacheEnabled == false`) none of the
lookup, probe, adoption, publication, donation or complete-checkpoint paths run.
Wall-clock TTL and its `sliding`/`fixed` modes remain provider-owned
(`SSDPrefixCachePolicy` and `MemoryOnlyCheckpointPool`); the SDK owns monotonic
LRU recency, in-use pinning and byte-budget eviction.

`Tests/MLXLMTests/T4MLX*.swift` add host/engine witnesses for block-boundary
hash alignment on incrementally growing agentic prompts, sub-block continuity
(partial tails are never indexed until a whole block completes; exact block
multiples reserve the final token for logits), token-value parity and scope /
prompt-contract identity separation, repeated media-identity binding and
digest distinctness, recency/pin eviction retention, and ZDR `memory_only`
semantics.

`allowsSharedPrefixCache` gates shared prefix participation for ZDR
(`memoryOnly`) and cache-disabled requests across the legacy snapshot
lookup/donation path, the resident paged probe and publication path, the
hybrid RAM bank, durable complete and historical checkpoints, MTP planning
and execution, and the DiffusionGemma resident cache, persistence and
deferred restore budget. A request with `memoryOnly == true` (even when
`prefixCacheEnabled == true`) never reads, pins, publishes or consumes a
staged shared prefix entry on those paths, and DiffusionGemma yields no cache
identity so its resident lookup/capture, persistence and restore-budget
admission fail closed. Host tests cover snapshot and hybrid/durable
non-read/non-publish/non-consume with token parity, staged durable-ticket
non-consumption, and DiffusionGemma resident/restore-budget rejection. Wave-2
adds one serialized Swift Testing suite `T4MLXPrefixCacheV2Tests` (extensions
in `T4MLXPrefixCacheV2ZDRParityTests.swift` and
`T4MLXPrefixCacheV2ContinuityTests.swift`); exact per-tier assertions live in
those test files. The tests use `@Suite`/`@Test`/`#expect`/`#require` (no
XCTest) per `docs/async-xctest-recording.md`; one serialized suite keeps
process-global `CBv2PrefixFeatureFlags` overrides reset per test without
cross-suite interleaving. These are host/fixture witnesses only: GPU, M5 and real-weight
parity were not run, and the resident paged publication loop under
`memoryOnly` is gated in code but not qualified end to end on real weights.

## Opt-in media-aware block keys, pre-image sharing and sub-block prompt end

The four switches below default OFF and are read once per process from the
environment. Tests can inject enablement through `CBv2PrefixFeatureFlags`
(`setTestingOverride` / `resetTestingOverrides`) without depending on
process-wide environment state. When a switch is off its opt-in branches are
not entered and the parent path for that feature is preserved; rollback is
unsetting the variable (or reverting the isolated hunks named here). The
default-on media-compatible endpoint selection described in the previous
section always runs and is not one of these switches. No numeric kernel or
manifest format changes; token parity is preserved.

- `DARKBLOOM_PREFIX_MEDIA_BLOCK_KEYS=1` (BlockHasher.swift, CBv2Contracts.swift,
  PagedPrefixBlockIndex, EngineV2.makeResidentPrefixProbe,
  EngineLoopV2+PagedPrefix). Enables the media-aware block chain for the
  resident paged prefix index. Blocks strictly before the first media token
  keep the v1 hash byte-for-byte (`darkbloom-block-chain-v1`, domain
  `darkbloom.prefix-block-chain.v1`); a block overlapping or after the first
  media token hashes under `darkbloom-block-chain-v2-media` with domain
  `darkbloom.prefix-block-chain.v2.media`, adding one length-prefixed 36-byte
  extra key (`identityDigest` 32 bytes, then `u32be(firstMediaToken)`) after
  `u32be(blockIndex)` and before the block tokens. Every later block inherits
  the binding through `parent32`. A `firstMediaToken` outside
  `0...UInt32.max` fails closed (`CBv2PrefixMediaKey` is nil) instead of
  clamping. Media requests qualify only when they bind a
  `CBv2HybridPrefixIdentity` digest and use causal spans with no request-level
  `positionState`, media `positionState` or `deepstackEmbeddings`; unbound or
  bidirectional media stays cold.
- `DARKBLOOM_PREFIX_SHARED_MEDIA_PREFIX=1` (HybridPrefixCache.lookup/publish,
  EngineV2+HybridPrefix, EngineLoopV2+HybridPrefix). The resident recurrent
  bank indexes each bound media checkpoint in its media-bound scope as usual
  and, under the flag, additionally inserts pre-media checkpoints ending at or
  before the donor's first media token into the shared extra index under the
  original tenant salt; another media identity (same tenant, same target-only
  class) may restore one at or before its first-media token offset (state at
  `p` covers tokens `[0, p)`). Hybrid RAM bank extra-index entries are inserted
  only when the entry's media-bound scope equals the donor checkpoint
  identity's `binding(cacheSalt:)` under the shared tenant salt, and looked up
  only when both that donor equality holds and the lookup scope equals the
  requester identity's `binding(cacheSalt:)` under the same tenant salt (plus
  target-only class, non-nil donor/requester first-media offsets, and position
  at or before both first-media offsets and `shared.through`). Cross-identity
  shared reuse requires the same qualification as the media block-key path:
  bound media identity, causal spans, and no request-level `positionState`,
  media `positionState` or `deepstackEmbeddings`. When a request inherits a
  foreign-media pre-media checkpoint through the shared index and later
  republishes after the donor is evicted, publication restamps that checkpoint
  to the adopter's media identity and first-media bound `min(donorFirst,
  shared.through)` (production callers set `shared.through` to the requester's
  first-media offset) inside the adopter's validated tenant-bound scope, so the
  inherited checkpoint remains reusable by the adopter and same-tenant images
  instead of becoming a dead entry. With
  `DARKBLOOM_PREFIX_REQUIRE_TENANT_SALT=1`, shared media lookup/indexing
  refuses nil, empty or whitespace-only salts. Text/non-media requests never
  match media checkpoints: a lookup with default parameters accepts only
  entries in its exact bound scope, so a text tenant scope cannot reach a
  media-bound checkpoint through the shared extra index. Eviction/close removes
  both indexes. Tenant isolation still requires distinct non-empty
  authenticated salts: nil/empty salts keep the legacy unscoped namespace while
  `DARKBLOOM_PREFIX_REQUIRE_TENANT_SALT` is off, and the media scope binding is
  not a substitute for a tenant salt.
- `DARKBLOOM_PREFIX_RECURRENT_PROMPT_END=1` (EngineLoopV2+HybridPrefix,
  HybridPrefixCache.capture, CBv2RecurrentCheckpointGeometry). The resident bank
  also captures a recurrent checkpoint at an unaligned prompt end, so the next
  growing agentic turn restores the full previous prompt end instead of the
  last 256-token boundary. Models flagged
  `alignsRecurrentCheckpointsToPrefillChunks` (recurrent `chunkGrid`) or
  `requiresFixedPrefillChunkGrid` are refused: their prefill output depends on
  the partition and the short final partial range is not a restore boundary.
  Partition-dependent architectures that currently set neither capability flag
  (for example Qwen3.6-35B-A3B MoE as configured) are not qualified for this
  opt-in; do not enable it on them until the model capability is set and
  qualified. Capture is resident-bank only; durable complete checkpoints still
  require aligned boundaries. Host tests include the geometry/refusal helper (chunk
  grid), engine dispatch with flag-off versus flag-on matched tokens and
  chunk-grid / fixed-grid suppression, and token-parity witnesses; Wave-2 adds
  the continuity extension in `T4MLXPrefixCacheV2Tests`.
- `DARKBLOOM_PREFIX_REQUIRE_TENANT_SALT=1` and `CBv2Request.memoryOnly`.
  `memoryOnly` (default false, additive initializer parameter) forbids every
  shared prefix cache read/write even when `prefixCacheEnabled` is true, via
  the engine-family and tier gates above. `DARKBLOOM_PREFIX_REQUIRE_TENANT_SALT=1`
  additionally refuses shared caching for nil, empty and whitespace-only tenant
  salts, including the engine snapshot path, hybrid shared-media lookup and
  indexing, and the DiffusionGemma engine restore budget. The DiffusionGemma
  resident cache itself refuses nil, empty and whitespace-only scopes
  unconditionally, independently of this flag. Default off keeps legacy
  nil-salt local callers byte-identical. Provider bridges must map
  `memory_only` to `memoryOnly` (or `prefixCacheEnabled=false`) and supply a
  non-empty authenticated tenant `cacheSalt`.

### Media block-key v2 agreement proposal

The v2 byte layout is documented in
[prefix-media-block-key-v2.md](prefix-media-block-key-v2.md) as a cross-repo
agreement proposal, locked by shared golden vectors in
`Tests/MLXLMTests/Resources/prefix_media_block_key_v2_vectors.json`, the
standalone Go verifier [scripts/prefix-media-block-key-v2/main.go](../scripts/prefix-media-block-key-v2/main.go),
and Swift host witnesses. The vectors
pin v1/pre-media byte-identity, the
`darkbloom.prefix-block-chain.v2.media` chain layout with its 36-byte
length-prefixed extra key, and the `media-v1:` scope binding. This is not yet a
jointly enabled contract: O2-MM and O2-DINF must adopt and pass the same
vectors before enabling media keys jointly, and platform `cacheplan` HMAC media
keys are a separate routing-key namespace until aligned with this block-chain
format. All four switches above remain default OFF with exact rollback (unset
the environment variable or revert the isolated hunks).

`scripts/prefix-media-block-key-v2/generate_vectors.py` regenerates the schema-2
fixture byte for byte for traceability. `scripts/bench-prefix-media-block-keys.swift`
is a standalone lab-only host CPU microbenchmark of the v1 and v2-media chains
(Foundation + CryptoKit only, no MLX); it anchors its duplicate hash layout to
the committed v1 `block_hash_vectors.json` vector and a v2 media fixture block,
and is not M5 or GPU qualification.

The exact-256-token last-token boundary (provider/coordinator planner drops
`(tokens-1)/256` blocks and an exact 256-token prompt plans zero boundaries)
is unchanged in the SDK: `CBv2BlockHasher.maxLookupBlocks` still keeps one
live token. Changing the planned/advertised boundary set requires coordinated
sidecar/provider rollout (Track 4 platform/provider) and is recorded in the
T4-MLX recon report rather than flipped here.
