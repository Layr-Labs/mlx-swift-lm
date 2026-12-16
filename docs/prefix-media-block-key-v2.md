# Prefix media block key v2 and cross-repo golden vectors

Last updated: 2026-12-16.

This is the cross-repo agreement proposal for media-aware prefix block keys
between the mlx-swift-lm SDK (`CBv2BlockHasher`, `CBv2PrefixMediaKey`,
`CBv2HybridPrefixIdentity`), the d-inference provider prefix cache and the
darkbloom-platform coordinator planner. It is normative for the v2 media block
chain and media scope binding below. The production Swift code and the four
opt-in prefix flags are unchanged by this document; the format is locked by
the shared golden fixture and must not drift between repositories.

The golden vectors live in
`Tests/MLXLMTests/Resources/prefix_media_block_key_v2_vectors.json`
(`schema_version` 2) and are consumed by
`Tests/MLXLMTests/T4MLXPrefixMediaBlockKeyV2VectorTests.swift` and the
standalone Go verifier in `scripts/prefix-media-block-key-v2/`. Any Go or
Swift implementation that emits or consumes these block keys must reproduce
the fixture byte for byte.

## Common encoding

- `u32(x)` is unsigned 32-bit big-endian; `u64(x)` is unsigned 64-bit
  big-endian.
- `domain` strings are raw UTF-8 bytes with **no** length prefix.
- `contract` and `scope` are UTF-8 byte strings prefixed by `u32` of their
  UTF-8 byte length (not character count), followed by those bytes.
- Tokens are non-negative integers no greater than `UInt32.max`, encoded as
  `u32(token)` in prompt order. A block always contains exactly `blockSize`
  tokens; prompt tails shorter than one block are never hashed.
- `parent32` is 32 zero bytes for block index 0 and the previous block hash
  for every later block. Each hash therefore commits to the entire prefix
  through the end of its block.

## v1 token-only block chain

Version: `darkbloom-block-chain-v1`.
Domain: `darkbloom.prefix-block-chain.v1`.

For block index `i` (`0`-based) with tokens `t_0 ... t_{blockSize-1}`:

```
h_i = SHA256( domain_v1
              || u32(len(contract_utf8)) || contract_utf8
              || u32(len(scope_utf8))    || scope_utf8
              || parent32
              || u32(blockIndex)
              || u32(t_0) || ... || u32(t_blockSize-1) )
```

`chainHashes(tokens:)` returns `[h_0, ..., h_{k-1}]` for
`k = min(floor(len(tokens) / blockSize), max(0, maxBlocks ?? ∞))`.
`maxBlocks` caps the lookup/publication depth without changing any hash.
`maxLookupBlocks(tokenCount:)` remains `max(0, tokenCount - 1) / blockSize`
so at least one token stays live for logits.

## v2 media-aware block chain

Version: `darkbloom-block-chain-v2-media`.
Domain: `darkbloom.prefix-block-chain.v2.media`.

The scope in this chain is always the original tenant/authenticated scope
string. It is **not** replaced by the media scope binding below.

For block index `i`, let `end = (i + 1) * blockSize`:

- If `end <= firstMediaToken`, the block is pre-media and hashes exactly as
  v1: v1 domain, no extra key, same contract/scope/parent/index/tokens. Its
  bytes are identical to `chainHashes(tokens:)[i]` for every pre-media block,
  including when following an earlier pre-media block. Blocks therefore form
  a pre-media prefix (v1 hashes) followed by media-bound blocks.
- Otherwise (the block overlaps or follows the first media token):

```
h_i = SHA256( domain_v2
              || u32(len(contract_utf8)) || contract_utf8
              || u32(len(scope_utf8))    || scope_utf8
              || parent32
              || u32(blockIndex)
              || u32(36)
              || identityDigest(32 bytes)
              || u32(firstMediaToken)
              || u32(t_0) || ... || u32(t_blockSize-1) )
```

The extra key is exactly 36 bytes: the opaque 32-byte `identityDigest`
followed by `u32(firstMediaToken)`. It is length-prefixed with `u32(36)`
after `u32(blockIndex)` and before the block tokens. Every later block
inherits the media binding through `parent32`. Because block ends grow
monotonically, once a block overlaps the first media token all later blocks
are media-bound as well.

### Media key validity

`CBv2PrefixMediaKey(identityDigest:firstMediaToken:)` is fail-closed:

- `identityDigest.count` must equal 32.
- `0 <= firstMediaToken <= UInt32.max`. `firstMediaToken == UInt32.max` is
  valid (all realistic blocks end at or before it and hash as v1).
- Any digest of another length, a negative `firstMediaToken`, or a value
  above `UInt32.max` is invalid and the initializer returns `nil`. Values
  above `UInt32.max` are never clamped.

The identity digest is opaque to the hash contract. The provider derives it
from evaluated media (embeddings, ordered spans, attention and complete
request positions), never from pixels or raw tensor bytes. A matching digest
is necessary but not sufficient by itself for media checkpoint reuse; existing
exact/target-only/position compatibility checks still apply. A request
qualifies for the media block key only when it carries a bound
`CBv2HybridPrefixIdentity`, a causal media span and no request-level
`positionState`, media `positionState` or `deepstackEmbeddings`; unbound or
bidirectional media stays cold.

## Media scope binding (`media-v1:`)

Internal `CBv2HybridPrefixIdentity.binding(cacheSalt:)` derives the
checkpoint/durable-store scope for bound media requests from the original
authenticated tenant scope and the identity digest:

```
"media-v1:" || lowercase_hex( SHA256(
    "darkbloom.hybrid-media-scope.v1"
    || flagByte                      // 0 when cacheSalt == nil, 1 otherwise
    || u64(len(salt_utf8)) || salt_utf8
    || identityDigest(32 bytes) ) )
```

- `cacheSalt == nil` and `cacheSalt == ""` differ through the flag byte.
- Text requests (no hybrid media identity) keep the original `cacheSalt`
  string byte for byte and never get a `media-v1:` scope.
- Call the binding once on the original authenticated scope; never rebind an
  already-bound scope. `CBv2Request.checkpointCacheSalt` exposes this resolved
  scope to staging and receipts while `CBv2Request.cacheSalt` remains the
  original value.
- The scope used inside the v2 block-chain hash remains the original tenant
  scope string, not this `media-v1:` binding.

## Separate coordinator routing-key namespace

The platform coordinator cache-plan keys named `media-prefix-v1` and
`media-chunk-v1` (HMAC-derived routing/cache-plan keys) are a separate
routing-key namespace. They are not this block-chain format, are not
interchangeable with `CBv2BlockHasher` v1/v2 hashes or with `media-v1:`
scopes, and must not be compared byte for byte with them. This document and
its vectors cover the SDK/provider block keys.

## Golden vectors

`prefix_media_block_key_v2_vectors.json` (`schema_version`: 2) contains:

- `chain_cases`: block sizes 4 and 256; contracts/scopes including
  `agentic/v1`, `agentic/v2`, `tenant-golden`, `tenant-other`, and a unicode
  plus long multibyte contract/scope case; deterministic explicit tokens
  including `0`, `4000000000` and `UInt32.max`; expected `v1_chain_hashes`.
- `chain_cases[].media_cases`: at least two distinct 32-byte identity digests
  per chain case; the two primary chain cases (`bs4-agentic-tenant` and
  `bs256-agentic-tenant`) cover `firstMediaToken` at `0`, `blockSize - 1`,
  `blockSize`, `blockSize + 1`, `2 * blockSize`, last-block and end-of-prompt
  boundaries, and `UInt32.max`, while the smaller sensitivity chain cases carry
  focused media cases; expected `media_chain_hashes`. Pre-media blocks must
  equal `v1_chain_hashes` at the same index; media-overlapping blocks must
  differ from v1.
- `media_scope_binding_cases`: `cacheSalt` nil, empty string,
  `tenant-golden` and a unicode salt, each with two digests, with expected
  `media-v1:` scope strings.
- `invalid_media_key_cases`: digest length 31, `firstMediaToken` `-1`, and
  `firstMediaToken` `UInt32.max + 1`; all must construct `nil`.
- `max_blocks_cap_cases`: v1 expectations for `maxBlocks` 0, finite and above
  the whole-block count, and media-chain expectations for `maxBlocks` 0, 1 and
  2.
- `cross_checks`: scope/contract sensitivity (all blocks differ), distinct
  digest separation (pre-media equal, media blocks differ), media-vs-v1
  divergence and unicode-vs-ascii separation.

Validation:

```sh
python3 scripts/prefix-media-block-key-v2/generate_vectors.py /tmp/vectors.json
cmp /tmp/vectors.json Tests/MLXLMTests/Resources/prefix_media_block_key_v2_vectors.json

cd scripts/prefix-media-block-key-v2
go run . ../../Tests/MLXLMTests/Resources/prefix_media_block_key_v2_vectors.json

MLX_ENABLE_TF32=0 swift test --build-system native --jobs 4 \
  --disable-automatic-resolution \
  --filter 'T4MLXPrefixMediaBlockKeyV2VectorTests'
```

The Swift test is host-only (no model weights, GPU or Metal backend). It
loads the fixture through `Bundle.module`; the MLXLMTests resource list in
`Package.swift` registers it with
`.process("Resources/prefix_media_block_key_v2_vectors.json")` alongside
`block_hash_vectors.json`. The checked-in generators and verifiers are
`scripts/prefix-media-block-key-v2/generate_vectors.py` (Python hashlib
generator; regenerates the fixture byte for byte), the Go verifier `main.go`,
and the Swift XCTest. A standalone Swift CryptoKit verifier and a second
Python implementation were also used as one-off local cross-checks of the
same byte layout during authoring; they are not required for reproduction.

## Enabling guidance

All four existing prefix flags remain default OFF and unchanged:
`DARKBLOOM_PREFIX_MEDIA_BLOCK_KEYS`, `DARKBLOOM_PREFIX_SHARED_MEDIA_PREFIX`,
`DARKBLOOM_PREFIX_RECURRENT_PROMPT_END` and
`DARKBLOOM_PREFIX_REQUIRE_TENANT_SALT`. Unsetting a flag or reverting its
isolated hunks restores parent behavior. `memoryOnly` / `memory_only` ZDR
requests never read or write any shared prefix cache regardless of flags.

O2-MM (platform) and O2-DINF (provider) must adopt this exact contract, load
the same `schema_version` 2 fixture and pass its checks in Go/Swift before any
joint enablement of `DARKBLOOM_PREFIX_MEDIA_BLOCK_KEYS` or
`DARKBLOOM_PREFIX_SHARED_MEDIA_PREFIX`. Any byte-layout change requires new
version/domain strings and a new fixture schema version; do not mutate these
vectors in place.
