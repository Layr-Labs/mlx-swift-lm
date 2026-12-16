# Hybrid prefix cache/radix synthesis

Last updated: 2026-12-16.

This document specifies the default-off `CBv2HybridRadixSynthesis` module in
`Libraries/MLXLMCommon/ContinuousBatchingV2/HybridRadix/`. It synthesizes one
exact-token radix index and planning policy above the existing resident hybrid
checkpoint bank (`CBv2HybridPrefixCache`), the paged KV prefix block chain
(`PagedPrefixBlockIndex` and the opt-in shared radix cache), and durable L2
checkpoints. The module owns metadata, plan selection and byte accounting only;
it never copies or evaluates arrays and does not change any engine or provider
call site. Parent paths stay byte-for-byte unchanged.

## Tiers and identity

One `CBv2HybridRadixScope` partitions the index:
`(modelID, promptContractID, buildID, layoutDigest, cacheSalt)`. Every field is
required non-empty, including `cacheSalt`, so an omitted owner scope fails
closed instead of widening sharing between owners. The layout digest must
encode every numeric switch that changes stored KV or checkpoint state (dtype,
quantization, geometry, chunk grid, attention layout). `cacheSalt` composes the
authenticated owner scope with the model scope. Scope fields, media identities
and storage identities are compared by exact UTF-8 bytes; Swift's Unicode
canonical equivalence is deliberately not used, so canonically equivalent
strings never share an entry. Different identities never share a radix subtree.

Three tiers share the index with separate byte budgets:

| Tier | Shape | Endpoint rule |
|---|---|---|
| `residentHybrid` | L1 sparse recurrent checkpoints and full-attention KV (`CBv2HybridPrefixCache`) | explicit positions, sorted strictly increasing within the prompt prefix |
| `residentPaged` | shared fixed-size paged KV blocks (`PagedPrefixBlockIndex` / shared radix) | `blockSize > 0`, every multiple of `blockSize` through the deepest block (`positions` is the full prefix-closed chain) |
| `durableCheckpoint` | L2 SSD/native complete checkpoints | explicit positions, sorted strictly increasing within the prompt prefix |

Every publication is validated before mutation. Tokens beyond the deepest
requested endpoint are ignored and the backing stores `tokens[..<deepest]`.
Non-paged tiers require `blockSize == nil`; the paged tier requires the full
chain and a matching query block size. Target-only media requires a non-empty
media identity. A zero `byteCount`, invalid scope, empty positions, duplicate
or unsorted positions, position past the tokens, or zero limits are refused with
`.invalidPublication`, `.invalidScope`, or `.disabledTier` without changing
state or counters.

## Deterministic longest-prefix plan

`lookup(tokens:scope:query:)` searches the compressed `CBv2TokenRadixIndex` for
the scope on the prefix `tokens.dropLast()` (the final token is always left for
logits). Matching endpoints must satisfy:

- tier budget is positive and the tier is in `query.allowedTiers`;
- endpoint `maximumChunkSize <= query.maximumChunkSize` when set;
- exact `mediaIdentity` and `mediaTargetOnly` equality;
- for `residentPaged`, exact `blockSize` equality and a block-aligned endpoint
  (a nil query `blockSize` keeps the paged tier ineligible);
- the exact token prefix matches the stored tokens.

Candidates are ordered deterministically: deepest position first, then tier
priority (`residentHybrid` before `residentPaged` before `durableCheckpoint`),
then smaller backing bytes, then lower backing id. The primary endpoint is the
first candidate; up to `maximumAlternatives` distinct backings follow as the
fallback chain. No split edge invents an endpoint and no hash collision is
possible because keys are exact tokens.

A hit pins the primary backing until `endAdoption(pin:tokensSaved:)` and bumps
its recency. `peek` returns the same match without pinning, touching recency or
counting hits/misses. `endAdoption` counts an adoption and `tokensSaved` only
when positive, clamping saved tokens to the matched prefix. Pinned backings are
never evicted; `close()` removes unpinned backings immediately and keeps pinned
ones charged until their last `endAdoption`, after which retained bytes are
zero. `stats` reports per-tier bytes, backings, endpoints and hits plus
duplicates, partial publications, deduplicated endpoints, capacity refusals,
storage conflicts, evictions and evicted bytes.

## Publication deduplication and conflicts

Publishing checks a live `storageIdentity`, when supplied, before capacity:

- an identical logical replay (same scope, tier, constraints, canonical tokens,
  requested positions and bytes) returns `.duplicate` of the existing backing
  and refreshes its recency;
- the same live storage identity under any other description returns
  `.refused(.conflictingStorageIdentity)` and increments `conflicts` without
  mutation. The map holds only live backings, so it is bounded by the budgets.

Without a storage identity, publication scans backings in the same scope, tier
and constraint tuple for endpoints whose stored tokens match the new prefix at
that exact position. Every position covered by an existing indexed endpoint is
reported in `coveredPositions` and is not re-indexed by the new backing. If
nothing is new, the result is `.duplicate` with the lowest covering backing id
and no bytes are charged. If some positions are new, the backing is inserted
with only those `endpointPositions`, and the covering backings are protected
from that admission's eviction plan so their endpoints remain reachable.
Deduplication is deliberately per tier: a resident duplicate never suppresses a
durable write.

## Capacity and eviction

Admission is atomic. Before mutating, the coordinator computes the tier's
deficit against its budget and simulates a leaf-first eviction plan:

- pinned backings and the admission's covering backings are ineligible;
- a leaf has no other backing in the same scope, tier and constraint tuple with
  strictly longer tokens that start with its tokens;
- `residentPaged` is prefix-closed: only leaves may be evicted, so a descendant
  block keeps its ancestor chain alive;
- `residentHybrid` and `durableCheckpoint` prefer leaves and fall back to an
  unpinned ancestor only when no leaf is available;
- among eligible victims, least-recently-used wins, then lower backing id.

If the plan cannot free the deficit (all candidates pinned or protected, or the
backing alone exceeds the budget), the publication returns
`.refused(.capacityExhausted)` and increments `capacityRefusals` with no
eviction or insertion. Otherwise victims are removed in plan order, their
metadata is removed from the radix index, and the new backing is installed.
`evictUnpinnedLeaves(tier:)` exposes the same leaf rule for explicit lifecycle
drains and returns the number removed.

## Switch and rollback

`DARKBLOOM_CBV2_HYBRID_RADIX_SYNTHESIS` is parsed per construction (no global
cache): only `1`, `true`, `yes`, `on` after trimming and lowercasing enable it;
unset, empty, `0`, `false`, `no`, `off` and every other value leave it off.
`CBv2HybridRadixSynthesis.make(config:environment:)` returns nil unless both
the environment gate is on and `config.isEnabled` is true;
`CBv2HybridRadixSynthesis(config:)` also fails closed on disabled config,
negative budgets, or a negative fallback limit. With the switch off no
coordinator exists, no new code runs, and the parent hybrid cache, paged block
index, shared radix cache and durable checkpoint paths are unchanged. There is
no engine call site yet; provider forwarding, LaunchAgent configuration and a
canary are follow-up work and this unit is not ON-ready.

## Integration seams (follow-up)

- `EngineV2+HybridPrefix` / `CBv2HybridPrefixCache`: publish captured recurrent
  checkpoints as `residentHybrid` with their checkpoint positions and KV bytes;
  route lookup through the synthesized plan and retain the existing adoption
  and fallback policy.
- `PagedKVBackend+PrefixSharing` and the opt-in shared radix cache: publish
  canonical chunk chains as `residentPaged` with the shared geometry digest in
  `layoutDigest` and the physical page-identity contract in `storageIdentity`.
- Durable checkpoint store: publish/import checkpoints as `durableCheckpoint`
  with the same tokens and scope; L2 retention is never deduplicated against L1.
- Provider switches: forward the exact reviewed value through the provider
  LaunchAgent registry before any provider opt-in.

## Verification

- Standalone CPU harness `scripts/hybrid-radix-synthesis-harness.swift`
  compiled with `xcrun swiftc -O -parse-as-library` against the actual
  `TokenRadixIndex.swift`, `HybridRadixSynthesisContract.swift` and
  `HybridRadixSynthesis.swift`: PASS, 21,461 checks, 0 failures (deterministic
  contracts, eviction/pin/close, invalid shapes, 1,200 randomized operations
  against a brute-force oracle, a 720-request synthetic three-tier workload
  checked against the same oracle, and a 60,000-operation metadata latency
  probe). All numbers are synthetic offline metadata measurements on an M3 CPU,
  not GPU/M5/model evidence.
- `xcrun swiftc -parse` and `-typecheck` (via a temporary `MLXLMCommon` module)
  on all changed Swift files and the XCTest suite: PASS.
- Unit suite `Tests/MLXLMTests/CBv2HybridRadixSynthesisTests.swift`:
  typechecked; not executed through `xcodebuild` in this unit (full package
  build unrun).
- **UNRUN**: full Swift package build/tests, DocC check, GitHub CI, GPU/M5
  token parity/timing/memory, provider wiring, LaunchAgent forwarding, canary.
  No numeric, kernel, or serving path changed.
