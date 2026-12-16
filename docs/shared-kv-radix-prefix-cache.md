# Shared copy-on-write radix prefix cache

Last updated: 2026-12-16.

`PagedKVBackend` can opt into a shared, copy-on-write radix prefix cache
instead of the parent non-owning block index. The default is unchanged:
`sharedRadixPrefixCache` is `nil`, and with it off the parent paths run
byte-for-byte. When configured, the cache owns a page reference and a
reservation charge per canonical chunk, shares those immutable pages zero-copy
between rows, forks a live committed prefix without copying KV, and evicts
unpinned leaves in LRU order. It is mutually exclusive with
`residentPrefixCache`. Construction rejects quantized storage, auxiliary
QSA/extra-storage layers, bidirectional layers, KV-sharing-only layouts and
block/pool mismatches; adoption, publication and fork additionally reject
native/GLM bindings and step-owned attention.

The feature is an SDK seam: `EngineV2` already discovers a
`CBv2PagedPrefixSharingBackend` whose `residentPrefixCacheStats` is non-nil,
so no engine-loop changes are needed. Provider configuration in `d-inference`
is a separate, default-off follow-up step; see "Rollout and qualification".
The public `forkSharedRadixPrefix(from:tokens:through:maxLength:cacheSalt:)`
entry point has no engine caller yet.

## Why the parent index is not enough

The parent `PagedPrefixBlockIndex` is a non-owning hash-to-page map in the
vLLM automatic-prefix-cache style:

- Cached pages stay at refcount zero in the allocator free queue. An ordinary
  allocation can steal them before an adopter retains them, so the index has
  to observe page reuse and invalidate aliases. A hit is advisory until a
  generation-checked retain succeeds.
- It cannot protect a shared prefix from capacity pressure or account for
  cached bytes in the pool reservation; adopters reserve their complete
  worst-case row even when the prefix is shared.
- It stores independent block entries, not a prefix-closed tree. There is no
  live parent/child structure to fork from or to evict leaf-first.
- Its key does not bind the KV geometry digest.

The shared radix cache fixes these at the ownership layer: cache pages have
`refCount >= 1`, so the allocator never reuses them while cached; a live row or
branch raises the count above one and pins its nodes; eviction returns both
page references and reservation charges.

## Canonical chunk identity

`CBv2SharedKVRadixGeometry` canonically encodes page size, chunk size and every
layer's attention kind/window, KV and query head counts, K/V head dimensions,
KV-sharing owner, cacheability, sinks, bidirectional flag, model layer index,
extra per-token storage, QSA indexer ratio and native storage key (dtype,
window, quantization identity).

`CBv2BlockHasher` accepts an optional geometry digest. A nil digest keeps the
historical `darkbloom.prefix-block-chain.v1` domain and byte-identical chain.
A non-nil digest selects the disjoint `darkbloom.shared-kv-block-chain.v1`
domain and length-prefixes the digest into every block hash. The shared cache
also binds the prompt contract, the model/build `scopeID`, and a
length-prefixed authenticated owner `cacheSalt` composed with (never replacing)
the model scope. Keys from another layout, dtype/quantization, contract, model
or owner therefore never resolve.

One node is one immutable canonical chunk of `blockSize` tokens. `blockSize`
must be a positive multiple of the pool page size and is installed as
`PagedKVPoolConfig.prefixSharingBlockSize`, arming the pool's chunk-coverage
invariant (`maxPrefillChunk + pageSize >= blockSize`). Lookups remain
prefix-closed and honor `CBv2BlockHasher.maxLookupBlocks` (the leave-one-token
rule).

Owner salt is enforced at the backend boundary, not left to caller memory:
`CBv2PagedSharedRadixConfig.requiresOwnerSalt` defaults to `true`, so a nil or
whitespace-only `cacheSalt` yields no probe/hit, no publication and a refused
fork. A provider that explicitly wants one unscoped single-owner cache may set
`requiresOwnerSalt: false`; it must never be used where multiple authenticated
owners share a backend. Public fork APIs require a nonempty
authenticated salt under the default policy and accept tokens only as the
caller's finalized row prefix (the engine supplies its own bound cursor);
`publishSharedRadixPrefix` additionally rejects speculative rows.

## Ownership and reservation conservation

The tree is `CBv2SharedKVRadixTree<PageHandle, GroupKey>`. Each node carries the
ordered per-layer pages for its chunk and the reservation page counts per
storage group. The cache owner closures retain pages on insert, release them on
eviction, report whether any page has an extra reference (branch/adopter), and
return reservation on eviction.

Publishing a chunk from a row transfers its reservation **credit**, not its
physical pool charge:

- `tree.insert` retains one cache-owned page reference per page before the node
  becomes visible. A refusal does not retain or install anything.
- On `.inserted`, the publishing row records `sharedPageCredit` for that
  chunk's pages and later unreserves `reservedPages - sharedPageCredit` on
  release.
- On `.duplicate`, the existing canonical node already owns its reservation;
  the publishing row keeps its full charge for its own physical pages.
- On eviction, the node releases its page references and unreserves its
  `reservedPages` counts.

The steady-state invariant is:

```text
pool.pagesReserved = sum(rows' (reservedPages - sharedPageCredit))
                     + sum(cached nodes' reserved pages)
```

Adoption resolves the matched chain to ordered per-layer page handles, retains
those pages before reserving so capacity relief cannot evict the chain being
adopted, and reserves only `pageDemand(maxLength) - sharedPrefixPages` per
owning full layer. The adopter records the shared prefix as `sharedPageCredit`.
Sliding-window layers in a hybrid layout keep the parent replay behavior: they
reserve their full rings and `fastForward` to `replayStart`; cacheable full
layers restore through the plan's `storedThrough` (`matchedBoundary` for
frozen full replay, otherwise `replayStart`). Borrowed KV-shared layers hold no
row and no pages.

Nodes are never evicted while any page has an extra reference or while the
node has children. Eviction scans leaves in least-recently-used order,
protecting the ancestor chain an insert depends on. Capacity pressure on
ordinary reserve/admission paths evicts unpinned leaves in bounded retries
(`reserveWithSharedRadixRelief`) before returning `capacityExhausted`.

A physical page handle belongs to at most one node/key. A bundle must contain
unique pages; if a candidate reuses a page already owned by a different key,
the insert is refused and both the candidate pages and the overlapping existing
node pages are quarantined (`quarantinedPageCount`). Existing nodes are kept
intact rather than unpinning a live row's reservation, so the affected pages
remain valid for the existing key and evict normally once rows release; stale
quarantined handles are pruned when allocator reuse advances their generation.
This prevents the same physical page from becoming permanently unevictable
under two keys and keeps reservation conservation intact.

## Zero-copy live fork and checkpoint publication

`forkSharedRadixPrefix(from:tokens:through:maxLength:cacheSalt:)` forks a
block-aligned committed prefix from live full-attention rows:

- Requires an unquantized native paged backend with no native/GLM binding and
  no step-owned attention; rejects layouts containing sliding-window layers.
- Requires every source row to be committed through `tokenCount`
  (`tokenCount <= speculativeBase ?? absoluteOffset`), page-aligned and
  block-aligned, plus a nonempty authenticated `cacheSalt` under the default
  owner-salt policy.
- Publishes the prefix into the radix tree first, transferring reservation
  from the source rows to canonical nodes, then adopts the canonical pages
  zero-copy and reserves only the fork's private suffix. The fork and source
  continue at the boundary into distinct private pages; shared prefix pages are
  untouched.
- If publication cannot complete (for example the node budget refuses it), the
  fork still succeeds zero-copy from the source row pages with a conservative
  full-row reservation and zero shared credit. No evictable or stale cache node
  is required.
- Shared prefixes are protected from in-place overwrite: adopted/forked rows
  carry `frozenHighWater` through the shared frontier, publisher/fork source
  rows record `sharedPrefixProtectedThrough` through every published/fallback
  shared chunk, and `rollback` refuses to cross either floor. Appends above the
  boundary write private pages normally; speculative rollback above the
  boundary remains allowed. A public `rollback` into a shared prefix fails
  closed instead of mutating cached KV.

`publishSharedRadixPrefix(state:tokens:through:cacheSalt:)` explicitly
publishes an already-materialized prefix (such as pages restored from a
complete SSD checkpoint) into shared nodes ahead of the first finalized step.
The existing engine finalized-block publication path publishes incremental new
blocks through the same cache.

Fork supports the first consumer slice only: full-attention, unquantized,
native layouts. Quantized, sliding-window, hybrid, native-binding and
speculative-crossing forks fail closed with `backendIneligible`; the caller
uses ordinary row materialization.

## Lifecycle and limits

- Construction rejects an empty contract/scope, non-positive `maximumBytes`,
  negative `maximumNodes`, a block size outside `UInt32` or not a multiple of
  page size, a pool `prefixSharingBlockSize` mismatch, no cacheable
  full-attention layer, any bidirectional layer, quantized storage,
  QSA/extra-storage layers, or simultaneous `residentPrefixCache`
  configuration.
- `maximumBytes` budgets cache-owned node bytes; `maximumNodes > 0` adds a node
  count cap. The pool reservation remains the hard capacity bound.
- `CBv2PagedPrefixCacheStats` keeps the parent fields and adds
  `ownedCacheBytes`, `evictions`, `evictedBytes`, `deduplicatedBlocks`,
  `refusedBlocks`, `pinnedEvictionSkips` and `quarantinedPages`.
- Public lifecycle hooks on `PagedKVBackend` are reachable off the engine
  loop: `closeSharedRadixPrefixCache()` refuses future inserts and evicts every
  unpinned leaf, `evictUnpinnedSharedRadixLeaves()` reclaims unpinned leaves,
  and `evictSharedRadixPrefixCache(bytesNeeded:)` evicts until a byte target is
  met. A node still pinned by a live row stays after close; the common release
  path (`release(_:)` / `releaseRowsAfterValidation`) drains unpinned leaves
  automatically once the cache is closed, so releasing rows after close returns
  the remaining reservation. Ordinary engine shutdown releases rows first.
- Lookups/probes are safe from the submit thread; all owner callbacks and all
  mutations run on the engine queue, matching `PagedKVPool`'s thread affinity.
- Publishing/evicting does not read or write KV values; no kernel numerics
  change. The shared cache is metadata ownership over the existing paged KV
  kernels.

## Rollback and compatibility

- Off (`sharedRadixPrefixCache == nil`) is the parent configuration. Backend
  init, reserve, makeSequenceState, publication and stats route through the
  unchanged `PagedPrefixBlockIndex`/pool paths; `sharedPageCredit` stays zero
  and `releaseStorage` unreserves the same full reservation.
- The geometry digest is optional on `CBv2BlockHasher`; existing checkpoint and
  prefix hash vectors stay identical when it is nil.
- Enabling the cache changes cache identity and ownership, not model arithmetic.
  Exact token parity is still a qualification gate: the cache must be proven
  not to change tokens under plain/MTP, batching, delayed arrivals and restored
  prefixes before any provider rollout.
- If the geometry or identity scheme changes later, bump the geometry/domain
  version; do not reuse nodes across versions. SSD checkpoint contracts are
  unchanged and remain separately versioned.

## Evidence in this change

Standalone harness against the actual `BlockHasher.swift`,
`SharedKVRadixGeometry.swift` and `SharedKVRadixTree.swift`:

```sh
cd ~/.capy/work/ARCH-01/harness
xcrun swiftc -O -o harness main.swift Oracle.swift TestSupport.swift CoreTests.swift Simulation.swift \
  ~/.capy/work/ARCH-01/mlx/Libraries/MLXLMCommon/ContinuousBatchingV2/BlockHasher.swift \
  ~/.capy/work/ARCH-01/mlx/Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/SharedRadix/SharedKVRadixGeometry.swift \
  ~/.capy/work/ARCH-01/mlx/Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/SharedRadix/SharedKVRadixTree.swift
./harness
```

Latest run `RC=0`: per-section checks/failures identity 25/0, tree 41/0,
eviction 26/0, fork/COW 37/0, page identity conflict/quarantine 15/0,
randomized model 312,839/0; total 312,983 checks, zero failures, `CORE ALL
PASS`. Five mutation runs (drop geometry digest, MRU eviction, disable pin
protection, drop ancestor protection, skip page retain) fail or trap as
intended; logs are in `~/.capy/work/ARCH-01/logs/mutation-M1..M5.log`
(M1–M3 assertion failures; M4/M5 runtime precondition traps, RC133).

The package suite `Tests/MLXLMTests/CBv2SharedRadixPrefixCacheTests.swift`
covers config validation, canonical identity, owner-salt enforcement, owned
pins, reservation credit, leaf-first eviction/pin refusal, zero-copy
fork/fallback/refusals, checkpoint prefix publication, multi-layer borrowing,
physical-page conflict/quarantine and public lifecycle hooks at the metadata
seam. These tests were added; their SwiftPM/xcodebuild execution status is
reported in the change handoff/report and must pass before qualification.

An analytical simulator (`~/.capy/work/ARCH-01/harness/Simulation.swift`)
exercises the actual tree/hasher against modeled workloads. These are
code-derived models, not engine or hardware measurements:

| workload | model | wait ticks | retained processed | saved % | peak reserved pages | peak concurrent |
| --- | --- | --- | --- | --- | --- | --- |
| identical-burst-waves | linear checkpoints | 972 | 29456 | 46.73 | 238 | 2 |
| | non-owning pages | 972 | 2096 | 96.21 | 192 | 2 |
| | shared COW radix | 0 | 2096 | 96.21 | 108 | 12 |
| burst-shared-system | linear checkpoints | 108 | 49152 | 0.00 | 960 | 5 |
| | non-owning pages | 108 | 18432 | 62.50 | 960 | 5 |
| | shared COW radix | 12 | 18432 | 62.50 | 1024 | 14 |
| conversation-tree | linear checkpoints | 0 | 29184 | 52.50 | 1024 | 6 |
| | non-owning pages | 0 | 18944 | 69.17 | 640 | 6 |
| | shared COW radix | 0 | 18944 | 69.17 | 544 | 6 |
| checkpoint-restore-replay | linear checkpoints | 0 | 26240 | 39.71 | 1017 | 2 |
| | non-owning pages | 0 | 6656 | 84.71 | 544 | 2 |
| | shared COW radix | 0 | 6656 | 84.71 | 416 | 2 |

The model shows the intended mechanisms (owned pins avoid wait ticks and
reservation overcommit; leaf-first eviction/owned nodes bound reserved memory)
but does not establish production speed, TTFT, token parity or peak memory.

## Rollout and qualification (`.28` canary plan)

1. **Gate in CI first.** Run `swift test`/xcodebuild for the new metadata suite
   plus existing `CBv2PagedPrefixBlockCacheTests`, `CBv2PagedPrefixLeakTests`
   and prefix-cache suites with the cache off (must be unchanged) and on
   (metadata invariants). No model arithmetic changes, so existing kernel
   parity suites remain the attention oracle.
2. **Provider wiring follow-up (default off).** Add an explicit
   `d-inference` config behind a reviewed switch that constructs the paged
   backend with `sharedRadixPrefixCache` for one chosen model type/build and
   chip family only. Forward the switch through the LaunchAgent registry and
   document it; leave every other model/chip on the parent path. Do not enable
   a shared default. Requests must carry an authenticated `cacheSalt` under the
   default owner-salt policy; call `closeSharedRadixPrefixCache()` on backend
   teardown after rows release. Wire `forkSharedRadixPrefix` only after the
   basic adoption path is qualified.
3. **M5 exactness on assigned hardware** (one GPU job, `taskpolicy -b nice -n
   19`, record load, binary/metallib/weights hashes):
   - plain vs MTP, greedy and fixed-seed sampled B=1–4, delayed arrivals,
     natural and forced draft rejection;
   - cold vs warm shared prefix hits (single, branching conversations,
     checkpoint-restore-replay), 256K and 524K where memory allows;
   - all-off (switch 0) reproduces parent tokens bit-for-bit and asserts the
     new path did not run; switch on asserts `ownedCacheBytes`, hits and
     evictions moved;
   - cancellation/preemption page-reuse test: after held rows release, pool
     `bytesReserved` returns to cached-node ownership and pages are reusable
     with fresh generations; no page leak after cache close and row drain.
4. **Speed and memory ABBA** on the same host/weights, at least two runs per
   cell, interleaved: prefill 4K→300K with taper, decode B=1–2 with MTP
   acceptance, concurrency with ≥512 output tokens, and contention with
   320/2K/32K arrivals beside 1 and 3 decoding streams. Report decode speed
   during overlap, worst token gap, TTFT, OpenRouter-style e2e tok/s and
   aggregate output/s, plus peak memory/reserved pages and per-switch
   attribution. Compare with the parent index and linear checkpoint baseline.
5. **Canary.** One provider, one model/build and one chip family at a time;
   default `maximumBytes`/`maximumNodes` bounded and `prefixCacheEnabled`
   unchanged; low-cardinality telemetry only (chip family + model, no provider
   or account IDs). Gate: zero token divergence, zero adoption failures,
   reservation conservation and page reuse checks green under load, no
   latency/TTFT regression beyond the agreed budget. Roll back by setting the
   provider switch off (parent path byte-for-byte) or disabling the config;
   rollback does not require a deploy of new code if the switch is forwarded.
6. **Known limits before broader rollout:** engine fork caller not wired;
   quantized/sliding/hybrid forks unsupported (rejected at construction/entry);
   pinned nodes remain after close until rows release (row release auto-drains);
   public publish/fork still trust the caller's token vector as the row prefix;
   provider config and `d-inference` qualification are not part of this SDK
   change.
