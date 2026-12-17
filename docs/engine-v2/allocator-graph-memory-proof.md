# CBv2 allocator cache and graph memory proof

Status: diagnostics only, inert unless a test or harness calls it. No engine,
allocator or graph path invokes this proof module; it reads no environment
variable and changes no allocation, cache, graph or token behaviour. It is
synthetic allocator arithmetic and does not model or qualify the SW-37
idle-trim timing ledger (`DARKBLOOM_CBV2_IDLE_ALLOCATOR_CACHE_TRIM`, PR #639
`feat/sw60-37-mlx-memory-20261216`); SW-37's own tests own the busy-idle ledger,
5 s window, 30 s retained-KV rearm and engine dispatch. Complete rollback:
delete the new `CBv2AllocatorGraphMemoryProof.swift`, the new integration test,
the `benchmarks/allocator-graph-memory-proof/` files, the new doc and
`changelog.d/cbv2-allocator-graph-memory-proof.md`, and revert the six added
`fork.yaml` lines (five description lines and one changelog glob). That restores
the repository tree and source targets byte for byte to the parent.

## What it proves

MLX separates live memory from reusable memory:

- **Active memory** holds model weights, live KV storage and any buffer still
  referenced by an array or an unevaluated lazy graph root.
- **Cache memory** holds freed buffers kept for reuse up to
  `Memory.cacheLimit`. `Memory.clearCache()` returns those buffers to the OS
  and a smaller `Memory.cacheLimit` drops the excess; neither touches active
  memory. Growing the limit keeps the cache.
- **Graph memory**: a lazy step graph pins its intermediates and inputs until
  evaluation completes. `EngineLoopV2` evaluates or `asyncEval`s each step's
  graph before the next step blocks on tokens (including the chained-decode
  path that builds step N+1 on step N's lazy sampled tokens), its idle branch
  releases eager row bindings (`releaseBoundRows`) and its paged pool releases
  retained free KV segments after the idle interval. That vocabulary leaves no
  unbounded lazy graph pinned by the idle loop; the proof module encodes the
  synthetic accounting invariants so a bad trace or inconsistent receipt is
  rejected.

`CBv2AllocatorGraphMemoryModel` implements this accounting with owner
categories (`weights`, `kv`, `graphRoot`, `scratch`), checked addition with a
64 TiB implausible-byte bound, and a synthetic `beginWork`/`endWork` all-idle
gate for the shared-cache scenario. Every sample records active memory, cache
memory, peak active, peak total, the cache limit and (for model samples) the
category split. `CBv2AllocatorGraphMemoryVerifier` checks:

| invariant | check |
|---|---|
| active bytes equal the sum of owner categories without overflow | `activeConserved` |
| cached bytes never exceed the cache limit and bytes are plausible | `cacheWithinLimit` |
| scalar bounds, peak covers active, peak total covers active + cache | `sampleBounds` |
| `clearCache()` changes neither active bytes nor graph roots | `clearPreservesActive` |
| `clearCache()` actually reclaims the claimed cached bytes | `clearReclaimsCache` |
| no graph root remains at idle | `noGraphRootsAtIdle` |
| repeated requests do not grow active memory beyond a tolerance | `activeBoundedAcrossRequests` |

## Scenarios in the deterministic receipt

`CBv2AllocatorGraphMemoryProof.standardReceipt()` returns the canonical
five-scenario receipt with provenance `deterministic-model`. Bytes are model
inputs/outputs, not hardware readings:

1. **`idle_cache_trim_reclaims_only_freed_buffers`** — 512 MiB weights, 64 MiB
   request KV and four 8 MiB decode-scratch cycles under a 128 MiB cache
   limit. The finished request leaves 96 MiB cached; clearing returns exactly
   that cache, leaves active memory at the 512 MiB weights and keeps peak
   active at weights + KV + one scratch step (584 MiB). A parent arm without
   the clear keeps the 96 MiB cached.
2. **`unevaluated_lazy_graph_growth_is_detected`** — 256 MiB weights, 32 MiB KV
   and eight 16 MiB step graphs. When each graph is evaluated and released,
   active memory stays at 288 MiB and peak active is 304 MiB with zero graph
   roots at idle. A negative-control trace that never evaluates accumulates
   128 MiB of graph roots (active reaches 416 MiB); the verifier rejects it,
   proving the check catches missing evaluation rather than passing
   vacuously.
3. **`shared_cache_clear_blocked_by_active_peer`** — synthetic shared-cache
   gate with two 256 MiB weight sets. While engine B has an active work owner,
   `clearCacheIfAllIdle()` drops 0 bytes and the 48 MiB cache stays reusable;
   after all work owners finish and B releases its 16 MiB scratch, one clear
   reclaims the whole 64 MiB cache while both weight sets stay active, and a
   second clear drops nothing. This is synthetic allocator arithmetic, not
   SW-37's co-residency timing ledger.
4. **`retained_kv_release_reclaimed_by_second_clear`** — synthetic allocator
   trace: a clear on an empty cache drops 0 bytes; releasing 48 MiB of
   retained KV afterwards moves it from active into the cache, and a second
   clear reclaims exactly those 48 MiB without changing active memory. The
   5 s/30 s timer behaviour lives in SW-37's ledger and tests, not here.
5. **`cache_limit_bounds_reusable_buffers`** — three 32 MiB free cycles under a
   64 MiB limit admit 64 MiB and return 32 MiB immediately; shrinking the
   limit to 16 MiB drops 48 MiB, growing it keeps the cache, and clearing
   drops the remaining 16 MiB while weights stay active.

## Receipts, validation and harness

The schema is `darkbloom.cbv2.allocator-graph-memory-proof.v1`. JSON encoding
is sorted and deterministic; a receipt carries `schema`, `provenance`, derived
`passed`, and per scenario `name`, `provenance`, `summary`, `parameters`,
`measurements`, `samples`, `checks` and `passed`. Decoding rejects unknown keys
at every JSON object level, missing `passed` fields, and an encoded `passed`
that disagrees with the check statuses.

`CBv2AllocatorGraphMemoryReceipt.decode`/`validate()` (used by `--verify`) does
not trust self-reported check statuses:

- **Deterministic receipts** must equal the canonical `standardReceipt()`
  semantically and in JSON shape (canonical keys, values, scenarios, names,
  parameters, measurements, samples, checks, summaries and provenance; no
  unknown keys, no omitted `passed`). Tampered measurements/samples/check
  details, dropped or duplicated scenarios, and a deterministic receipt
  relabelled as GPU-lane are rejected.
- **GPU-lane receipts** must carry exactly one scenario named
  `live_allocator_and_graph_memory` with the fixed live parameters, the exact
  twelve sample labels in order, live-only samples (no model categories or
  `peakTotalBytes`), cache within limit, peak at least active, and token digests.
  Checks and measurements are rebuilt exactly from the samples and digests;
  every live sample field is constrained: all idle/request samples' active
  bytes must stay within 8 MiB of `afterFirstRequest` (including
  `afterRequest91`, `afterRequest92` and `afterRequest93`), the graph-probe
  sample must rise at least 12 MiB and at most 24 MiB over `beforeGraphProbe`,
  baseline peak must be within 8 MiB of baseline active, every sample peak must
  stay within 216 MiB of baseline peak and be nondecreasing, and every sample
  must observe the same `cacheLimitBytes`. A fabricated minimal receipt, wrong
  scenario names/parameters, or an out-of-contract active/peak/cache/limit
  value is rejected.
- **Limit:** this is content and contract validation, not cryptographic
  hardware attestation. A fully self-consistent fabricated GPU receipt cannot
  be distinguished from a real one; custody of the lane-written receipt and
  the lane run log remains required evidence.

Run the CPU harness (Foundation only, no GPU):

```sh
benchmarks/allocator-graph-memory-proof/run.sh
benchmarks/allocator-graph-memory-proof/run.sh --output <receipt.json>
benchmarks/allocator-graph-memory-proof/run.sh --verify <receipt.json>
```

`run.sh` rejects missing/unknown arguments with exit 64; `--verify` requires a
path and never emits a fresh receipt in its place. The harness runs its own
self-test on model arithmetic, verifier rejection, canonical validation and
tampered/forged/unknown-key/omitted-field receipt probes before emitting or
verifying a receipt.

## Tests

`Tests/MLXLMTests/Integration/Engine/CBv2AllocatorGraphMemoryProofTests.swift`
is an `.integration` tag suite (tiny test model plus MLX arrays, which require
the Metal allocator even on CPU). This repo does not use `swift test`; run it
with xcodebuild (see `AGENTS.md`):

```sh
MLX_ENABLE_TF32=0 xcodebuild test -scheme mlx-swift-lm-Package \
  -destination 'platform=macOS' -skipPackagePluginValidation \
  -only-testing:MLXLMTests/CBv2AllocatorGraphMemoryProofTests
```

CPU tests in the suite cover model arithmetic and overflow rejection, exact
scenario numbers (including the 64 MiB shared-cache reclaim), verifier
corruption rejection, deterministic JSON round-trip and schema rejection,
tampered/forged/unknown-key/omitted-passed receipt validation, and live receipt
rebuild rejection (including `afterRequest91`/`afterRequest92` active/peak and
baseline peak tampering).

The live GPU proof is the one `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`-gated
test in that suite; add the environment value (and optional
`DARKBLOOM_MEMORY_PROOF_RECEIPT_PATH=<path>`) to the same xcodebuild command
on an assigned GPU lane. The test resets `Memory.peakMemory` for the proof and
restores it afterwards; `liveSample` records at least the current active value
as peak. Its checks are explicit thresholds and cover every request sample:

- five greedy requests emit identical token digests; `afterRequest91`,
  `afterRequest92`, `afterRequest93` and every idle sample stay within 8 MiB of
  `afterFirstRequest` active memory;
- the freed 64 MiB temporary puts at least 48 MiB into `Memory.cacheMemory`,
  `Memory.clearCache()` reclaims at least 48 MiB and leaves at most 16 MiB
  cached, without growing active memory;
- a 16 MiB graph probe evaluates the input array, holds an unevaluated lazy
  `+ 1` graph alive while sampling (`withExtendedLifetime`), raises active
  memory by 12–24 MiB, and returns within 8 MiB of baseline after the scope
  exits; then `clearCache()` does not grow active memory or cache. This is a
  graph-lifetime **proxy** from coarse process snapshots; `Memory.snapshot()`
  does not expose owner-categorized graph roots. The run uses `TinyTestModel`,
  not real loaded weights.

Without an assigned GPU lane the live test, real-model runs, allocator traces
and hardware memory numbers are **UNRUN**; the deterministic receipt is not a
substitute. This unit does not modify the SW-37 idle-trim engine code (PR
#639) or its `EngineLoopV2` / trim files.
