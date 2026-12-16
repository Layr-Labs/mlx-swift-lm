# CBv2 allocator cache and graph memory proof

Status: diagnostics only, inert unless a test or harness calls it. No engine,
allocator or graph path invokes this proof module; it reads no environment
variable and changes no allocation, cache, graph or token behaviour. Removing
`CBv2AllocatorGraphMemoryProof.swift` and its test/harness files restores the
parent SDK byte for byte.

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
  accounting invariants so a violation is visible in a receipt instead of
  relying on code reading alone.

`CBv2AllocatorGraphMemoryModel` implements this accounting with owner
categories (`weights`, `kv`, `graphRoot`, `scratch`). Every sample records
active memory, cache memory, peak active, peak total, the cache limit and (for
model samples) the category split. `CBv2AllocatorGraphMemoryVerifier` checks
the invariants that matter for a memory proof:

| invariant | check |
|---|---|
| active bytes equal the sum of owner categories | `activeConserved` |
| cached bytes never exceed the cache limit | `cacheWithinLimit` |
| `clearCache()` changes neither active bytes nor graph roots | `clearPreservesActive` |
| `clearCache()` actually reclaims the claimed cached bytes | `clearReclaimsCache` |
| no graph root remains at idle | `noGraphRootsAtIdle` |
| repeated requests do not grow active memory beyond a tolerance | `activeBoundedAcrossRequests` |

## Scenarios in the deterministic receipt

`CBv2AllocatorGraphMemoryProof.standardReceipt()` emits five scenarios with
explicit inputs and measurements (bytes are model inputs/outputs, not hardware
readings):

1. **`idle_cache_trim_reclaims_only_freed_buffers`** — 512 MiB weights, 64 MiB
   request KV and four 8 MiB decode-scratch cycles under a 128 MiB cache
   limit. The finished request leaves 96 MiB cached; clearing returns exactly
   that cache, leaves active memory at the 512 MiB weights and keeps peak
   active at weights + KV + one scratch step. A parent arm without the clear
   keeps the 96 MiB cached.
2. **`unevaluated_lazy_graph_growth_is_detected`** — 256 MiB weights, 32 MiB KV
   and eight 16 MiB step graphs. When each graph is evaluated and released,
   active memory stays at 288 MiB and peak active is 304 MiB with zero graph
   roots at idle. A negative-control trace that never evaluates accumulates
   128 MiB of graph roots (active reaches 416 MiB); the verifier rejects it,
   proving the check catches missing evaluation rather than passing
   vacuously.
3. **`coresident_busy_engine_holds_back_idle_trim`** — two engines (256 MiB
   weights each) share the process cache. While the sibling is busy, 48 MiB of
   cached buffers are untouched and reusable; once both engines are idle one
   clear reclaims the whole 56 MiB cache while both weights sets stay active,
   and a second clear drops nothing.
4. **`retained_kv_release_rearms_trim_window`** — an idle clear on an empty
   cache drops 0 bytes; after 48 MiB of retained KV is released into the cache
   (the 30 s idle release path), a second clear after a fresh window reclaims
   exactly those 48 MiB without changing active memory.
5. **`cache_limit_bounds_reusable_buffers`** — three 32 MiB free cycles under a
   64 MiB limit admit 64 MiB and return 32 MiB immediately; shrinking the
   limit to 16 MiB drops 48 MiB, growing it keeps the cache, and clearing
   drops the remaining 16 MiB while weights stay active.

## Receipts and harness

The schema is `darkbloom.cbv2.allocator-graph-memory-proof.v1`. JSON encoding
is sorted and deterministic; a receipt carries `schema`, `provenance`, and per
scenario `name`, `provenance`, `summary`, `parameters`, `measurements`,
`samples` and `checks`. `passed` is derived from every check status.

Run the CPU harness (Foundation only, no GPU):

```sh
benchmarks/allocator-graph-memory-proof/run.sh
benchmarks/allocator-graph-memory-proof/run.sh <receipt.json>
benchmarks/allocator-graph-memory-proof/run.sh --verify <receipt.json>
```

CPU-only Swift tests cover the model arithmetic, verifier rejection of
corrupted samples, exact scenario numbers, deterministic JSON round-tripping
and schema rejection:

```sh
MLX_ENABLE_TF32=0 swift test --filter CBv2AllocatorGraphMemoryProofTests
```

## GPU-lane live proof (UNRUN unless a lane is assigned)

`CBv2AllocatorGraphMemoryProofTests.liveAllocatorAndGraphMemoryProof` is
gated by `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`. On an assigned GPU lane it
runs five greedy CBv2 requests, samples `Memory.snapshot()` / `Memory.peakMemory`
/ `Memory.cacheLimit`, verifies token identity across requests, bounded active
memory across requests, a freed 64 MiB temporary entering the cache and
`Memory.clearCache()` reclaiming it without growing active memory. Set
`DARKBLOOM_MEMORY_PROOF_RECEIPT_PATH=<path>` to write a
`gpu-lane-measurement` receipt and check it with `run.sh --verify <path>`.

```sh
MLX_ENABLE_TF32=0 DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1 \
  swift test --filter CBv2AllocatorGraphMemoryProofTests
```

Without an assigned GPU lane these live checks, hardware memory numbers,
model-load runs and provider integration are **UNRUN**. The deterministic
receipt does not substitute for them. This unit does not modify the SW-37
idle-trim engine code (PR #639, `feat/sw60-37-mlx-memory-20261216`) and does
not overlap its `EngineLoopV2` or trim files.
