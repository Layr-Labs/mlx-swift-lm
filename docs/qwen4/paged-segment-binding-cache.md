# Paged segment binding metadata cache

`DARKBLOOM_CBV2_PAGED_SEGMENT_BINDING_CACHE=1` enables an opt-in host cache
for the small `bounds` and `value_offsets` arrays that segmented paged-KV
gather and scatter passes bind on every dispatch. The switch is off by
default and accepts only the exact string `1`. Unset, `0`, `false`, `off`,
`no`, or any other value keeps the parent path, which constructs fresh
metadata arrays on every pass.

## What it reuses

Each segmented binding pass builds two metadata arrays from the bound
segments: `bounds` (padded pairs of segment page-range endpoints, `Int32`)
and `value_offsets` (padded value-block offsets, `Int64`). On the parent
path every layer, decode step, verify window, and prefill chunk allocates and
uploads them again even when the bound segment set has not changed.

With the cache on, the pair is keyed by the exact binding class and each
bound segment's page-range lower bound, upper bound, and value offset. The
entry contains only the two metadata arrays. KV storage and fences are still
read from the live `PagedKVGroup` at dispatch, so no entry retains segment
backing. The key is the exact metadata content, not a group or layout
identity: growing, trimming, or rebinding segments produces a new key, and a
segment replaced by another with the same page range and value offset keeps
the same valid metadata.

The cache is bounded to 256 entries and evicts the oldest entry first. A
lock guards lookup and insertion; callers can run on different layers or
threads. The cached arrays are read-only kernel inputs, matching the
`PagedSegmentDispatchCache` metadata contract.

## Hooked dispatch sites

The cache is used only when the switch is on:

- `PagedCoveringRangeGather.gather`: one-row dense decode reads and MTP
  verify windows over a covering range.
- `PagedSelectedGather.gather`: legacy selected-row reads.
- `PagedSelectedBlockGather.gather` and `gather(into:)`: fused selected-block
  reads, including batched sparse rows.
- `PagedBoundRowsTransfer.write` and `gather`: multirow bounded write/gather
  for dense rows and shared-row transfers.
- `PagedQuantizedSelectedGather.gather`: packed-KV selected-row reads.

`PagedSegmentDispatchCache` already caches the segment-attention `records`
and `value_offsets` metadata arrays; its behavior is unchanged.
`PagedSegmentTransfers` record buffers and `GLM5NextPagedTransfers` metadata
are not hooked by this change and stay on the parent path.

## Parity and rollback

Bounds and value offsets carry no arithmetic and select only the same bound
segments, page offsets, and value block each kernel already reads. The
kernels, templates, grids, fences, and storage are unchanged, so every output
bit and token matches the parent path. No numeric quality proof, checkpoint
identity change, or serving-profile change is required.

Rollback is exact: unset the variable or set any value other than `1`
before the first model load. With the switch off the cache is never written
and every hooked site builds its metadata arrays with the parent code.

## Long-context proof

`CBv2PagedSegmentBindingCacheLongContextTests` proves the cache on long
multi-segment rows:

- 256K-token metadata parity across 64 segments / 4 binding batches, and
  leading-batch reuse when a row grows from 17 to 18 to 32 segments.
- 128K+ token covering, selected, block and bound-rows gathers byte-identical
  with the cache forced on and off, preserving the exact parent path when the
  switch is off. `DARKBLOOM_SW32_LONG_CONTEXT_TOKENS` selects a larger token
  length for a hardware lane (default `131072`; the proxy geometry has 256
  usable pages per 257-page segment and 17-segment binding batches).
- Rollback, rewritten pages and released-segment reuse read live segment
  storage through warm cached metadata; 300+ fragments hit the 256-entry FIFO
  bound exactly; concurrent lookups stay bounded and race-free.
- `productionLayoutMatchesHarnessLongContextGeometry` pins the production
  segment size classes and batch boundaries used by the harness.

`benchmarks/sw32-binding-cache-long-context/run.sh host` compiles the
production `PagedSegmentBindingCache.swift` unchanged against a host-only
`MLXArray` shim and emits a JSON receipt of segment counts, binding batches,
cache occupancy and bounded payload bytes plus cold/warm/fresh host metadata
timings. Host-only receipt findings (Mac Studio M3 Ultra, CPU, no GPU): with
10 Qwen4 full-attention layers, 512 MiB segments fit in 1 batch through 131K
tokens/layer, 2 batches at 222K-262K, 3 at 524K and 5 at 1M (19-80 segments);
64 MiB segments reach 5 batches at 131K and 38 at 1M (80-640 segments); all
stay below the 256-entry bound. Pathological 3-page segments (2 usable pages)
fit exactly 256 batches at 139,264 tokens and thrash above 256 batches at
262,144 tokens (0 hits, 482 misses/evictions per gather, cached payload bounded
to 69,632 B while a fresh gather builds 131,104 B). Warm host cache lookups
were about 1.4-2x faster than fresh matched shim construction and about 5x
slower than fresh construction once the FIFO bound thrashes. These timings
exclude MLX buffer allocation/upload and GPU kernel time; do not enable the
switch on tiny-segment test geometry with more than 4,352 bound segments.
`run.sh hardware` runs the Swift suite per token length on an assigned
hardware lane/CI.

## Verification status

- Static: `swift-format lint --strict`, `swiftc -parse`,
  `scripts/check_forkdiff.py`, and `scripts/check-unit-test-files.sh`.
- Tests: `CBv2PagedSegmentBindingCacheTests` covers the exact-`1` gate,
  metadata parity across binding classes/padding/growth/eviction, cache
  statistics, and bit parity for the hooked covering, selected, block,
  bounded-row, and quantized gather/write paths with the cache forced on and
  off. `CBv2PagedSegmentBindingCacheLongContextTests` adds the long-context
  proof above.
- Unrun: the Swift package build, GPU tests, hardware `run.sh hardware`
  sweeps, M5 ABBA/equivalence qualification, and provider forwarding. Before
  enabling it on a provider, measure host-side per-layer metadata allocation
  cost and verify plain/MTP B=1-4, delayed arrivals, restored prefixes, and
  rollback stay bit-identical on M5 hardware.

## Provider forwarding

The switch is SDK-only in this change. A provider that wants to use it must
forward `DARKBLOOM_CBV2_PAGED_SEGMENT_BINDING_CACHE` through its LaunchAgent
allowlist at the reviewed value; the provider forwarding change and its
tests are a follow-up.
