# CBv2 allocator cache/graph memory proof

This directory holds the CPU harness for
`CBv2AllocatorGraphMemoryProof` (`Libraries/MLXLMCommon/ContinuousBatchingV2/`).
It emits a JSON receipt with the schema
`darkbloom.cbv2.allocator-graph-memory-proof.v1`.

The harness compiles and runs Foundation-only: it needs no MLX/Metal device and
does no GPU work.

```sh
benchmarks/allocator-graph-memory-proof/run.sh
benchmarks/allocator-graph-memory-proof/run.sh --output <receipt.json>
benchmarks/allocator-graph-memory-proof/run.sh --verify <receipt.json>
```

- The default receipt is `provenance: deterministic-model`. Its numbers are
  arithmetic measurements of the synthetic accounting model (active
  allocations, cache limit, clear-cache and graph-root balance), not hardware
  readings; scenarios 3 and 4 do not model SW-37's timing ledger.
- `--verify` re-validates receipt content and contract: deterministic receipts
  must match the canonical model receipt semantically and in JSON shape (no
  unknown keys, no omitted `passed`); GPU-lane receipts must rebuild their
  checks and measurements from the live samples and token digests, with every
  sample field constrained (per-request active tolerance, peak bounds,
  cache-limit consistency). Malformed, out-of-contract, tampered-derived,
  relabelled or relocated receipts fail with exit 1. Invalid/missing arguments
  fail with exit 64.
- Validation is content/contract checking, not hardware attestation: a fully
  self-consistent fabricated GPU receipt cannot be distinguished from a real
  one, so custody of the lane-written receipt and run log is required.
- A GPU-lane run produces `provenance: gpu-lane-measurement` through the
  `.integration` XCTest suite
  `Tests/MLXLMTests/Integration/Engine/CBv2AllocatorGraphMemoryProofTests.swift`
  (`liveAllocatorAndGraphMemoryProof`) with
  `MLX_ENABLE_TF32=0 DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1` and optional
  `DARKBLOOM_MEMORY_PROOF_RECEIPT_PATH=<path>`; run it with the repo's
  xcodebuild command from `AGENTS.md`, not `swift test`. Validate the receipt
  with `run.sh --verify <path>`. Hardware runs are `UNRUN` until an assigned
  GPU lane executes them.

See `docs/engine-v2/allocator-graph-memory-proof.md` for the scenarios,
thresholds, validation contract and invariant list.
