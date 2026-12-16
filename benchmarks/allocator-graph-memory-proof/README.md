# CBv2 allocator cache/graph memory proof

This directory holds the CPU harness for
`CBv2AllocatorGraphMemoryProof` (`Libraries/MLXLMCommon/ContinuousBatchingV2/`).
It emits a JSON receipt with the schema
`darkbloom.cbv2.allocator-graph-memory-proof.v1`.

The harness compiles and runs Foundation-only: it needs no MLX/Metal device and
does no GPU work.

```sh
benchmarks/allocator-graph-memory-proof/run.sh
benchmarks/allocator-graph-memory-proof/run.sh <receipt.json>
benchmarks/allocator-graph-memory-proof/run.sh --verify <receipt.json>
```

- The default receipt is `provenance: deterministic-model`. Its numbers are
  arithmetic measurements of the accounting model (active allocations, cache
  limit, clear-cache and graph-root balance), not hardware readings.
- A GPU-lane run produces `provenance: gpu-lane-measurement` through
  `CBv2AllocatorGraphMemoryProofTests.liveAllocatorAndGraphMemoryProof` with
  `MLX_ENABLE_TF32=0 DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1` and optional
  `DARKBLOOM_MEMORY_PROOF_RECEIPT_PATH=<path>`; validate it with `--verify`.
  Hardware runs are `UNRUN` until an assigned GPU lane executes them.

See `docs/engine-v2/allocator-graph-memory-proof.md` for the scenarios and the
invariant list.
