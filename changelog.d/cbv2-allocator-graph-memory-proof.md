### CBv2 allocator cache and graph memory proof harness

- Add a Foundation-only accounting model, invariant verifier and JSON receipt
  schema (`darkbloom.cbv2.allocator-graph-memory-proof.v1`) for MLX active
  memory, the freed-buffer cache, peak memory and lazy graph roots. It has no
  engine call site and reads no environment variable; parent paths are
  unchanged.
- Five deterministic scenarios cover idle cache reclaim without changing
  active memory, detection of unevaluated lazy-graph growth (with a negative
  control), co-resident busy-engine trim holdback, retained-KV release
  rearming a trim window, and cache-limit bounding/shrink behaviour.
- `benchmarks/allocator-graph-memory-proof/run.sh` compiles and runs the CPU
  harness and verifies receipt JSON. `CBv2AllocatorGraphMemoryProofTests`
  covers model/verifier/JSON on CPU and has a `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`
  live `Memory.snapshot()` proof (UNRUN until a GPU lane is assigned;
  optional receipt path `DARKBLOOM_MEMORY_PROOF_RECEIPT_PATH`).
