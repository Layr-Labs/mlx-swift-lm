### CBv2 allocator cache and graph memory proof harness

- Add a Foundation-only synthetic accounting model, checked-arithmetic
  verifier and JSON receipt schema (`darkbloom.cbv2.allocator-graph-memory-proof.v1`)
  for MLX active memory, the freed-buffer cache, peak memory and lazy graph
  roots. It has no engine call site and reads no environment variable; parent
  paths are unchanged.
- Five deterministic scenarios cover idle cache reclaim without changing
  active memory, detection of unevaluated lazy-graph growth (with a negative
  control), a synthetic shared-cache all-idle clear gate, retained-KV release
  reclaimed by a later clear, and cache-limit bounding/shrink behaviour.
  Scenarios 3 and 4 are synthetic allocator arithmetic and do not model SW-37's
  busy-idle timing ledger (PR #639 owns that ledger and its engine tests).
- Receipt validation re-derives deterministic receipts from the canonical model
  with strict JSON shape (unknown keys and omitted `passed` rejected), and
  rebuilds GPU-lane checks/measurements from live samples and token digests
  with per-request active tolerances, peak bounds, cache-limit consistency and
  out-of-contract/absurd/cache-limit rejection. This is content/contract
  validation, not hardware attestation: a fully self-consistent fabricated
  GPU receipt cannot be distinguished, so custody of the lane-written receipt
  and run log is required.
- `benchmarks/allocator-graph-memory-proof/run.sh` compiles and runs the CPU
  harness, its self-test and receipt verification.
  `Tests/MLXLMTests/Integration/Engine/CBv2AllocatorGraphMemoryProofTests.swift`
  (`.integration` tag) covers the model/verifier/JSON/validation checks and has
  a `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1` live `Memory.snapshot()` proof with
  tightened cache/reclaim thresholds, per-request sample bounds, per-proof peak
  reset and a graph-lifetime proxy (UNRUN until a GPU lane is assigned;
  optional receipt path `DARKBLOOM_MEMORY_PROOF_RECEIPT_PATH`).
