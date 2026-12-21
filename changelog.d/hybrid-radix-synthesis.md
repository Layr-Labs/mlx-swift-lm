### Hybrid prefix cache/radix synthesis (opt-in metadata core)

- Adds a default-off `CBv2HybridRadixSynthesis` metadata coordinator over one
  compressed exact-token radix index per `(model, prompt contract, build,
  layout digest, cache salt)` scope. It indexes explicit `residentHybrid`
  recurrent checkpoints, prefix-closed `residentPaged` block chains, and
  `durableCheckpoint` endpoints together; returns a deterministic
  longest-prefix plan (resident-first at equal depth, leave-one-token ceiling,
  bounded fallback chain); pins adopted backings; deduplicates endpoints
  already covered in the same tier and constraints; rejects conflicting live
  storage identities; and admits publications only when leaf-first LRU
  eviction can satisfy the tier's byte budget atomically.
- Every scope, media and storage identity compares exact UTF-8 bytes (no Swift
  Unicode canonical folding), and all scope fields including `cacheSalt` are
  required non-empty so an omitted owner scope fails closed.
- `DARKBLOOM_CBV2_HYBRID_RADIX_SYNTHESIS` (only `1`/`true`/`yes`/`on`) plus
  `CBv2HybridRadixSynthesisConfig.isEnabled` gate construction. With either
  off no coordinator exists and the parent hybrid, paged, shared radix and
  durable paths are unchanged. The module has no engine call site yet and is
  not ON-ready; provider wiring, LaunchAgent forwarding and canary are
  follow-ups.
- Includes XCTest coverage `CBv2HybridRadixSynthesisTests` and an offline CPU
  harness `scripts/hybrid-radix-synthesis-harness.swift` with a brute-force
  oracle and synthetic three-tier workload. Hardware/GPU evidence is UNRUN.
