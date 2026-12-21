### Prefill chunk/stripe geometry continuous search (offline harness, default off)

- Adds `scripts/prefill_geometry_search.py`, an offline continuous search harness
  for CBv2 prefill chunk and solo-stripe geometry: it mirrors the parent
  scheduler's text chunk partition, parses real `BenchCBv2` campaign receipts,
  fits a deterministic ARD-RBF Gaussian-process surrogate plus a linear
  peak-memory model, optimises in continuous log2 geometry space, snaps to an
  executable granularity lattice, proposes expected-improvement measurements,
  and can run a closed-loop `BenchCBv2` campaign. No inference, scheduler,
  default, switch or serving-profile code changes.
- Ships stdlib `unittest` coverage (`scripts/test_prefill_geometry_search.py`),
  a Swift fixture-parser test (`Tests/BenchCBv2Tests/BenchCBv2GeometrySearchTests.swift`),
  and the dated planning/evidence report and generated fixture under
  `docs/benchmarks/prefill-chunk-stripe-geometry-search-2026-12-16/`.
  Hardware/GPU/M5 evidence is UNRUN; any geometry change remains off until
  token-parity and quality (NLL/logit/divergence) proof on an assigned lane.
- Rollback: delete the offline script, tests, report/fixture, changelog and
  `fork.yaml` entries; the parent path (`prefillChunkSize=512`, stripe off) is
  byte-for-byte unchanged.
