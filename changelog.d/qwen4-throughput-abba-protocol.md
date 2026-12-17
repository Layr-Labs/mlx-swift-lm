### Qwen4 biggest-bet throughput ABBA and parity protocol (offline)

- Add `docs/qwen4/throughput-abba-protocol.md` defining the BIG-02 Qwen4
  throughput experiment: cumulative default-off arms A-E (exact package,
  selector/MoE/GDN, MTP width/carry, mixed batching) plus the external
  cache/routing arm, exact switch and rollback values, 4K/16K/64K BenchCBv2
  campaign cells, paired ABBA statistics and gates (noise band, p50/p95/p99,
  Holm-Bonferroni multiplicity, sign test, thermal/drift and clean-host/fresh-
  process/contamination guards), a 28-scenario/97-config parity matrix with
  AGENTS §7 coverage, mandatory route/witness checks, global identity pinning
  and equivalence groups, rollback checks and canary/rollback rules.
- Add `scripts/qwen4_abba.py`, an offline standard-library planner, manifest
  and command generator, campaign/parity receipt validator and evaluator. It
  enforces pinned identity, M5 Max/Ultra scope, exact token parity, feature
  routes/witnesses, rollback arms, fresh-process/lease/disk/thermal guards,
  complete manifests and fail-closed CLI verdict precedence, and reports
  `UNRUN` with no receipts; it never launches a benchmark, provider, GPU or
  network.
- Add 37 CPU-only fixture tests in `scripts/test_qwen4_abba.py`. Hardware runs
  are UNRUN: no M5 lane is assigned; 200K/262K/524K prompts, B>1, delayed
  arrivals, restored prefixes and shared-Mac contention remain external
  provider-driver cells because BenchCBv2 campaign receipts cap prompts at
  70,000 tokens and fix one concurrent request, and SW-42's current plan has
  only a prefill-4k cell and refuses busy hosts.
