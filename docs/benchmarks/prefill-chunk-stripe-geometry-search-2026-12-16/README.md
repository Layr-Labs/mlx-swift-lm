# Prefill chunk/stripe geometry continuous search

Last updated: 2026-12-16

Base: `Layr-Labs/mlx-swift-lm` `feat/qwen4-ms-cache-hits` @
`70a1522f847e706f9e9bb7052df9cfe4f2cb2d48`.

This unit ships an offline **continuous search harness** for CBv2 prefill chunk
and solo-stripe geometry, its CPU tests, a model-free Swift fixture-parser test,
and the measured historical calibration report below. It changes no inference
code, scheduler defaults, kill switches or provider serving profiles.
**GPU/M5/hardware search evidence is UNRUN.**

## Files

- `scripts/prefill_geometry_search.py` — geometry model (exact parent scheduler
  text chunk partition), `BenchCBv2` campaign receipt (`schemaVersion == 2`)
  calibration/aggregation, ARD-RBF Gaussian-process surrogate on continuous
  `(log2 chunk, log2 soloChunk, log2 promptTokens)`, linear peak-memory model,
  continuous log2 optimisation with granularity snapping, expected-improvement
  proposal list, valid `BenchCBv2` campaign command generation, and a
  closed-loop `campaign` runner.
- `scripts/test_prefill_geometry_search.py` — 42 stdlib `unittest` tests
  (geometry canonicalisation, partition semantics including alignment grid and
  capacity stripe fallback, strict prefill receipt validation/rejection,
  duplicate-key/non-finite JSON rejection, aggregation, memory model and
  extrapolation range, GP determinism and fit, continuous/constrained search,
  partition-deduplicated proposals, command generation, fake-bench closed-loop
  campaign, CLI).
- `Tests/BenchCBv2Tests/BenchCBv2GeometrySearchTests.swift` — parses every
  generated fixture argv through the real `BenchOptions.parse` (model-free).
- `docs/benchmarks/prefill-chunk-stripe-geometry-search-2026-12-16/search-result.json`
  — generated result for the historical-run command below.
- `docs/benchmarks/prefill-chunk-stripe-geometry-search-2026-12-16/benchcbv2_example_commands.json`
  — generated example commands for the best candidate and proposals.
- `changelog.d/prefill-chunk-stripe-geometry-search.md`; `fork.yaml` entries.

## Harness behaviour

- **Geometry semantics.** A stripe at or below `prefillChunkSize` is ignored by
  `CBv2SchedulerConfig.resolvedSoloPrefillStripeTokens` and canonicalises to
  `stripe=off`. A solo text prompt is cut into `min(remaining, soloChunk)`;
  in company it is cut into `min(remaining, prefillChunk)`. `plan_chunks`
  mirrors the uncapacitated scheduler tests (`40` prompt / chunk `16` / stripe
  `48` → `[40]`; `600` / chunk `512` / stripe `1024` → `[600]`; alignment `256`
  → `[256, 256, 88]`) and models the one-shot capacity fallback to the plain
  chunk with `stripe_fits_capacity=False` (`4096` / chunk `512` / stripe `2048`
  → `[512] * 8`); it also models the optional fixed-grid alignment cut.
- **Receipt calibration.** `calibrate --receipts <dir|files>` strictly validates
  `BenchCBv2` `schemaVersion == 2` campaign receipts: `profile == "prefill"`,
  `mtpDepth == 0`, no parity metadata, full `CampaignReceipt` provenance
  (`modelPath`, `modelRevision`, `sourceRevision`, `mlxSwiftRevision`,
  `promptSHA256`, `promptTokenIDs`, `generatedTokenIDs`,
  `requestedGeneratedTokens == 1024`, `routeSummary`, `gpuLockOwner`),
  `promptTokenIDs`/`generatedTokenIDs`/`phaseMetrics` metric agreement, strict
  JSON integer types for geometry/peak, positive `peakMemoryBytes`, and
  positive finite durations. JSON parsing rejects duplicate keys and non-finite
  numbers (`Infinity`/`NaN`/`1e999`); malformed sibling files are reported and
  skipped without discarding valid receipts. It computes prefill ms from
  `phaseMetrics.firstTokenAt - phaseMetrics.submittedAt` and takes medians
  across replicates.
- **Surrogate.** Deterministic ARD-RBF GP on
  `log(prefillMs / promptTokens)` with marginal-likelihood grid selection over
  lengthscales `(0.5, 1, 2, 4)` / `(1, 2, 4)`, signal variance `(0.25, 1, 4)` and
  noise `(1e-4, 1e-3, 1e-2)`. Objective is the weighted geometric mean of
  predicted prefill ms across the requested prompt lengths.
- **Memory budget.** `fit_memory_model` fits
  `peakBytes ~ intercept + slope * soloChunk * promptTokens` (non-negative
  intercept, positive peaks only), records the observed
  `soloChunk * promptTokens` range, and flags `memoryExtrapolated` when a
  candidate or prompt falls outside it. With `--memory-budget-gib` the search is
  constrained to geometries whose worst-prompt predicted peak stays inside the
  budget, and fails closed when fewer than two peak-memory observations exist.
- **Continuous search and proposals.** Optimises in continuous
  `(log2 chunk, log2 soloChunk)` from deterministic coarse starts with pattern
  refinement, then snaps and checks the granularity lattice; the exhaustive
  lattice scan supplies the exact ranked candidates and reports whether the
  snapped continuous optimum matches it. `propose_geometries` ranks unmeasured
  lattice geometries by expected improvement with log2 separation, excludes
  geometries whose actual solo `plan_chunks` partition is already observed, and
  deduplicates proposals by that partition (preferring the `stripe=off`
  representative). BenchCBv2 campaign mode runs one request, so these proposals
  measure only the solo chunk axis; a company chunk axis below the solo stripe
  needs a separate concurrent/mixed-step arm.
- **Campaign runner.** `campaign --bench-cmd ... --prompt L=path ...` runs one
  geometry across every prompt file at a time through sequential `BenchCBv2`
  `--profile prefill --steps 1024` campaign invocations, validates each receipt
  back against the requested geometry, feeds it into the surrogate, follows
  surrogate exploitation or expected improvement, and writes receipts/history.
  Tests exercise it only with a synthetic fake benchmark; no real hardware run
  was performed.

## Commands and CPU results

```text
python3 -m py_compile scripts/prefill_geometry_search.py
python3 -m unittest -v scripts/test_prefill_geometry_search.py
# Ran 42 tests in 2.107s — OK
python3 scripts/prefill_geometry_search.py self-test
# self-test ok
xcrun swiftc -parse Tests/BenchCBv2Tests/BenchCBv2GeometrySearchTests.swift
# rc 0
xcrun swift-format lint --strict --configuration .swift-format Tests/BenchCBv2Tests/BenchCBv2GeometrySearchTests.swift
# rc 0
```

Not run: full Swift package build/tests (GPU/Metal build and shared machine load
left it out of scope for this CPU-only unit), M5/GPU ABBA, and CI.

## Historical ledger calibration (lab prior, not current hardware)

`--historical-qwen36-a3b` embeds the matched-median prefill latencies from
`benchmarks/qwen36-a3b/OPTIMIZATION_LEDGER.md` (Qwen 3.6 35B-A3B on that
historical artifact/chip; a different artifact/build than current M5/Qwen4
work). These are **not** measurements of this head and carry no current-hardware
claim. Twelve observations (six chunk/stripe values × two prompt lengths,
8,192 / 32,768 tokens) and three peak-memory observations were used.

| chunk / stripe | 8K prefill ms | 32K prefill ms | peak GiB |
|---:|---:|---:|---:|
| 512 | 2986.7 | 14647.6 | - |
| 1024 | 2207.0 | 11442.3 | - |
| 2048 | 2061.0 | 10089.3 | - |
| 4096 | 1734.9 | 9962.8 | - |
| 8192 | 1714.8 | 9640.7 | 23.86 (8K), 29.09 (32K) |
| 16384 | 1682.0 | 9752.3 | 36.77 (32K) |

Search command:

```bash
python3 scripts/prefill_geometry_search.py search --historical-qwen36-a3b \
  --prompt-lengths 8192,32768 --memory-budget-gib 32 --top-k 8 --proposals 4 \
  --json-out docs/benchmarks/prefill-chunk-stripe-geometry-search-2026-12-16/search-result.json \
  --fixture-out docs/benchmarks/prefill-chunk-stripe-geometry-search-2026-12-16/benchcbv2_example_commands.json
```

Output (offline surrogate prediction; hardware UNRUN):

- GP hyperparameters: `length_geom=4.0`, `length_prompt=4.0`,
  `signal_variance=0.25`, `noise_variance=0.001`; 12 aggregated observations.
- Memory fit: intercept `23,511,753,740.6` bytes, slope
  `29.574054` bytes / (`soloChunk * promptTokens`), r² = `0.99928` on 3 points;
  observed `soloChunk * promptTokens` range `67,108,864..536,870,912`.
- Domain: granularity 128, chunk 128–32768, stripe max 32768 → 32,896 lattice
  candidates, 3,828 feasible and 29,068 excluded by the 32 GiB budget.
- Continuous optimum: chunk `11,194`, soloChunk `11,194` (at the 32 GiB memory
  boundary), snapped to `chunk=11136,stripe=off`; snapped matches the exhaustive
  lattice optimum (`true`).
- Best predicted: geometric-mean prefill `4060.4` ms (`1695.0` ms predicted at
  8K; `9726.5` ms predicted at 32K), predicted speedup vs parent prediction
  `1.604x`; predicted peak `31.95` GiB at 32K; support distance `0.63` log2 from
  the nearest measured geometry; `memoryExtrapolated=false`. Parent observed
  historical mean: `6614.2` ms; historical measured chunk/stripe=8192 geometry
  geometric mean across 8K/32K: `4065.9` ms (`1.627x` vs parent).
- Top candidates are a flat plateau (`4060.4`–`4061.5` ms across 10.5–11.1K
  chunk/stripe switches), so the surrogate does **not** establish a real gain
  over the measured 8K point; it narrows the next hardware bracket.
- Expected-improvement proposals (unmeasured, require an assigned lane;
  partition-deduplicated by actual solo `plan_chunks` cuts, all `stripe=off`):
  `chunk=11136,stripe=off` (EI `0.0064` log ms, support `0.63` log2 — measures
  the predicted-best solo partition not in the historical grid),
  `chunk=8704,stripe=off` (`0.0047`, support `0.12`), `chunk=6784,stripe=off`
  (`0.0030`, support `0.38`), `chunk=5248,stripe=off` (`0.0012`, support
  `0.51`). All four have distinct solo partitions; support distances are small
  local bracketing points, not recommendations. Single-request campaign mode
  cannot measure a company chunk axis below the solo stripe; that needs a
  separate concurrent/mixed-step arm.
- Without the memory budget the same surrogate extrapolates to
  `chunk=21376,stripe=off` (`4043.0` ms, support `0.54` log2,
  `memoryExtrapolated=true`, `soloChunk * promptTokens = 700,448,768` above the
  observed max `536,870,912`), demonstrating why peak-memory constraints and
  real receipts are required before any enablement.

## Gates, default and rollback

- Default off. No runtime code, scheduler default, switch, or serving profile
  changed; offline files only.
- Any geometry adopted later changes the prompt partition (and can change
  numerics on recurrent/fixed-grid models): it requires parent token parity
  where applicable, teacher-forced NLL/perplexity on ≥32,768 real tokens at ≥4
  positions, max/p99 logit error and first greedy divergence vs parent, and an
  assigned T3-HW ABBA run. Geometry overrides drop reviewed serving profiles.
- Rollback: delete the added offline files/changelog/`fork.yaml` entries; the
  parent path (`prefillChunkSize=512`, stripe off) is byte-for-byte unchanged.

## Overlap / integration

- Related unmerged PR #642 (`feat/sw60-59-combination-search-20261216`) ships a
  discrete MTP × KV-quant × chunk-geometry planner in
  `scripts/mtp_kv_chunk_search.py`; this harness uses distinct files and adds
  continuous search, real receipt calibration, expected-improvement proposals and
  a closed-loop runner. Both touch the `fork.yaml` Benchmarks section; expect a
  trivial restack conflict. PR #643 touches scheduler/kill-switch code, none of
  which is edited here. T6-INTEG (IMP-567) coordinates integration.
