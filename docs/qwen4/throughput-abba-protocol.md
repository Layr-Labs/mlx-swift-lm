# Qwen4 BIG-02 throughput ABBA and parity protocol

> Last updated: 2026-12-16

This protocol defines how the Qwen4 throughput program (BIG-02, `~68 -> >=100`
OpenRouter-style tok/s) is measured and proven on Apple M5 Max and M5 Ultra
hardware. It is paired with an offline harness, `scripts/qwen4_abba.py`, and
CPU-only fixture tests, `scripts/test_qwen4_abba.py`.

**Current status: UNRUN.** No dedicated M5 Max or M5 Ultra lane is assigned to
this unit. Every throughput and parity cell below is `UNRUN` until a pinned,
exclusive lane produces receipts. The harness never launches `BenchCBv2`, a
provider, a model or a GPU job; tests use synthetic fixtures only and are never
evidence. No production reads or writes are part of this protocol.

## Scope and baseline

- **Top-line target:** production Qwen4 ~68 tok/s -> >=100 OpenRouter-style
  tok/s. Production numbers come from provider/coordinator receipts; engine
  receipts here are inputs, not the top-line metric.
- **Engine baseline (lead-provided):** production prefill ~4.3-6.5k tok/s vs
  lab ~8.3-9.8k; solo production decode ~100-111 tok/s (shared 72-100) vs lab
  150-180 plain / 220-250 MTP; ~47% of Qwen4 requests are >=16K prompt tokens;
  M5 Ultra/M5 Max fleet mix ~55%/45%. Sources: `plans/028-big-overhaul-bets.md`
  and `reports/BIG-02.md`.
- **Repo/base:** `Layr-Labs/mlx-swift-lm`, branch `feat/qwen4-ms-cache-hits` at
  `70a1522f847e706f9e9bb7052df9cfe4f2cb2d48` (verified live before branching).
  Provider base `5c319f4caa55a3379434b8127447f23496a8d4f5`. A lane plan pins one
  candidate SDK commit whose arms all default off; it does not mix SDK commits
  between arms.
- **Hardware scope:** only exact chips `Apple M5 Max` and `Apple M5 Ultra`.
  Other chips (including `Apple M5`, M3/M4 and unknown values) are refused by
  plan, pin, receipt and matrix validation. M5 numbers only come from M5
  hardware; recorded logs and synthetic fixtures are never hardware evidence.

## Pinned identity, freshness and lane guards

Every hardware run must pin, in `run.json` (throughput) and inside each parity
receipt (parity), the same identity:

- `sdk_commit` (40-64 hex, non-placeholder) and clean worktree; the `BenchCBv2`
  source revision is a prefix of it; `mlx_swift_commit` (40-64 hex) matching
  `mlxSwiftRevision`; `model_revision` (40-64 hex); `weights_sha256`;
  `bench_binary` and SHA-256; `metallib_paths` and digest; `model_path`;
  `chip`; `gpu_lock_owner`; and the three pinned prompt files (`4k`, `16k`,
  `64k`) with SHA-256 and bucket bounds.
- Placeholder hex (including zero commits/model revisions), repeated hashes,
  non-absolute paths and bucket-bound drift are refused. A campaign receipt's
  `gpuLockOwner` must equal the pinned `gpu_lock_owner`.
- Parity receipts must share one globally consistent `identity` across every
  grid row, scenario, arm and repeat; any change is `FAILED`. Every parity
  identity field is placeholder-checked.
- Every throughput sample must run in a fresh process: `samples.jsonl` carries
  `fresh_process: true` and a unique positive `process_pid`; missing, stale or
  reused PIDs are `INVALID_RUN`. `commands` emits one `BenchCBv2` invocation
  per sample with `"fresh_process": true` and the scrubbed environment.

The run record (`run.json`) and every sample host snapshot must record the
clean-host guards the harness validates:

- `providers_running: false`, `heavy_build_running: false` (no build or other
  heavy test overlap), `ac_power: true`, `disk_free_gib >= 20`,
  `gpu_lease_acquired: true`, `quiet_host: true`, `thermal_pressure` in
  `{"nominal", "fair"}`, and per-sample `load_per_core` in `0..0.5`.
- Each sample has `contaminated: bool` and `contamination_reasons: list[str]`.
  A contaminated sample (for example one overlapping a heavy build or a thermal
  excursion) is excluded with its reasons and the comparison remains `UNRUN`
  until rerun. An unflagged guard violation (load > 0.5, provider/build
  running, disk < 20 GiB, no lease, non-quiet host, serious/critical thermal
  state, or missing field) fails closed as `INVALID`.
- Arm mean load imbalance above 20% and block-vs-block arm median drift above
  10% mark a comparison `CONFOUNDED` and require rerun.

These checks validate the recorded snapshots and fail closed on missing data;
they cannot prove a lane runner did not fabricate a snapshot. The lane runner
owns the actual host probes and exclusive lease.

## Arms

Arms are cumulative and default off. Every arm runs on the same pinned SDK
commit; only the environment differs. Environment is scrubbed of inherited
`DARKBLOOM_*`, `MLX_*`, `DYLD_*`, `MTL_*` and `METAL_*` before each sample.

| Arm | Label | Environment (exact values) | Readiness (2026-12-16) |
| --- | --- | --- | --- |
| A | parent defaults | empty | base `70a1522f` |
| B | exact package | `DARKBLOOM_QWEN4_EXACT_PACKAGE=1` | BIG-02 local MLX `9829040e`; provider branch `80110be721` (forwarding `c40ad47e25`); review pending |
| C | selector/MoE/GDN | B + `DARKBLOOM_QWEN4_QSA_TOPK_COMPACT_DESC=1`, `DARKBLOOM_QWEN4_GDN_PREWORK_SLIDING=1`, `DARKBLOOM_QWEN4_MOE_PREFILL_ROW_ROUTER=1`, `DARKBLOOM_QWEN4_ROUTER_PREFILL=1` | Draft PRs SW-24 #629, SW-25 #640, SW-35 #638 |
| D | MTP width/carry | C + `DARKBLOOM_CBV2_MTP_WIDTH_LEARNING=1`, `DARKBLOOM_CBV2_MTP_MIXED_CARRY_ROUNDS=1` | Draft PRs SW-23 #628, SW-34 #637 |
| E | mixed batching | D + `DARKBLOOM_CBV2_PACKED_PREFILL_MIXED_SAMPLE=1`, `DARKBLOOM_CBV2_MIXED_STEP_SINGLE_PROMPT_CHUNK=1` | Draft PRs SW-33 #635, SW-28 #643; external provider driver only |
| F | engine stack + cache/routing | provider-side cache hits, admission and routing (BIG-01/BIG-04) | external provider canary only |

Arm B is the opt-in package of six bit-identical Qwen4 knobs; it is not a claim
of 68 -> 100 by itself. Per-key opt-outs stay available for attribution:
`DARKBLOOM_QWEN4_HC_RPT8=0`, `DARKBLOOM_QWEN4_MOE_FRONT_PAIRED=0`,
`DARKBLOOM_QWEN4_GDN_STEP_ROWS=4`, `DARKBLOOM_QWEN4_GDN_DEFER_Y=0`,
`DARKBLOOM_QWEN4_QSA_STRIDED_KV=0`, `DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE=0`.
`DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE` is inert on M5 Max (`applegpu_g17s`) and
engages only on M5 Ultra (`applegpu_g17d`), so no M5 Max gain may be attributed
to it. `DARKBLOOM_CBV2_MTP_EARLY_DRAFTS` is deliberately excluded from arm D:
SW-23 documents it only for stateless drafters (Gemma 4); Qwen4 uses stateful
drafters and the switch would be inert.

Arm C/D/E semantics live in draft PRs / unpushed local branches; verifying
their exact switch behavior and rollback precedence against the pinned
candidate head is an external review prerequisite before those arms can justify
enablement. Arm E's two switches gate mixed/concurrent rows, and `BenchCBv2`
campaign mode fixes `maxConcurrentRequests=1` (`campaignSchedulerConfig`), so
arm E has no campaign speed cell; it is proven through the external provider
concurrency driver and parity scenarios that exercise mixed cohorts. Arm F is
not an SDK environment arm.

## Throughput ABBA design

`BenchCBv2` campaign receipts (`schemaVersion: 2`) drive the engine cells:
prompt buckets `4k` (3,500-5,000 tokens), `16k` (14,000-18,000) and `64k`
(58,000-68,000); `--steps 1024`, `--mode perf`, `--receipt`, pinned model/SDK
revisions and a non-empty `--gpu-lock-owner` equal to the pin.

Each bucket runs four cells, for 12 cells total:

| Cell suffix | Profile | MTP depth | Prefill chunk | Output parity | Primary metric | Required route evidence |
| --- | --- | --- | --- | --- | --- | --- |
| `decode-plain` | `stock` | 0 | 512 | none | `decode_tps` | `decode=pinned-default`, `mtp=disabled` |
| `decode-mtp3` | `decode` | 3 | 512 | `fast` | `decode_tps` | `decode=inline-mtp`, `inline-fixed-k3,verify=rectangular`, rounds/proposed/emitted > 0 |
| `prefill` | `prefill` | 0 | 4096 | none | `prefill_tps` | `chunk=4096,solo-stripe=off`, `target=pinned-default`, `mtp=disabled` |
| `full-mtp3` | `full` | 3 | 4096 | `fast` | `e2e_tps` | optimized target, `decode=inline-mtp`, MTP counters active |

Derived metrics from `phaseMetrics` (engine submit -> last token, not TTFB or
network): `decode_tps = (generatedTokens-1)/(lastTokenAt-firstTokenAt)`,
`prefill_tps = promptTokens/(firstTokenAt-submittedAt)`,
`ttft_ms = 1000*(firstTokenAt-submittedAt)`,
`e2e_tps = generatedTokens/(lastTokenAt-submittedAt)`. `e2e_tps` is an
engine-level approximation for ranking arms; it does not replace the
OpenRouter-style provider measurement.

Three cumulative comparisons are planned: `A -> B`, `B -> C`, `C -> D`, each
across all 12 cells (36 comparisons). Gates are in the generated plan: claimed
wins (primary claims, `min_speedup > 1.0`) require a point estimate of
1.02-1.03x; guard cells require point >= 1.00x and a two-sided 95% CI lower
bound >= 0.98-1.00x; `peakMemoryBytes` candidate/baseline per block must stay
<= 1.05x.

### ABBA schedule, multiplicity and timing contract

- **Blocks and samples:** default 6 ABBA blocks per comparison (`--blocks` must
  be >= 3), 1 unmeasured warm-up per arm, 4 samples per block. Block order
  alternates: even blocks `A B B A`, odd blocks `B A A B`; warm-ups run before
  blocks and are excluded from statistics. The default plan has 36 comparisons
  x (6 blocks x 4 + 2 warm-ups) = **936 samples**. Each sample is a fresh
  process (unique PID).
- **Minimum blocks:** 3 blocks (6 measured runs per arm) are the minimum to
  quote a CI and validate a guard/non-inferiority cell. Primary speedup claims
  also require the sign test and multiplicity gates, which need 6 blocks; a
  3-block primary claim therefore stops at `INCONCLUSIVE` even if its point
  estimate passes.
- **Estimate and interval:** geometric mean of paired block-median ratios and
  two-sided 95% Student-t interval on paired log ratios (exact t quantile).
- **Empirical noise band:** for every block and arm, the relative half
  difference of its two same-arm samples `|x1-x2|/mean` (primary metric); the
  noise band is the 95th percentile of those terms. Primary claims require the
  observed geometric-mean gain (`geomean - 1`) to be at least the noise band.
  Guard cells report the noise band without gating on it.
- **Percentiles:** `p50`, `p95` and `p99` are reported per arm for the primary
  metric and for `decode_tps`, `prefill_tps`, `ttft_ms` and `e2e_tps`
  (nearest-rank).
- **Sign test:** two-sided exact sign test, ties excluded. Primary claims
  require `p <= 0.05`; it is reported for guard cells.
- **Multiplicity:** pre-registered Holm-Bonferroni family = all primary claims
  (`min_speedup > 1.0`) across the plan, alpha 0.05. Each claim computes a
  one-sided t-test p-value of the paired log ratio against `log(min_speedup)`;
  Holm step-down compares sorted p-values to `0.05 / (family_size - rank)`.
  Failing the multiplicity gate downgrades a primary claim to `INCONCLUSIVE`.
  Guard cells use the two-sided 95% CI lower bound against `min_ci_lower`
  instead.
- **Thermal/drift guard:** for each arm, the block-median span
  `(max - min) / min` must be <= 0.10; above that the comparison is
  `CONFOUNDED` and must be rerun. `thermal_pressure` must be nominal/fair on
  every sample; contaminated samples are excluded and require rerun.
- **Exactness inside every throughput comparison:** all samples must share
  prompt SHA-256 and prompt token IDs, generated token IDs must be identical
  across arms/repeats/order, route strings and MTP counters must match the
  cell, and identity/host/process checks must pass.
- **Verdict precedence:** `INVALID` > `FAILED` > `CONFOUNDED` > `UNRUN`/
  `INCONCLUSIVE` > `VALIDATED`. The CLI uses the same precedence overall; a
  `CONFOUNDED` throughput run reports `overall_status: CONFOUNDED`.

Primary claims require: point >= `min_speedup`, CI lower >= `min_ci_lower`,
memory ratio <= 1.05, noise band gate, sign-test gate, Holm-Bonferroni
significance and no drift/confound. Guard cells require point >= 1.00, CI lower
>= `min_ci_lower`, memory gate and no drift/confound.

### External cells and honest blockers

The generated plan records cells that engine receipts cannot produce; each has
an owner and explicit blocker:

- **200K buckets:** `BenchCBv2` `CampaignReceipt.validate()` caps prompt tokens
  at 80...70,000 (`Sources/BenchCBv2Core/BenchCBv2RealModel.swift`), so 200K
  needs the provider pin ABBA driver or a separately reviewed emitter. SW-42
  (`d-inference scripts/qualify-pin-abba.py`) accepts arbitrary prefill lengths
  in code, but its current example/plan only defines a `prefill-4k` cell
  (`[4096]`); 4K-300K cells must be added at exact pins (owner SW-42/BIG-05).
- **B=1-4, delayed arrivals, mixed prefill+decode, restored prefixes:** campaign
  mode is single-request. These need SW-42 provider runtime-concurrency cells
  at exact pins (SW-42 is local/unpushed, review pending, and has no clean arm
  builds yet).
- **Shared-Mac contention:** SW-42's run guard refuses busy hosts/providers,
  which is correct for clean ABBA but means the shared-Mac contention grid
  (320/2K/32K arrivals beside 1 and 3 decoders on a co-loaded Mac) needs a
  separate busy/shared-Mac provider driver owned by BIG-04 plus a dedicated
  provider lane. It cannot be run by `sw42-provider-pin-abba` as written.
- **Arm E, arm F:** E's switches gate mixed/concurrent rows and cannot be
  speed-gated by single-request campaign; F is provider/coordinator cache and
  routing, measurable only in a provider canary. Engine receipts cannot judge
  either.

## Parity matrix

Parity is exact token equality across arms, repeats and configurations, for
the Qwen4 model scope (`qwen4_moe`, `qwen4_moe_text` and `qwen4_`-guarded
Flash-Next paths). The plan defines **28 scenarios, 97 grid configurations and
886 required receipts** (arms A-E, 2 repeats per configuration unless noted).
The plan also maps AGENTS §7 items to scenarios in `agents_section7_coverage`.

| Scenario | Exact configured coverage |
| --- | --- |
| `prefill-greedy`, `prefill-sampled` | prefill at 4K/16K/64K, greedy and fixed-seed sampled (`seed=20261216`), chunk 4096 |
| `decode-plain-greedy`, `decode-plain-sampled` | plain decode B=1 at 4K/16K/64K, greedy and fixed-seed sampled |
| `decode-mtp-greedy` | MTP depth 1-3 at 4K/16K/64K, greedy, fast verify |
| `decode-mtp-sampled` | MTP depth 1-3 at 4K/16K, fixed-seed sampled |
| `decode-mtp-byte-exact` | depth 3 at 4K with byte-exact verify |
| `decode-mtp-draft-rejection` | natural, forced-full and forced-partial draft rejection at depth 3 |
| `batch-plain`, `batch-mtp-cohort` | B=1-4 plain; B=2-4 MTP cohort verify at depth 3 |
| `delayed-arrivals` | 320/2K/32K arrivals beside 1 and 3 decoders, plain and MTP |
| `mixed-prefill-decode` | mixed prefill+decode step, plain and MTP |
| `chunked-continuation` | chunks 512/2048/4096/8192 at 16K |
| `prefix-capture-restore` | cold vs restored prefix at 4K/16K, plain and MTP |
| `next-step-kv` | next-step KV state/carry parity, plain and MTP |
| `page-partition-segment-sliding-ring` | paged KV page, partition, segment and sliding-ring boundaries |
| `ssd-vs-ram-restore` | cold vs warm RAM restore vs SSD restore at 4K, plain and MTP |
| `long-context-parity` | 262K and 524K long-context prefill/decode, plain and MTP |
| `assistant-prompt-replay` | assistant tool-history replay |
| `warmup-stability` | 8 warm-up steps then measured tokens |
| `wide-mtp-route-witness` | depth 3 fast MTP requiring a `qmv_wide` route witness |
| `rollback-all-off` | every candidate switch at off/rollback value, plain and MTP |
| `rollback-<key>` (6) | `EXACT_PACKAGE=1` plus one constituent at its rollback value |

Each parity receipt must carry the exact scenario knob set, a globally
consistent identity, exact arm environment, non-empty feature witnesses for
every env key, the required `route_summary` string map, `prompt_sha256`,
`prompt_tokens`, `token_sha256` (mandatory) and optional local-only token IDs.

- **Route summary is mandatory and fail-closed:** a missing or null
  `route_summary` is rejected. Non-MTP configs require `decode=pinned-default`,
  `mtp=disabled` and no output parity fields. MTP configs require
  `decode=inline-mtp`, a parseable
  `inline-fixed-k<depth>,verify=<mode>,rounds=...,proposed=...,accepted=...,emitted=...`
  with matching depth/verify and positive rounds/proposed/emitted,
  `accepted <= proposed`, plus matching `outputParity`/`verificationRoute`.
- **Feature witnesses:** every env key needs a non-empty witness (route or
  self-check evidence, or an explicit `inert` reason where a switch does not
  reach that shape). `wide-mtp-route-witness` additionally requires the
  `qmv_wide` token in a witness or route value.
- **Identity pinning:** one identity across all receipts (rows, scenarios, arms,
  repeats); cross-row or cross-scenario identity changes fail the whole matrix.
- **Equivalence groups:** compare every variant's token digest in each matched
  subgroup against one expected digest (no overwrite by key): plain vs all MTP
  variants including fast depth-3 and byte-exact depth-3 (greedy and sampled),
  chunk-size invariance, cold vs restored prefix, and cold/RAM/SSD restore.
- **Rollback:** `rollback-all-off` and every `rollback-<key>` scenario require
  token equality with arm A and their exact env/witness/route checks.
- **Long context and external cells:** `long-context-parity` (262K/524K) and
  provider-driver scenarios (`batch-*`, `delayed-arrivals`, `mixed-*`,
  `prefix-*`, `ssd-vs-ram-restore`, `next-step-kv`, page/partition boundaries,
  assistant replay) need the SW-42/provider runtime driver at exact pins;
  `benchcbv2-campaign` can emit the 4K-64K engine-side exactness receipts.

## Rollback and cache identity

- **Foreground:** unset the switch or set its rollback value; the parent
  environment and dispatch are restored byte for byte, with no new code path,
  precheck or warm-up running under the off value. `rollback-all-off` and every
  `rollback-<key>` parity scenario must reproduce arm A tokens.
- **Installed service:** the provider forwards only exact reviewed values
  through the LaunchAgent registry. For the package, remove
  `DARKBLOOM_QWEN4_EXACT_PACKAGE` and regenerate the plist before restart; a
  plain restart reuses the saved value. Only `HC_RPT8` and
  `SPARSE_SELECT_WIDE` off words are forwarded per key; the other four per-key
  opt-outs are foreground-only, so service rollback is whole-package.
- **Checkpoint identity:** the provider hashes `DARKBLOOM_QWEN4_*` values into
  the complete-checkpoint numerics fingerprint/namespace, so toggling the
  package or a constituent selects a new namespace (safe extra invalidation,
  one re-prefill; no cross-restore under another value).

## Promotion, canary and rollback

1. SDK CPU/GPU suites and provider forwarding tests green at the pinned head,
   including `Qwen4ExactPackageTests`, `Qwen4KillSwitchDocTests`,
   `Qwen4KernelVariantGuardTests`, `Qwen4PerformanceDefaultsTests` and the
   constituent kernel suites (not run by this unit).
2. Pinned quiet M5 Max and M5 Ultra lane runs complete for all 36 throughput
   comparisons (6 blocks each, primary claims VALIDATED under multiplicity,
   noise-band, sign-test and drift gates) and the parity matrix (all 886
   receipts VALIDATED with exact tokens, route/witness and global identity
   pins); peak memory within 1.05x.
3. Canary one M5 Max and one M5 Ultra provider on the forward-off serving
   profile; check foreground and installed-service behavior match. Ramp
   1% -> 5% -> 25% -> 50% while watching decode TPS, prefill tok/s, TTFT
   p50/p95/p99, e2e tok/s, error/OOM rate, MTP acceptance and peak memory on
   co-loaded Macs. Any failed gate stops promotion and rolls back, or reverts
   the candidate commits.

## Harness usage

```bash
# Offline plan, manifest and lane commands (no execution)
python3 scripts/qwen4_abba.py plan --blocks 6 --out plan.json
python3 scripts/qwen4_abba.py manifest --plan plan.json --out samples.jsonl
python3 scripts/qwen4_abba.py commands --plan plan.json --manifest samples.jsonl \
  --pins pins.json --out commands.jsonl

# Evaluate receipts on a lane (or with no directories to report UNRUN)
python3 scripts/qwen4_abba.py evaluate --plan plan.json \
  --run-dir <run-dir> --parity-dir <parity-dir> --out-md summary.md --out-json summary.json

# CPU tests (synthetic fixtures; 37 tests)
python3 -m unittest scripts/test_qwen4_abba.py -v
```

`commands` validates that the manifest contains every planned sample exactly
once and rejects tampered, truncated, duplicated or malformed manifests with
exit code 2. It emits `BenchCBv2` argv, the scrubbed env and `fresh_process:
true` for each sample; it never runs them. `evaluate` reads `run.json`,
`samples.jsonl` and raw campaign receipts, recomputes all gates and writes a
summary; with no receipts it exits 1 and reports `UNRUN`. Exit codes: 0 all
validated, 1 run/incomplete/failed/confounded/unrun summary, 2 input/schema
error.

The plan generator, manifest (936 samples at 6 blocks), commands, receipt
validation, ABBA ordering, empirical noise band, percentiles, Student-t
interval, sign test, Holm-Bonferroni multiplicity, drift/thermal/host/
contamination/fresh-process guards, parity matrix, mandatory route/witness
checks, global identity pinning, equivalence groups and the reported
adversarial regressions are covered by 37 CPU-only tests on synthetic fixtures.
The harness is pure Python standard library and has no GPU, model, network,
service or production access.

## Unrun and limits

- **All hardware runs are UNRUN.** No M5 Max/Ultra lane is assigned; no SDK
  build, test suite, GPU kernel run, provider build or canary has been executed
  by this unit.
- Engine receipts cannot prove production OpenRouter-style throughput, wire/
  TTFB latency, B>1/concurrent behavior, 200K/262K/524K prompts, shared-Mac
  contention or cache/routing gains; those remain external cells driven by
  SW-42/BIG-04/BIG-05 and the provider canary.
- `Qwen4ExactPackageTests` etc. are listed as static requirements only; they
  must run on the assigned build lane. Arm C/D/E switch semantics and rollback
  precedence live in draft/unpushed branches and need re-verification at the
  pinned candidate head before enablement.
