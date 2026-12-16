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
  plan, pin and receipt validation. M5 numbers only come from M5 hardware;
  recorded logs and synthetic fixtures are never hardware evidence.

## Pinned identity and lane guards

Every hardware run must pin, in `run.json` (throughput) and inside each parity
receipt (parity), the same identity:

- `sdk_commit` (40-64 hex) and clean worktree; `BenchCBv2` source revision is a
  prefix of it.
- `mlx_swift_commit` (40-64 hex), matching `mlxSwiftRevision`.
- `bench_binary` path and SHA-256, `metallib_paths` and `metallib_sha256`,
  `model_path`, `model_revision` and `weights_sha256`, `chip`, `gpu_lock_owner`
  and the three pinned prompt files (`4k`, `16k`, `64k`) with SHA-256.
- Placeholder or repeated hashes, non-absolute paths, non-release builds and
  bounds outside the protocol buckets are refused.

The lane runs one GPU job at a time on a clean host: no `darkbloom`, `omlx`,
provider or other heavy process; load per core <= 0.5; AC power confirmed;
>=20 GiB free disk; exclusive GPU lease. The harness validates the recorded
host guard booleans and per-sample `load_per_core` (0..0.5), and marks a
comparison `CONFOUNDED` when arm mean load differs by more than 20%.

## Arms

Arms are cumulative and default off. Every arm runs on the same pinned SDK
commit; only the environment differs. Environment is scrubbed of inherited
`DARKBLOOM_*`, `MLX_*`, `DYLD_*`, `MTL_*` and `METAL_*` before each sample.

| Arm | Label | Environment (exact values) | Readiness (2026-12-16) |
| --- | --- | --- | --- |
| A | parent defaults | empty | base `70a1522f` |
| B | exact package | `DARKBLOOM_QWEN4_EXACT_PACKAGE=1` | BIG-02 local MLX `9829040e`, provider branch `80110be721` (forwarding `c40ad47e25`); review pending |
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

Arm E's two switches gate mixed/concurrent rows, and `BenchCBv2` campaign mode
fixes `maxConcurrentRequests=1` (`campaignSchedulerConfig`), so arm E has no
campaign speed cell; it is proven through the external provider concurrency
driver (SW-42) and parity scenarios that exercise mixed cohorts. Arm F is not an
SDK environment arm.

## Throughput ABBA design

`BenchCBv2` campaign receipts (`schemaVersion: 2`) drive the engine cells:
prompt buckets `4k` (3,500-5,000 tokens), `16k` (14,000-18,000) and `64k`
(58,000-68,000); `--steps 1024`, `--mode perf`, `--receipt`, pinned model/SDK
revisions and a non-empty `--gpu-lock-owner`.

Each bucket runs four cells, for 12 cells total:

| Cell suffix | Profile | MTP depth | Prefill chunk | Output parity | Primary metric | Required route evidence |
| --- | --- | --- | --- | --- | --- | --- |
| `decode-plain` | `stock` | 0 | 512 | none | `decode_tps` | `decode=pinned-default`, `mtp=disabled` |
| `decode-mtp3` | `decode` | 3 | 512 | `fast` | `decode_tps` | `decode=inline-mtp`, `inline-fixed-k3,verify=rectangular`, `rounds/proposed/emitted > 0` |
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
wins require a point estimate of 1.02-1.03x and a 95% CI lower bound of 1.00x;
guard cells require no regression (point >= 1.00x, CI lower >= 0.98x);
`peakMemoryBytes` candidate/baseline per block must stay <= 1.05x.

### ABBA schedule and statistics

- Block order alternates: even blocks `A B B A`, odd blocks `B A A B`; one
  unmeasured warm-up per arm runs first (`A B`) and is excluded from statistics.
  Each plan with the default 3 blocks needs 504 samples across 36 comparisons;
  a 6-block plan extends to 6 pairs for MDE.
- **Minimum:** 3 ABBA blocks (6 measured runs per arm) before quoting a CI; 6
  or more blocks before quoting MDE. Each block arm value is the median of its
  two samples; the paired ratio is candidate/baseline (all primary metrics
  higher-is-better).
- **Estimate and interval:** geometric mean of paired ratios and two-sided 95%
  Student-t interval on paired log ratios (exact t quantile).
- **Sign test:** two-sided exact sign test, ties excluded.
- **MDE:** approximate 80% power log-scale MDE, reported only for >=6 blocks.
- Exactness inside every throughput comparison: all samples must share prompt
  SHA-256 and prompt token IDs, generated token IDs must be identical across
  arms/repeats/order, route strings must match the cell, MTP counters must show
  activity when enabled and disabled when off, and identity pins must match
  `run.json`.
- Verdict precedence: `INVALID` (schema/identity/host guard) > `FAILED`
  (tokens, point estimate or memory) > `CONFOUNDED` (arm load imbalance) >
  `UNRUN` / `INCONCLUSIVE` > `VALIDATED`.

### External cells and honest blockers

The generated plan records cells that engine receipts cannot produce:

- **200K buckets:** `BenchCBv2` `CampaignReceipt.validate()` caps prompt tokens
  at 80...70,000 (`Sources/BenchCBv2Core/BenchCBv2RealModel.swift`), so 200K
  prefill/decode needs the provider pin ABBA driver (SW-42 prefill 4K-300K) or
  a separately reviewed emitter.
- **B=1-4, delayed arrivals, mixed prefill+decode, restored prefixes, shared-Mac
  contention:** campaign mode is single-request. These require the SW-42
  provider pin ABBA runtime-concurrency driver and, for shared Macs, BIG-04
  admission/cache levers.
- **Arm E, arm F:** see above; not measurable in the single-request campaign or
  engine receipts.

## Parity matrix

Parity is exact token equality across arms, repeats and configurations, for
the Qwen4 model scope (`qwen4_moe`, `qwen4_moe_text` and `qwen4_`-guarded
Flash-Next paths). The plan defines 23 scenarios, 76 grid configurations and
676 required receipts (arms A-E, 2 repeats per configuration unless noted):

| Scenario | Dispatch site / coverage |
| --- | --- |
| `prefill-greedy`, `prefill-sampled` | prefill at 4K/16K/64K, greedy and fixed-seed sampled (`seed=20261216`) |
| `decode-plain-greedy`, `decode-plain-sampled` | plain decode B=1 at 4K/16K/64K and sampled |
| `decode-mtp-greedy`, `decode-mtp-sampled` | MTP verify depth 1-3, greedy and fixed-seed sampled |
| `decode-mtp-byte-exact` | depth 3 with `byte-exact` verification route |
| `decode-mtp-draft-rejection` | natural and forced draft rejection |
| `batch-plain`, `batch-mtp-cohort` | batched B=1-4 plain and B=2-4 MTP cohorts |
| `delayed-arrivals` | 320/2K/32K arrivals beside 1 and 3 decoders, plain and MTP |
| `mixed-prefill-decode` | mixed prefill+decode steps |
| `chunked-continuation` | prefill chunks 512/2048/4096/8192 |
| `prefix-capture-restore` | cold vs restored prefix at 4K/16K, plain and MTP |
| `assistant-prompt-replay` | assistant tool-history replay |
| `warmup-stability` | 8 warm-up steps followed by measured tokens |
| `rollback-all-off` | every candidate switch at its off/rollback value, plain and MTP |
| `rollback-<key>` (6) | `EXACT_PACKAGE=1` plus one constituent at its rollback value |

Cross-config equivalence groups additionally require the same tokens for:
plain vs MTP fast/byte-exact (greedy and sampled), chunk-size invariance, and
cold vs restored prefix. Each receipt carries the exact scenario knob set,
identity, exact arm environment, non-empty feature witnesses for every env key
(the lane runner records the route/self-check witness or states `inert` with
reason where a switch does not reach that shape), `prompt_sha256`,
`prompt_tokens`, `token_sha256` (mandatory) and optional local-only token IDs.
MTP configurations require `mtp_activity` counters with rounds/proposed/emitted
> 0; non-MTP configurations require null activity and a disabled route. Feature
route assertions from `BenchCBv2` (profile, target, prefill geometry, decode
route, MTP route/counters) are mechanical; env attestation proves the process
environment, and self-check/route witnesses are required for the bit-identical
constituents whose effect is not visible in the campaign route string. A
missing witness or route fails the receipt gate.

## Rollback and cache identity

- **Foreground:** unset the switch or set its rollback value; the parent
  environment and dispatch are restored byte for byte, with no new code path,
  precheck or warm-up running under the off value. `rollback-all-off` and every
  `rollback-<key>` parity scenario must reproduce arm A tokens.
- **Installed service:** the provider forwards only exact reviewed values
  through the LaunchAgent registry. For the package, remove
  `DARKBLOOM_QWEN4_EXACT_PACKAGE` and regenerate the plist before
  restart; a plain restart reuses the saved value. Only `HC_RPT8` and
  `SPARSE_SELECT_WIDE` off words are forwarded per key; the other four
  per-key opt-outs are foreground-only, so service rollback is whole-package.
- **Checkpoint identity:** the provider hashes `DARKBLOOM_QWEN4_*` values into
  the complete-checkpoint numerics fingerprint/namespace, so toggling the
  package or a constituent selects a new namespace (safe extra invalidation,
  one re-prefill; no cross-restore under another value).

## Promotion, canary and rollback

1. SDK CPU/GPU suites and provider forwarding tests green at the pinned head,
   including `Qwen4ExactPackageTests`, `Qwen4KillSwitchDocTests`,
   `Qwen4KernelVariantGuardTests`, `Qwen4PerformanceDefaultsTests` and the
   constituent kernel suites (not run by this unit).
2. Pinned M5 Max and M5 Ultra lane runs complete for all 36 throughput
   comparisons and the parity matrix; no cell regression; token parity exact;
   feature route/witness asserted; peak memory within 1.05x.
3. Canary one M5 Max and one M5 Ultra provider on the forward-off serving
   profile; check foreground and installed-service behavior match. Ramp
   1% -> 5% -> 25% -> 50% while watching decode TPS, prefill tok/s, TTFT
   p50/p95, e2e tok/s, error/OOM rate, MTP acceptance and peak memory on
   co-loaded Macs. Any failed gate stops promotion and rolls back, or reverts
   the candidate commits.

## Harness usage

```bash
# Offline plan, manifest and lane commands (no execution)
python3 scripts/qwen4_abba.py plan --blocks 3 --out plan.json
python3 scripts/qwen4_abba.py manifest --plan plan.json --out samples.jsonl
python3 scripts/qwen4_abba.py commands --plan plan.json --manifest samples.jsonl \
  --pins pins.json --out commands.jsonl

# Evaluate receipts on a lane (or with no directories to report UNRUN)
python3 scripts/qwen4_abba.py evaluate --plan plan.json \
  --run-dir <run-dir> --parity-dir <parity-dir> --out-md summary.md --out-json summary.json

# CPU tests (synthetic fixtures; 25 tests)
python3 -m unittest scripts/test_qwen4_abba.py -v
```

`commands` emits `BenchCBv2` argv and the scrubbed env for each planned sample;
it never runs them. `evaluate` reads `run.json`, `samples.jsonl` and the raw
campaign receipts, recomputes gates and writes a summary; with no receipts it
exits 1 and reports `UNRUN`. Exit codes: 0 all validated, 1 run/incomplete/
failed/unrun summary, 2 input/schema error.

The plan generator, manifest (`504` samples at 3 blocks), commands, receipt
validation, ABBA ordering, Student-t interval, sign test, MDE, parity matrix
and equivalence groups are covered by 25 CPU-only tests on synthetic fixtures.
The harness is pure Python standard library and has no GPU, model, network,
service or production access.

## Unrun and limits

- **All hardware runs are UNRUN.** No M5 Max/Ultra lane is assigned; no SDK
  build, test suite, GPU kernel run, provider build or canary has been executed
  by this unit.
- Engine receipts cannot prove production OpenRouter-style throughput, wire/
  TTFB latency, B>1/concurrent behavior, 200K prompts or cache/routing gains;
  those remain external cells driven by SW-42/BIG-05 and the provider canary.
- `Qwen4ExactPackageTests` etc. are listed as static requirements only; they
  must run on the assigned build lane.
