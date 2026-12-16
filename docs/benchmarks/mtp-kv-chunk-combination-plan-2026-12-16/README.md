# MTP depth × KV quantization × chunk geometry combination search and ABBA plan

Last updated: 2026-12-16.

Status: **offline planning harness and benchmark plan only; GPU/M5 evidence is
UNRUN.** No inference code, default, serving profile, switch or model changed.
The only executable artifacts are a Python search/plan generator and its tests.

Base: `feat/qwen4-ms-cache-hits` @ `70a1522f847e706f9e9bb7052df9cfe4f2cb2d48`
(live at branching time). Branch:
`feat/sw60-59-combination-search-20261216`. Related work: SW-23 `#628`
(MTP width learning and early drafts), SW-27 `#630` (Gemma 4 columns-as-rows),
SW-29 (KV quantization, quality proof pending), SW-34 (speculative engine
parity). This branch does not edit shared inference code or their files.

## Deliverables

- `scripts/mtp_kv_chunk_search.py` — enumerates eligible combinations of MTP
  depth/switches, live KV quantization profile and chunk geometry; computes a
  transparent planning model with a scenario grid and uncertainty bands; emits
  a token-parity/quality-gated ABBA plan and arm matrix; calibrates receipt
  timings with its `calibrate` subcommand.
- `scripts/test_mtp_kv_chunk_search.py` — 21 stdlib `unittest` tests for the
  byte identities/ratios, MTP committed-token/cost model, chunk prior shape,
  eligibility/gates, determinism, ABBA schedules and receipt parsing.
- This document and `changelog.d/mtp-kv-chunk-combination-search.md`; fork.yaml
  description/globs.

Reproduce:

```sh
python3 scripts/mtp_kv_chunk_search.py self-test
python3 -m unittest -v scripts/test_mtp_kv_chunk_search.py
python3 scripts/mtp_kv_chunk_search.py search --json-out /tmp/search.json
python3 scripts/mtp_kv_chunk_search.py plan --json-out /tmp/plan.json
python3 scripts/mtp_kv_chunk_search.py calibrate --receipts benchmarks/qwen36-a3b
```

## Knob catalog (exact SDK surfaces)

### MTP depth and exact-token MTP switches

| Axis | Surface | Default / values | Tokens |
|---|---|---|---|
| Engine MTP config | `CBv2MTPConfig.enabled`, `maxDraftTokens`, `fixedDraftTokens`, `fixedDraftTokensByDecodeRows`, `verificationMode`, `maxAutomaticRectangularTokens`, `maxSpeculativeBatch` | `fixedDraftTokens = nil` selects adaptive; fixed `0...maxDraftTokens` available; `maxDraftTokens` clamped 0...7 (production matrix 1...8 verify width). Automatic mode with `maxAutomaticRectangularTokens = 0` performs **no speculative work** until the integrator claims a verified envelope. | exact target-authoritative for every depth |
| Qwen4 chain maximum | `DARKBLOOM_QWEN_MTP_MAX_DRAFT` | default 3 for `qwen4_moe`, 4 for Flash-Next; accepts 1...5 (`Qwen4ExpMTP.swift`). Fixed depth is a config choice, not an env value. | unchanged |
| Width learning (SW-23) | `DARKBLOOM_CBV2_MTP_WIDTH_LEARNING=1` | off; `1/true/yes/on`; keys adaptive/marginal costs, acceptance and baselines by exact planned decode rows; fixed-depth plans unaffected | unchanged |
| Early drafts (SW-23) | `DARKBLOOM_CBV2_MTP_EARLY_DRAFTS=1` | off; eligible stateless drafters declaring early submission (Gemma 4); stateful drafters keep parent behavior | unchanged (timing only) |
| Gemma 4 columns-as-rows (SW-27) | `DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS=1` | off; Gemma 4 rectangular verify batches columns into decode rows; declines borrowed-KV/unsupported geometry; silently no-ops if pool lacks `segmentSizeBytes` | unchanged |
| Master kill | `DARKBLOOM_CBV2_MTP=0/false/no/off` | no override when unset; disables MTP when off word | unchanged |

MTP rounds always verify target-authoritatively, so these switch/depth changes
are **exact-token class** and require the G1 token-parity plus witness gate. A
zero round count when MTP is expected invalidates the arm instead of counting
as neutral.

### Live KV quantization

`PagedKVQuantizationPolicy` resolves live precision from
`DARKBLOOM_CBV2_KV_QUANTIZATION` (or per-model/global saved provider setting;
default live `native`). Checkpoints have a separate
`DARKBLOOM_CBV2_CHECKPOINT_QUANTIZATION` key (default checkpoint `balanced`).

| Live word | Profile | Identity (`version=2`, FP32 metadata, Hadamard r128, recent 128) | Packed/native bytes per K+V head row, f16/bf16 native |
|---|---|---|---|
| `native` / `off` / `0` | none | — | 100% |
| `k8v8` / `int8` | K8/V8, g64 | `affine-v2-k8v8-g64-f32-h128-s1-r128` | 56.25% |
| `k8v4` | K8/V4, g64 | `affine-v2-k8v4-g64-f32-h128-s1-r128` | 43.75% |
| `balanced` / `k4v4` / `int4` / `on` | K4/V4, g64 | `affine-v2-k4v4-g64-f32-h128-s1-r128` | 31.25% |

The packed stream is lossy: G2 quality proof is mandatory. Key constraints from
`docs/runtime-kv-quantization.md`, `PagedKVQuantizationPolicy.swift` and
`PagedKVBackend+Segmented.swift`:

- Requires paged execution. `mimo_v2` resolves native; `flint` refuses anything
  but native. Shared/borrowed KV owners and windows at most the 128-token recent
  band stay native. Unsupported geometry fails before writes.
- Packed pages hold codes+metadata for **every** stored row while a separately
  owned native recent band keeps 128 original tokens plus pending prefill and
  speculative tokens. At short sequences (for example 64-128 tokens) the packed
  mirror plus native band exceeds native bytes; savings grow with context.
- **MTP interaction:** `PagedKVBackend.supportsOrdinaryDecodeChaining` is
  `!usesQuantizedStorage`. Quantized retirement drains before compaction, so
  adaptive MTP compares against isolated ordinary decode and cannot reuse the
  chained native baseline. Do not assume MTP speedup and KV memory savings are
  additive.
- Packed storage disables legacy prefix reuse, not paged execution checks;
  complete checkpoints have their own affine-paged formats. Quantization
  identity belongs in cache/checkpoint numerics identity.
- Qwen4 compact QSA reconstructs only selected rows through
  `PagedQuantizedSelectedGather` with inverse rotation and exact native
  overlay; the native selected reader refuses packed storage.
- The 512 MiB paged segment path (`DARKBLOOM_QWEN4_PAGED_SEGMENT_MIB=512`)
  passes `modelType: nil` when quantization is present, so packed pools always
  use the 64 MiB serving segment. Eligible unquantized M5 A3B long-context
  pools can still use 512 MiB.

### Chunk geometry

`CBv2SchedulerConfig` exposes `prefillChunkSize` (default 512),
`soloPrefillStripeTokens` (nil), `maxBatchedTokensPerStep` (2048),
`maxConcurrentPartialPrefills`, `mixedStepPrefillTokenCap`
(`DARKBLOOM_CBV2_MIXED_PREFILL_CAP` fallback), `maxPrefillRowsPerStep`, and
`decodeStepsBetweenPrefillChunks`. `SchedulerV2` adds `fixedPrefillChunkGrid`,
`prefillChunkAlignment` and `disarmsSoloStripe`.

- **Qwen4-35B-A3B (`qwen4_moe`):** `Qwen4ExpMultirow.companyInvariantPrefill`
  is on by default (`DARKBLOOM_QWEN4_COMPANY_INVARIANT_PREFILL`; `0/false/off/no`
  restores the historical lone-request 2,048-token solo stripe with plain
  chunks beside others). With exact multirow, every text prompt is cut on one
  fixed grid = resolved solo stripe or `prefillChunkSize`, alone or in
  company, and each grid cell runs whole or waits. Changing that grid changes
  the prompt partition, so **chunk geometry on Qwen4 is numeric-class**, not a
  free parity-preserving speed knob. The fixed grid is also required for the
  tight MTP backlog admission path (`DARKBLOOM_QWEN4_MTP_BACKLOG_TIGHT`, on for
  `qwen4_moe`).
- **Gemma 4 26B A4B / 31B:** `soloPrefillStripeTokens` arms only when one text
  request holds the schedulable population and no decode/waiter is present;
  mixed/company prompt chunks use `prefillChunkSize`. This decouples solo
  prefill/TTFT from mixed decode interference, so `(chunk=512, stripe=8192)` is
  a distinct candidate from `(chunk=8192, stripe=8192)`. The SDK defaults are
  `chunk=512, stripe=off`; the provider serving profile is outside this repo.
- **Interaction with MTP:** decode rows are planned before prompt rows; a grid
  cell that does not fit the remaining step budget waits or claims a later
  step, and MTP verify rows (`B × (1+k)`) consume the same budget. Larger
  chunks/grids therefore need explicit mixed-contention measurement, not just
  solo prefill timing.
- **Interaction with KV quantization:** packed prefill attention workspace
  grows with chunk length times history; keep chunk sizes bounded by `kv-gb`,
  pool `maxPrefillChunk` and peak-memory checks. Quantized pools cannot use the
  512 MiB segment eligibility.

## Offline search method

This is a ranking prior, not bench evidence. Model profiles:
`qwen4-35b-a3b` (10 full layers, 2 KV heads, headDim 256 from A3B test geometry
and the 10-layer note in `PagedKVBackend+Segmented.swift`),
`gemma4-26b-a4b` (30 layers: 25 sliding headDim 256/8 KV heads/window 1024 and
5 full headDim 512/2 KV heads from `PagedDecodeProfiler.gemma4LayerKinds()`),
and `gemma4-31b` (MTP depth 3; relative memory only). Absolute base decode and
prefill rates are planning priors (140/3500 for Qwen4, 81/1800 for Gemma 4
26B, 45/1100 for Gemma 4 31B); they set the TTFT-vs-decode weight only.

Cost model per workload (`solo_decode` 2K prompt/512 output/B=1;
`solo_long_prefill` 32K/64/B=1; `mixed_batch4` 8K/256/B=4 with mixed penalty):

- MTP round at depth `k`: expected committed tokens `1 + p + ... + p^k`;
  round cost `1 + k·draft_ratio + k·verify_marginal_ratio`; `early_drafts`
  multiplies round cost by a host-overlap factor; `columns_as_rows` multiplies
  verify marginal cost. Fixed depth uses its `k`; adaptive uses the best depth
  in `0...max_drafts` times a tracking factor, and width learning adds a small
  tracking gain. The inability to chain quantized ordinary decode multiplies
  decode speed by `chaining_penalty` when quantized storage and MTP are combined.
- Chunk prefill time uses the historical Qwen 3.6 A3B chunk curve (8K/32K
  timings from `benchmarks/qwen36-a3b/OPTIMIZATION_LEDGER.md`, log-interpolated
  and clamped outside 8K-32K); this is a **different artifact/build**, used only
  for relative shape. Larger mixed chunks pay a modeled decode-interference
  penalty per doubling above baseline.
- 216 scenario points: acceptance p `{0.55, 0.72, 0.88}`, draft ratio
  `{0.14, 0.24}`, verify marginal `{0.08, 0.18, 0.30}`, quant decode factor
  `{0.95, 1.0, 1.05}`, chaining penalty `{0.90, 1.0}`, mixed penalty per
  doubling `{0.02, 0.06}`. Headline number is median lift; p10 and win rate
  expose sensitivity.

Quantization memory is exact for the documented layout (native band 128,
packed row bytes with FP32 scale+offset) but excludes page metadata, padding,
GDN/PLE/QSA auxiliary state and other tensors:

| Model | Native MiB per 32K sequence | K8/V8 effective | K8/V4 effective | K4/V4 effective |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B (10 full layers) | 640.0 | 362.5 (56.6%) | 282.5 (44.1%) | 202.5 (31.6%) |
| Gemma 4 26B A4B (5 full + 25 sliding@1024) | 840.0 | 500.0 (59.5%) | 395.0 (47.0%) | 290.0 (34.5%) |

At 64-128 tokens the paired packed mirror + native recent band is 131-156% of
native; at 1K balanced is 43.8%; at 128K it approaches 31-32%. Quantized KV is a
long-context/capacity lever, not a short-context memory win.

## Offline search results (UNRUN predictions)

### Qwen4-35B-A3B

Exact-token MTP (native KV, unchanged grid), lift vs production default
(adaptive max=3, width learning off):

| MTP | solo decode median / p10 | wins vs default |
|---|---|---|
| adaptive max=3 + width-learning | 1.016 / 1.015 | 94.4% |
| adaptive max=3 (production default) | 1.000 / 1.000 | baseline |
| fixed-k2 | 0.992 / 0.944 | 33.3% |
| fixed-k1 | 0.993 / 0.885 | 38.9% |
| fixed-k3 | 0.986 / 0.849 | 38.9% |
| MTP off | 0.829 / 0.663 | 0% |

Adaptive depth is robust across unknown acceptance/cost; a single fixed depth
loses in scenarios where the optimum moves, and MTP off costs ~18% solo decode.
Width learning is a small, exact-token candidate worth ABBA at exact width.

One-factor impact at the base scenario (relative to production default):

| Knob | solo decode | long prefill | mixed B4 | Gate class |
|---|---:|---:|---:|---|
| chunk=8192,stripe=8192 | 1.028 | 1.044 | 1.095 | chunk numeric (G2) |
| chunk=4096,stripe=4096 | 1.027 | 1.012 | 1.097 | chunk numeric (G2) |
| chunk=1024,stripe=1024 | 0.988 | 0.887 | 0.959 | chunk numeric (G2) |
| chunk=512,stripe=512 | 0.931 | 0.699 | 0.787 | chunk numeric (G2) |
| `k8v8` / `k8v4` / `balanced` live KV | 0.943 | 0.997 | 0.973 | lossy KV (G2) |
| MTP off | 0.818 | 0.990 | 0.908 | exact tokens |

Robust top combinations (geometric mean over workloads/scenarios, vs parent /
vs production default): native + grid 8192 + adaptive max=3 + width-learning
(1.165 / 1.061), native + grid 8192 + adaptive max=3 (1.156 / 1.051), native +
grid 4096 + adaptive max=3 + width-learning (1.156 / 1.051). All chunk changes
carry the numeric-class gate. Quantized combinations add the chaining-penalty
loss in this model and sit below native on latency while saving memory; treat
KV quantization as a capacity experiment until SW-29 quality evidence and ABBA
say otherwise.

### Gemma 4 26B A4B (and 31B shape)

Exact-token MTP (native KV, baseline chunk 512/stripe off), lift vs default
(adaptive max=2):

| MTP switch stack | solo decode median / p10 | wins vs default |
|---|---|---|
| adaptive + width-learning + early-drafts + columns-as-rows | 1.142 / 1.109 | 100% |
| adaptive + early-drafts + columns-as-rows | 1.125 / 1.093 | 100% |
| fixed-k2 + early-drafts + columns-as-rows | 1.122 / 1.080 | 100% |
| adaptive + width-learning + early-drafts | 1.085 / 1.078 | 100% |
| fixed-k2 + early-drafts | 1.082 / 1.013 | 94.4% |

The switch effects are modeled as separable timing reductions and must be
attributed one switch at a time in ABBA (G1b). They cannot change tokens.

Chunk geometry at base scenario:

| Chunk / stripe | solo decode | long prefill | mixed B4 | Gate class |
|---|---:|---:|---:|---|
| 8192 / 8192 | 1.085 | 1.490 | 1.323 | chunk numeric |
| 4096 / 4096 | 1.083 | 1.444 | 1.327 | chunk numeric |
| 512 / 8192 (stripe-only) | 1.085 | 1.490 | 1.000 | chunk numeric |
| 2048 / 2048 | 1.060 | 1.427 | 1.225 | chunk numeric |
| 1024 / 1024 | 1.050 | 1.267 | 1.190 | chunk numeric |

The stripe-only `512/8192` candidate gets the solo TTFT/prefill win without
enlarging the mixed chunk, but does not improve mixed-prompt prefill. Which is
better depends on production concurrency mix; this is why the ABBA matrix has
dedicated mixed-contention cells. Robust top combos: native + 8192/8192 + the
full exact-token switch stack (1.515 / 1.376 vs parent/default), then the same
with fixed-k2. Gemma 4 31B has the same shape with 1.149 solo-decode lift for
the full stack; no absolute memory model.

### Highest-impact combos and recommendation order

1. **Exact-token MTP switches first (no quality gate; G0/G1/G1b only).**
   Qwen4: adaptive default + `DARKBLOOM_CBV2_MTP_WIDTH_LEARNING=1` (modeled
   +1.6% solo decode; verify exact width curves). Gemma 4: `DARKBLOOM_CBV2_MTP_EARLY_DRAFTS=1`
   and `DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS=1` stacked with width learning
   (modeled +14% solo decode under assumptions; measure separately). Ensure
   the integrator's `maxAutomaticRectangularTokens` envelope and periodic
   witnesses actually make MTP active.
2. **Chunk geometry next (numeric-class; G2 + mixed-contention gate).**
   Gemma 4 solo stripe raise (`chunk=512` preserved for mixed rows) is the
   cleanest TTFT lever if parity/quality passes; Qwen4 grid 4096/8192 needs a
   prompt-partition numeric proof and cache/checkpoint identity review, and its
   company-invariant default means it is a global tradeoff with mixed ITL.
3. **KV quantization last and for capacity/long context (lossy; SW-29 G2).**
   K8/V8 is the quality-first candidate; K8/V4 and K4/V4 follow only with
   measured quality proof. Expect memory savings, short-context overhead,
   disabled MTP chaining, loss of legacy prefix reuse and 64 MiB segments.
   Do not enable without owner/Captain approval and paired ABBA.

## G0–G4 gates (required before any enable decision)

- **G0 rollback/all-off:** every candidate env key unset or off restores parent
  byte-for-byte; no new branch executes; build/model/mlx-swift/metallib/binary/
  weights hashes and host load recorded. This branch adds no runtime switch;
  rollback of a future deployment is unsetting the already-reviewed env keys
  (`DARKBLOOM_CBV2_MTP_WIDTH_LEARNING`, `DARKBLOOM_CBV2_MTP_EARLY_DRAFTS`,
  `DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS`, `DARKBLOOM_CBV2_KV_QUANTIZATION`,
  grid/stripe/profile settings) and restoring the reviewed serving profile.
  Provider forwarding is separate; an env override may drop reviewed serving
  profiles, so prefer the provider's saved setting where available and record
  the resolved profile.
- **G1 token parity + witness:** plain vs MTP, greedy + fixed-seed sampled,
  B=1-4, delayed arrivals, restored prefixes, chunked continuation, mixed
  prefill+decode, assistant prompt replay, warm-ups, natural and forced draft
  rejection, repeatability; assert exact tokens vs all-off parent for MTP
  depth/switches and witness rounds > 0, accepted tokens, verify-width
  histogram and switch counters. MTP changes must not change emitted tokens.
- **G1b switch witness:** each new switch's witness proves it engaged only in
  its arm; `0/false/no/off` and non-`1` values restore parent behavior.
- **G2 quality (proposed thresholds, owner ratification required):** only for
  numeric-class changes (KV quantization, changed prompt grid/chunk partition).
  Teacher-forced NLL/perplexity (`CBv2TeacherForcedScores`) on >= 32,768 real
  tokens at >= 4 positions per profile with paired bootstrap CI vs native
  parent; top-1 agreement; max/p99 logit error; first greedy divergence and
  seeded sampled divergence; task-level chat/tool-call exactness.
  Proposed thresholds: K8/V8 PPL upper 95% CI <= +0.25%, top-1 >= 99.5%, first
  greedy divergence >= 512 tokens, logit p99 <= 0.05; K8/V4 <= +0.50% / 99.0%
  / >= 256 tokens / 0.10; K4/V4 <= +1.00% / 98.5% / >= 128 / 0.20. Any failed
  gate rejects the arm; these are proposals for Captain/owner ratification,
  not evidence that any profile passed.
- **G3 ABBA performance:** below.
- **G4 contention/capacity/memory:** mixed arrivals beside decoding streams,
  B=1-4, 32K/128K contexts if memory allows, peak GPU memory during the cell,
  `bytesInUse` plus peak measurement, max concurrent sequences at the same KV
  grant, page reuse after cancellation, and both unquantized 512 MiB vs packed
  64 MiB segment behavior. `bytesInUse` is not a peak device-memory proof.

## ABBA benchmark plan

Run only on the assigned M5 single-GPU lane after building under
`MLX_ENABLE_TF32=0 taskpolicy -b nice -n 19 ... -j 4`; record pins and host
load; never touch oMLX or a running provider. Each arm runs two counterbalanced
blocks against `prod_default` A: block 1 `A B B A`, block 2 `B A A B` (8
measurements per arm, 4 per role), with warm-ups before timing. Randomize arm
order across blocks when multiple arms share a host session. `plan` emits the
exact per-arm schedule and env/config in JSON.

Arms emitted per profile (Qwen4 shown; Gemma 4 substitutes its chunk/MTP
labels): `prod_default` (native, baseline chunk, adaptive default switches
off), `parent_all_off` (MTP off), `mtp_best` (fixed-k2 or best exact switch),
`chunk_best` (grid/stripe 8192 or 4096), `quant_k8v8`, `quant_k8v4`,
`quant_balanced`, `mtp_chunk_no_quant`, `robust_best`, and
`robust_best_with_quality_first_quant` (K8/V8).

Example env for Qwen4 `robust_best`:
`MLX_ENABLE_TF32=0 DARKBLOOM_CBV2_KV_QUANTIZATION=native DARKBLOOM_QWEN_MTP_MAX_DRAFT=3 DARKBLOOM_CBV2_MTP_WIDTH_LEARNING=1`
with `--prefill-chunk 8192 --solo-stripe 8192` (keep company-invariant grid
resolved in the provider; confirm the provider profile's grid before comparing).
Gemma 4 `mtp_best` example:
`MLX_ENABLE_TF32=0 DARKBLOOM_CBV2_KV_QUANTIZATION=native DARKBLOOM_CBV2_MTP_EARLY_DRAFTS=1 DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS=1`
with `--prefill-chunk 512` and `--mtp-depth 2`.

Runner gap (honest): `BenchCBv2` accepts `--prefill-chunk`, `--solo-stripe`,
`--mtp-depth` (fixed), `--output-parity fast|byte-exact`, `--prompt-file`,
`--receipt`, and `--profile`; it does **not** currently expose adaptive depth,
live KV quantization, or a CLI flag for the SW-23/SW-27 env switches (env can
be set for switch-reading code, but quantization is not wired into its paged
pool and adaptive needs the provider/engine config). Fixed-depth native arms
can run in `BenchCBv2+env`; adaptive/quant/switch arms need the provider
serving harness or a follow-up bench option. No GPU run was performed for any
arm.

Cells:

- TTFT/prefill: prompts 2048, 8192, 32768; output 64; B=1; solo stripe and
  mixed cells separated.
- Decode: prompts 2048 and 32768; output >= 512 tokens; B=1,2,4; greedy and
  seeded sampled; report MTP rounds, accepted tokens, committed goodput and
  verify width histogram.
- Mixed contention: 1 and 3 decoding streams beside 320-token, 2K and 32K
  arrivals; decode speed during overlap, worst token gap, new-request TTFT,
  OpenRouter-style e2e tok/s = output tokens / (last token time - request
  time), and aggregate output/s.
- Capacity/long context: 32K and 128K if memory allows; peak memory, KV grant,
  max concurrent sequences at the same grant, delayed arrivals, restored-prefix
  hits; compare native vs packed at identical token/service gates.

Provenance per run: build/model/mlx-swift revisions, metallib/binary/weights
SHA-256, chip/macOS/host load/thermal/GPU-lock owner, prompt SHA-256 and seeds,
env snapshot and engine config, raw receipts without overwrite. Analysis:
paired log-ratios B/A within each block, median and bootstrap 95% CI per cell.
Keep an arm only if G0-G2/G4 pass, the lower 95% CI bound of target-cell speedup
> 1.01, no cell regresses beyond the A/A noise floor (2% guard), and peak
memory stays in budget. Any token/rollback mismatch stops the arm before
timing; quality failure rejects lossy/changed-grid arms; A/A CV > 2% invalidates
the block and is re-run, never cherry-picked. If witness counters are zero, the
arm is invalid, not neutral. No arm is enabled by this change.

Dispatch sites to trace (from the generated plan): prefill chunk grid, solo
stripe, mixed-step budget, company partition, demanded checkpoints; decode
B=1-4, MTP draft/verify L=1...k, B>1 cohorts, delayed arrivals, restored
prefixes; mixed prefill+decode and chunked continuation; prefix/checkpoint
capture/restore; assistant prompt replay; warm-ups; KV packed attention, Qwen4
selected gather, mixed attention, native recent-band retirement, quantized
ordinary decode chaining disabled during retirement, and Qwen4 512 MiB segment
eligibility only on unquantized pools.

## Verification and unrun list

Run locally on this branch (static/offline only; $0):

- `python3 scripts/mtp_kv_chunk_search.py self-test` — pass.
- `python3 -m unittest -v scripts/test_mtp_kv_chunk_search.py` — 21 tests pass.
- `python3 -m py_compile scripts/mtp_kv_chunk_search.py scripts/test_mtp_kv_chunk_search.py` — pass.
- `python3 scripts/mtp_kv_chunk_search.py search/plan` — generated the tables above; `calibrate --receipts benchmarks/qwen36-a3b` parsed historical receipts locally (no claim about current base).
- `bash scripts/check-unit-test-files.sh .` — pass (no Swift unit files touched).
- `python3 scripts/check_forkdiff.py` — only the two pre-existing base `#610` uncovered changelogs (`changelog.d/qwen4-long-context-scaling.md`, `changelog.d/qwen4-ms-cache-hits.md`) remain; new files covered by explicit globs.
- `git diff --check` and `xcrun`/Swift gates not applicable (no Swift changes).

UNRUN: full Swift build/tests, any GPU/M5 correctness or ABBA run, quality
(NLL/PPL/logit/divergence) proof for any KV profile or chunk grid, provider
forwarding/config resolution, M5 single-GPU lane receipts, and production
measurement. No measured speed or quality claim is made for the current base.
