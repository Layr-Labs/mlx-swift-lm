# Gemma 4 certified LM head

`Gemma4CertifiedHead` uses the existing CBv2 certified-token seam
(`Libraries/MLXLMCommon/ContinuousBatchingV2/CBv2CertifiedTokens.swift`) for
the tied 8-bit LM head of Gemma 4 (`gemma4_text` / `gemma4`). On an eligible
CBv2 decode step it bounds every vocabulary row through a compact 6-bit proxy
of the embedding, computes exact logits for the proven candidate rows with the
model's own packed 8-bit weight, and certifies the single-row greedy token
against the full projection. It is **not** an approximate sampler: the token and
non-finite flag are proven equal to the full projection, or the step falls back
to the unchanged full projection.

**Default: off.** `DARKBLOOM_GEMMA4_CERTIFIED_HEAD` unset or false is the parent
path byte-for-byte: no head is built, no proxy is allocated, no work is done on
a request and no offer is taken.

## Switches and rollback

| switch | default | meaning | accepts |
|---|---|---|---|
| `DARKBLOOM_GEMMA4_CERTIFIED_HEAD` | off | `1` opts Gemma 4 into the certified seam (`cbv2SupportsCertifiedTokens`, lazy head build/warm at engine construction, certified decode steps) | `1`/`true`/`yes`/`on` (trimmed, case-insensitive); any other value, including unset, `0`, `false`, `off`, `no`, is off (`Gemma4CertifiedHeadGate.parse`) |
| `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_FORCE_FALLBACK` | off | test/benchmark switch: with the gate on, every offer is declined before the head runs, no head is built or warmed, and the full projection runs with the offer counted as a fallback | same truthy words; test-only |
| `DARKBLOOM_CERTIFIED_TOKENS` | on | existing seam-wide switch: `0` disables `CBv2CertifiedTokenRequest` for every model | existing semantics |

Both Gemma 4 switches are read once per process at first use (`static let` in
`Gemma4CertifiedHeadGate`); set them before the first model load in the serving
process. Internal tests can override them per task through the `@TaskLocal`
`enabledOverride` / `forceFallbackOverride`. Because the engine loop runs on
its own dispatch queue, the equivalence harness installs those overrides inside
the forward callback on that queue.

**Exact rollback** is unset or `0`: `Gemma4TextModel.applyLMHead` returns before
reading `CBv2CertifiedTokenRequest` or touching the head, and
`cbv2SupportsCertifiedTokens` is false so `EngineV2` never calls
`cbv2WarmCertifiedTokens()` and never offers a step. The parent projection and
softcap then run unchanged, with no head/proxy allocation and no kernel work.
The forced-fallback switch is not a production rollback switch: it still
claims seam support and counts offers/fallbacks. Certification changes no cache
or checkpoint state; tokens and flags are identical either way.

## Eligibility and fallback conditions

Certification requires all of the following; otherwise the full projection
runs unchanged:

- the feature gate is on and forced fallback is off;
- the model has no tensor-parallel head, no untied `lm_head`, and
  `tieWordEmbeddings == true`;
- `model.embedTokens` is exactly a `QuantizedEmbedding` with affine 8-bit
  quantization, group size 64, no global scale, packed `uint32` weight,
  bf16 scales and biases, `vocabSize % 8 == 0`, hidden width divisible by 256,
  and weight/scales/biases leading dimensions matching `config.vocabSize`
  (`Gemma4TextModel.certifiedHeadSupportsEmbedding` and
  `Gemma4CertifiedHead.init`). **The production catalog
  `gemma-4-26b-qat-4bit` checkpoint has an affine 4-bit group-64 tied
  embedding and is not eligible in v1:** gate on reports
  `cbv2SupportsCertifiedTokens == false`, builds no head, takes no offers and
  runs the parent full projection unchanged (token-identical). A 4-bit head
  would need a proxy below 4 bits to save bandwidth, and those residual bounds
  are too loose for the Cauchy-Schwarz candidate proof; 4-bit support is
  future work. Only an 8-bit checkpoint (for example
  `gemma-4-26b-8bit`) is certifiable;
- `finalLogitSoftcapping` is finite and greater than zero (the head rejects
  non-positive softcap);
- the step is a CBv2 decode-shaped bf16 hidden `[rows, 1, hiddenSize]` with
  **`rows == 1`** (`Gemma4CertifiedHeadGate.maxRows = 1`), the offer's row
  count and vocabulary match, and `Gemma4BatchDecodeProjection.active` is
  false (`Gemma4CertifiedHeadGate.supportsGeometry`);
- the step is entirely in the decode phase (`request.decodePhase`): the engine
  only offers when every row of the step feeds a generated token, so a
  one-token prompt or a one-token final prompt chunk (decode-shaped but still
  prefill phase) never receives an offer; this is enforced at the offer source
  (`EngineLoopV2.certifiedTokenRequest`, `CBv2CertifiedTokens`,
  `DefaultSamplerV2.planCertifiedTokens`) and re-checked in
  `Gemma4TextModel.certifiedLogits`. One engine nuance: after a decode-shaped
  prefill step `EngineV2` may optimistically launch one chained-decode
  successor before finalizing; that successor is pure decode and is discarded
  when the request reaches `maxTokens`. With `maxTokens: 1` it can create one
  decode-phase offer (and certified step) whose token is never emitted, while
  the prefill-shaped step itself is never offered;
- the offer is a single-row greedy offer (`greedy == [true]`); temperature-only
  rows and multi-row offers return an uncertified selection;
- the head built successfully and warmed; a build failure is cached and every
  later step falls back.

The sampler seam decides whether an offer exists at all:
`DefaultSamplerV2.planCertifiedTokens` offers only when
`LogitsPipelineV2.appliesOnlyTemperature` is true and `masksLogits` is false.
Top-k (on a sampled row), top-p, min-p, logit bias,
repetition/frequency/presence penalties, logprobs, token constraints and
reasoning budgets therefore never reach the model; they keep plain sampling
and count zero offers. Prefill-phase steps (including one-token prompts and
one-token final prompt chunks), vision prefill, MTP verify/draft,
`forwardForMTP` and the assistant drafter are never bound to an offer and stay
on the full projection. Hidden rows that are non-finite, larger than `1e30` in
magnitude, or whose margin cannot be proven return an uncertified selection so
the parent projection runs.

The engine's existing seam guards also apply: `CBv2CertifiedTokenRequest.enabled`
must be true, no logit diagnostic or other logit reader may need the step's
logits, and the sampler must be `CBv2DefaultSampler`. `EngineV2.certifiedTokenSteps`
and `EngineV2.certifiedTokenRows` count fulfilled steps and rows. The model
keeps internal `offers` / `certified` / `fallbacks` counters and a head build
count for tests, and `Gemma4CertifiedHead.statistics` records `selects`,
`certified`, `fallbacks` and `lastCandidates`.

## Certification math

The 26B-A4B 8-bit checkpoint has a tied `262,144 x 2,816` embedding: the packed
8-bit weight is 738 MB plus bf16 scales/biases per 64-wide group, about 784 MB
read on every full projection. The certified head keeps no dense bf16 copy of
that weight; on a certified step it reads the proxy plus only the candidate
rows.

1. **Proxy and residual bounds.** At head construction
   (`cbv2WarmCertifiedTokens`, once per model at engine construction, never on
   a request) the packed embedding is dequantized in 4,096-row chunks and each
   chunk is re-quantized to a 6-bit affine group-64 proxy (`MLX.quantized`,
   `Gemma4CertifiedHead.proxyBits = 6`), packed codes plus bf16 scales/biases
   (about 600 MB for the 26B head: 554 MB codes + 46 MB scales/biases,
   replacing a 1.47 GB bf16 copy). The per-chunk proxy arrays are concatenated
   while the chunks are still referenced, so the warm/init transient peak is
   about 2x the proxy (~1.2 GB for 26B) plus one 4,096-row fp32 dequant chunk
   (~46 MB); the chunks are released after init. Six bits is the smallest MLX precision whose
   per-row residual bound keeps the proven candidate set small; 4-bit residuals
   are too large for a Cauchy-Schwarz row bound to prune the vocabulary.
   For every vocabulary row `j`, per-row bounds are computed on the host from
   the dequantized full row `w_j` and proxy row `p_j`:
   `coef_j = ||w_j - p_j|| + 1e-3 ||w_j|| + 1e-3 ||p_j||` and `norm_j = ||w_j||`
   (each rounded up with a `1.001`/`1e-6` safety margin and `nextUp`).
   `coef` and `norm` are `[N]` float32 (about 2 MB).
2. **Softcap envelope.** The final-logit transform `tanh(x / cap) * cap` is
   tabulated over all 65,536 bf16 bit patterns through the public
   `Inkling2CertifiedHead.Envelope` (reused without editing Inkling2), giving a
   table and monotone lower/upper envelopes. A bf16-interval on the pre-softcap
   product therefore maps to an interval on the full logits even where the GPU
   transform is not monotone between adjacent bf16 values.
3. **Stage 1 — proxy logits and full-logit bounds.** For the single decode row
   `hidden [1, K]` bf16, an overflow-safe upper norm `||h||` (`+inf` for
   non-finite elements or magnitudes above `1e30`) is read to the host; a
   non-finite norm declines the offer. The 6-bit proxy projection gives
   `a_j` (`quantizedMM` on the proxy). The engine's pre-softcap product
   `A_engine_j` is bounded by
   `|A_engine_j - a_j| <= (coef_j * ||h|| * 1.004 + 0.008 * |a_j| / (1 - 0.004)) * 1.001 + 1e-6`.
   Endpoints `a_j +/- radius` are widened by one extra bf16 ulp
   (`pad = max(|rMin|, |rMax|) * 0.008 + 1e-6`), cast to bf16 and mapped
   through the envelope (`lowerEnvelope[bits(rMin)]`, `upperEnvelope[bits(rMax)]`)
   to full-logit bounds `L_j <= F_j <= U_j`.
4. **Candidates.** Both bound vectors are read to the host in one sync (the
   full selection has three host readbacks: hidden norm, both bound vectors,
   and the candidate logits); every
   row `j` with `U_j >= max_k L_k` is a candidate (rows below that proven lower
   bound cannot be the maximum), and `excludedMax` is the largest upper bound
   of the remaining rows. The candidate list is capped at `candidateCapacity`
   (default 65,536); exceeding the cap returns an uncertified selection rather
   than truncating the proof. Candidates are padded to a multiple of 8 rows
   with a repeated index for the exact-stage kernel template.
5. **Stage 2 — exact candidate logits.** The original packed 8-bit
   weight/scales/biases rows of the candidates are gathered (`take`) and run
   through `quantizedMM` with the same `M = 1`, bf16 activation, affine 8-bit
   group-64, output-row multiple-of-8 layout as the full head's
   `affine_qmv_fast` kernel, giving candidate logits `exactBf`. Each candidate
   logit is mapped through the exact softcap table to `exactLogit`.
6. **Certification decision (host).** The winner is the highest `exactLogit`
   (ties resolve to the lower vocabulary index). Every value and bound must be
   finite; containment checks the exacted candidates only: each candidate's
   exact logit must lie inside its stage-1 interval within a small tolerance
   (`1e-4 + 0.002 * max(|v|, 1)`); excluded rows are covered solely by their
   envelope upper bounds `U_j < max_k L_k` and are never re-exacted. The winner must
   beat the best competitor (`max(excludedMax, max_{j != win}(val_j + 1e-4 * norm_j * ||h|| + 1e-5))`)
   by more than `1e-4 * norm_win * ||h|| + 1e-5 + 0.001 * max(|best|, 1) + 1e-4`.
   Any failure (tie, margin, containment, non-finite) returns
   `Selection(certified: false)` and the caller runs the full projection
   unchanged. A certified selection returns the winning token, a zero
   non-finite flag, and `candidateCounts = [rows exacted, 0]`.

The model hook is `Gemma4TextModel.certifiedLogits(_:)`, called as the first
statement of `applyLMHead`: it validates the offer and geometry, calls
`head.select(hidden[0..., 0, 0...], greedy:temperature:noise:)`, checks
`selection.certified`, fulfills the request and returns placeholder zeros
`[rows, 1, 1]`; otherwise it returns nil so the parent projection plus softcap
run unchanged. `Gemma4Model` (the text `gemma4` factory wrapper) forwards the
certified-token protocol to its `languageModel`, and the VLM wrapper delegates
its forward to the same `Gemma4TextModel.applyLMHead`.

## Limitations

- **Single-row greedy only (v1).** `rows == 1` and `greedy == [true]` are
  certified. Temperature-only rows and multi-row batches return an uncertified
  selection and run the full projection; they stay token-exact but get no
  bandwidth reduction. A race score-bound design exists in Inkling2 and is
  future work for this head.
- **8-bit affine group-64 tied embedding with softcap > 0.** Untied `lm_head`,
  tensor-parallel heads, plain bf16 embeddings, other group sizes,
  non-multiple-of-256 hidden widths and non-positive softcap stay on the full
  projection. **The production `gemma-4-26b-qat-4bit` checkpoint (4-bit
  group-64 embedding) is unsupported and stays on the full projection**; gate
  on is an exact no-op there and the real-model tests/benchmark explicitly
  assert/report that instead of requiring certification.
- **CBv2 decode only.** Prefill, chunked prefill, vision/multimodal prefill,
  MTP verification windows, `forwardForMTP`, the assistant drafter head and
  legacy generation still read the full head. Steps that need the full logits
  for MTP history or a diagnostic decline the offer in the engine seam.
- **Exactness depends on the running MLX kernel arithmetic and softcap.**
  The exact stage uses the same `quantizedMM` affine 8-bit layout and a strict
  margin rather than assuming bit equality across kernels; the host
  containment check catches an envelope/arithmetic mismatch and falls back.
  The softcap envelope is built from the raw `tanh(x/cap)*cap` body, not the
  compiled wrapper, so a future MLX compiled-softcap difference must be
  re-checked by the GPU equivalence tests on the built revision. Unknown
  geometry or a failed self-check falls back.
- **Bandwidth is not free.** The 6-bit proxy is read per certified step (about
  600 MB for the 26B head vs 784 MB for the 8-bit head) plus the gathered
  candidate rows (`take` copies about 3 KB per candidate, read again by the
  exact projection) plus three host readbacks. If the margin or candidate cap
  declines, the step runs the proxy plus the full projection, so repeated
  uncertain steps can be slower than the parent. Candidate counts and fallback
  counters are the telemetry to watch. No speedup is claimed here; measure on
  the target hardware before citing one.

## Measurement status

- **M5 Ultra debug receipts at `15bfec0b` (LAB, not shipping TPS):** on
  M5 Ultra with `gemma-4-26b-8bit`, an idle oMLX resident and a debug test
  build, the certified cell took 62 certified steps of 64 greedy tokens
  (128 offers across greedy+sampled, 66 fallbacks including sampled rows) with
  the exact same greedy and fixed-seed sampled token hashes as baseline and
  force fallback. The same debug run showed 4.42 vs 19.27 greedy decode TPS and
  13.13 vs 13.53 sampled TPS. That debug slowdown is **not** a shipping
  performance conclusion (debug Swift host loops in `select` scan the
  262,144-row vocab; the benchmark requires a release build and a clean ABBA
  run on an idle M5). The production catalog `gemma-4-26b-qat-4bit` receipt
  on M5 reports `embedding_bits: 4`, `certified_support: false`, zero offers
  and zero certified steps, with token hashes identical to baseline (gate on
  is a no-op).
- **M5 Ultra release receipts at `c8e7bc99`: certified path is slower than
  the full projection; do not ship / keep the switch OFF.** Measured with
  release-built MLXLLM/MLXLMCommon at `c8e7bc99` on M5 Ultra (`gemma-4-26b-8bit`,
  fresh process per cell, 64 greedy + 64 sampled steps, 64-token prompt,
  mirrored ABBA order baseline, certified, fallback, fallback, certified,
  baseline, load average ~1-2): greedy decode TPS baseline `59.42` / `63.36`,
  certified `53.44` / `53.25`, force fallback `70.85` / `70.43`; sampled decode
  TPS `69.98-71.10` in every cell. All six cells produced identical greedy
  (`2042380a...`) and sampled (`116a5c13...`) token hashes. The certified cell
  took 62 certified steps of 64 (offers 128 = 64 greedy + 64 sampled; fallbacks
  66 = 64 sampled rows + 2 greedy), and stayed slower than both baseline and
  force fallback: the extra host readbacks/scan in `select` serialize each
  decode step and cost more than the ~184 MB of head bytes saved. The qat-4bit
  release cell also passed with `head_geometry_supported=false`,
  `certified_support=false`, zero offers/steps and baseline-identical hashes.
  The debug 4.42 vs 19.27 TPS was therefore a debug artifact in magnitude, but
  release direction is still negative. Keep `DARKBLOOM_GEMMA4_CERTIFIED_HEAD`
  default OFF; the release ABBA harness (`benchmarks/gemma4-certified-lm-head.sh`)
  remains the measurement entry point for future tuning and rejects a 4-bit
  checkpoint with a clear error. No TPS gain is claimed.
- **M3 Ultra Python-MLX prototype (lab-labelled, not the compiled Swift path):**
  on an M3 Ultra with `mlx 0.32.0.dev`, synthetic `N=262144, K=2816` affine
  8-bit group-64 weights, one bf16 hidden row: full 8-bit head product
  `1.39 ms`, 6-bit proxy product `1.25 ms` (about 10% faster for the stage-1
  read; bytes read fall 784 MB -> 600 MB, but the 6-bit qmv kernel is less
  bandwidth-efficient than the 8-bit fast path on this chip). Proven
  candidate counts were 2,400-6,900 rows (cap 65,536), exact-stage candidate
  bits were equal to the full projection, and 2 of 3 random hidden rows
  certified (the third fell back on the margin). On an M3 Ultra the total head
  win is therefore small (~0.1 ms out of a ~12 ms decode step), so the switch
  should stay off until the ABBA harness measures a net win on M5 Ultra;
  fallback steps pay the proxy read plus the full product.

## Equivalence tests

- `Gemma4CertifiedHeadEquivalenceTests` (always-run tiny Gemma 4 fixture:
  hidden 256, vocab 512, tied bf16 embedding quantized to affine 8-bit group 64):
  - `testGateOffNeverBuildsHeadOrFulfillsRequestAndReturnsUnchangedFullProjection`
    — gate off builds no head, fulfills no offer, returns bit-identical full
    logits, zero counters.
  - `testGemma4ModelConformanceTracksGateGeometryWarmAndForceFallback` — the
    real model and CBv2 adapter conformance, switch keys, lazy warm (once),
    force-fallback builds nothing, untied head rejected.
  - `testTiny4BitGroup64TiedHeadIsUnsupportedAndGateOnStaysOnParentPath` — the
    tiny affine 4-bit group-64 fixture (the qat-4bit geometry) reports
    unsupported with gate on, builds no head, takes zero seam offers and
    returns parent-identical tokens; a seam that forcibly claims support gets
    counted fallbacks, zero certified steps and no head build.
  - `testDirectHeadGreedyRowsOneThroughFourEqualFullProjection` — rows 1...4
    greedy: row 1 certifies with exact token/flags; rows 2...4 decline the
    offer and return bit-identical full logits.
  - `testDirectHeadTemperatureOnlyRowsOneThroughFourEqualFullProjectionFixedSeeds`
    — T=0.7/1.0 fixed-seed rows 1...4 either equal the sampler race or fall
    back to bit-identical full logits; v1 falls back.
  - `testDirectHeadMixedGreedyAndSampledRowsEqualFullProjection` — mixed rows
    fall back or match the sampler draw.
  - `testDirectHeadNaNAndHugeHiddenFallBackSafelyOrMatchFullProjection` — NaN
    and `+/-1e30` hidden rows fall back to unchanged logits; a finite `1e20`
    row either certifies with exact token/flags or falls back unchanged.
  - `testEngineCertifiedPathMatchesParentForRowsOneThroughFourGreedyAndSampled`
    — `EngineV2` + `CBv2DefaultSampler` streams equal the gate-off parent for
    several prompts, rows 1...4, T=0.7/1.0 fixed seeds and mixed batches;
    single-row greedy asserts `certifiedTokenSteps > 0`, the certified counter
    > 0 and decode-phase single-row offers; rows 2...4 assert the batch has
    multi-row offers, every multi-row offer is a counted fallback,
    `certifiedRows == certifiedSteps` (multi-row steps never certify), and a
    solo greedy step left by concurrent admission/finish may certify one row;
    temperature rows assert zero certified steps and `offers == fallbacks > 0`
    with single-row decode offers.
  - `testEngineTopKTopPPenaltiesBiasAndLogprobsBlockOffersAndEqualPlainSampling`
    — sampled top-k/top-p/min-p, repetition/frequency/presence penalties, logit
    bias and logprobs, plus greedy bias/penalties/logprobs: `offers == 0`, zero
    certified steps, outputs equal plain sampling.
  - `testEngineForceFallbackCountsEveryOfferAndMatchesParentTokens` — forced
    fallback: zero certified steps, no head build, `offers == fallbacks`,
    token-identical streams.
  - `testEngineUnsupportedHeadGeometryFallsBackWithIdenticalTokens` — untied
    head claiming the seam falls back with token-identical streams.
  - `testPrefillPhaseOneTokenPromptAndFinalChunkNeverOfferCertification` — a
    prefill-phase request is declined directly; a 1-token prompt and a 1-token
    final prompt chunk (17-token prompt with 16-token prefill chunk) with
    `maxTokens: 1` record only decode-phase single-row offers (the prefill
    step itself never offers), at most one offer from EngineV2's optimistic
    discarded chained-decode successor, `certifiedRows == certifiedSteps` and
    parent-identical tokens.
- `Gemma4CertifiedHeadFallbackTests`: gate parsing, default-off parent bits,
  forced-fallback logits bits, geometry predicates, adversarial hidden rows and
  the v1 single-row greedy selection.
- `Gemma4CertifiedHeadRealModelTests` (opt-in): set
  `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL=/path/to/gemma-4-26b-a4b-it-8bit` and
  `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`. On an 8-bit checkpoint it runs
  multi-prompt greedy and fixed-seed temperature-only equivalence against the
  parent path and asserts certified steps; on an unsupported geometry (the
  production qat-4bit checkpoint) the same test asserts unsupported
  conformance, zero offers, zero head builds, zero certified steps and
  parent-identical tokens, and the receipt records
  `head_geometry_supported: false`. The benchmark script exits with a clear
  error instead of writing a report for a 4-bit checkpoint. It skips cleanly
  when either variable is absent.

Commands for the tiny suite (one suite at a time, from the package root):

```sh
MLX_ENABLE_TF32=0 swift test --build-system native --jobs 4 --disable-automatic-resolution \
  --filter 'Gemma4CertifiedHeadEquivalenceTests'
MLX_ENABLE_TF32=0 swift test --build-system native --jobs 4 --disable-automatic-resolution \
  --filter 'Gemma4CertifiedHeadFallbackTests'
```

## Benchmark protocol

`benchmarks/gemma4-certified-lm-head.sh` measures single-stream decode TPS,
peak MLX memory and certified telemetry for three cells on the same host,
weights, prompt and build:

- **baseline**: `DARKBLOOM_GEMMA4_CERTIFIED_HEAD=0`
- **certified**: `DARKBLOOM_GEMMA4_CERTIFIED_HEAD=1`
- **fallback**: `DARKBLOOM_GEMMA4_CERTIFIED_HEAD=1` and
  `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_FORCE_FALLBACK=1`

The checkpoint must have a certifiable affine 8-bit group-64 tied embedding
(for example `gemma-4-26b-8bit`). For an unsupported geometry such as the
production `gemma-4-26b-qat-4bit` (4-bit group-64 embedding), the gate-on
cells still emit receipts with `head_geometry_supported: false`,
`certified_support: false` and zero offers/certified steps, and the script
exits with a clear error without writing a report; it never treats a 4-bit
checkpoint as certifiable.

Each cell runs in a fresh release test process with
`DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`, so the process-once switches are read
cleanly. Cells run in a mirrored ABBA order (`baseline, certified, fallback,
fallback, certified, baseline`) per repetition. The script reads the local
model directory from `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL`, never starts a
provider or network server, refuses to run while a `darkbloom`/`omlx` provider
process is visible (unless `DARKBLOOM_BENCH_ALLOW_BUSY=1`), hashes the local
config and safetensors manifest, and records:

- host chip, GPU cores, RAM, OS, Swift version, git revision and load average;
- model path and weights manifest SHA-256;
- greedy and fixed-seed sampled generated tokens and hashes per cell — the
  script **fails** if any two cells differ token-for-token;
- decode TPS (`(tokens - 1) / (last token time - first token time)`), sampled
  decode TPS, MLX peak/active memory and GPU peak memory (reset immediately
  before engine creation so the window covers engine/head/KV allocations, plus
  the separately reported loaded-model baseline);
- `certifiedTokenSteps` / `certifiedTokenRows` from `EngineV2`, the model's
  offers/certified/fallbacks counters, and a non-timed probe's
  `candidateRows` telemetry (exacted candidate rows per certified step and
  their sum).

```sh
DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL=/path/to/gemma-4-26b-a4b-it-8bit \
  benchmarks/gemma4-certified-lm-head.sh --steps 128 --prompt-tokens 64 --repeats 2
```

### M5 measurement plan

The 26B-8-bit checkpoint is about 15 GB; measure on an idle M5 Ultra with the
exact weights and an exclusive GPU lane, never on a machine serving a live
provider. Run from a release build on the reviewed head SHA, with the model
directory on local SSD, and keep the script's report under
`benchmarks/reports/`. Run at least two mirrored ABBA repetitions after a
warm-up pass and report medians per mode plus the equality verdict, candidate
counts and fallback counts. **Only M5 hardware may be labelled M5.** Any run on
this development M3 Ultra must be labelled M3 Ultra in the report and must not
be cited as an M5 number; M5 numbers come from the assigned M5 Ultra
ship/qualifier machine. Until that run is recorded, no TPS gain is claimed.
