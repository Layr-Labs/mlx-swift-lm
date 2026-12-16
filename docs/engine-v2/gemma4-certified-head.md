# Gemma 4 certified LM head

`Gemma4CertifiedHead` uses the existing CBv2 certified-token seam
(`Libraries/MLXLMCommon/ContinuousBatchingV2/CBv2CertifiedTokens.swift`) for
the tied 8-bit LM head of Gemma 4 (`gemma4_text`, and the `gemma4` /
`gemma4_unified` configs loaded through MLXLLM's `Gemma4Model`). On an eligible
CBv2 decode step it bounds every vocabulary row through a compact 6-bit proxy
of the embedding, computes exact logits for the proven candidate rows with the
model's own packed 8-bit weight, and certifies the greedy token or the
temperature-only race draw against the full projection. It is **not** an
approximate sampler: the token and non-finite flag are proven equal to the full
projection's sampler draw, or the step falls back to the unchanged full
projection.

**Default: off.** `DARKBLOOM_GEMMA4_CERTIFIED_HEAD` unset or false is the parent
path byte-for-byte: no head is built, no proxy is allocated, no work is done on
a request and no offer is taken. v2 adds two **default-off** sub-switches for
multi-row decode steps and temperature-only sampled rows; with both off (and
the parent gate on) only single-row greedy offers can certify, using the
tightened v2 proof path below. With `_TEMPERATURE=1` alone, single-row sampled
offers can certify; with `_MULTI_ROW=1` alone, multi-row greedy offers can
certify.

## Switches and rollback

| switch | default | meaning | accepts |
|---|---|---|---|
| `DARKBLOOM_GEMMA4_CERTIFIED_HEAD` | off | `1` opts Gemma 4 into the certified seam (`cbv2SupportsCertifiedTokens`, lazy head build/warm at engine construction, certified decode steps) | `1`/`true`/`yes`/`on` (trimmed, case-insensitive); any other value, including unset, `0`, `false`, `off`, `no`, is off (`Gemma4CertifiedHeadGate.parse`) |
| `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MULTI_ROW` | off | with the parent gate on, permits rows `2...min(8, device safe row limit)` (row limit capped at 7 on aligned vocabularies 2048...8192); without it `rows > 1` offers decline, while `rows == 1` offers (greedy, or sampled with `_TEMPERATURE=1`) can still certify | same truthy words |
| `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_TEMPERATURE` | off | with the parent gate on, permits temperature-only sampled rows (`greedy == false`), including mixed batches (rows > 1 also require `_MULTI_ROW=1`), through the exact score-bound race proof using the sampler's own temperature divisor and noise tensor; without it sampled rows decline the offer | same truthy words |
| `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_FORCE_FALLBACK` | off | test/benchmark switch: with the gate on, every offer is declined before the head runs, no head is built or warmed, and the full projection runs with the offer counted as a fallback | same truthy words; test-only |
| `DARKBLOOM_CERTIFIED_TOKENS` | on | existing seam-wide switch: `0` disables `CBv2CertifiedTokenRequest` for every model | existing semantics |

All Gemma 4 switches are read once per process at first use (`static let` in
`Gemma4CertifiedHeadGate`); set them before the first model load in the
serving process. Internal tests can override them per task through the
`@TaskLocal` `enabledOverride` / `forceFallbackOverride` /
`multiRowOverride` / `temperatureOverride`. Because the engine loop runs on its
own dispatch queue, the equivalence harness installs those overrides inside the
forward callback on that queue.

**Exact rollback** is unset or `0`: `Gemma4TextModel.applyLMHead` returns before
reading `CBv2CertifiedTokenRequest` or touching the head, and
`cbv2SupportsCertifiedTokens` is false so `EngineV2` never calls
`cbv2WarmCertifiedTokens()` and never offers a step. The parent projection and
softcap then run unchanged, with no head/proxy allocation and no kernel work.
With the parent gate on but **both** `_MULTI_ROW` and `_TEMPERATURE` unset or
`0`, only single-row greedy offers certify: rows > 1 and sampled offers decline
before the head runs and return the unchanged full projection. Accepted
single-row greedy offers still use the tightened v2 proof path (compiled
softcap closure, finite `rMin/rMax` checks, packed readbacks, strict `1e-6`
proof-backed comparison, exact-stage route guard/+8 pad), not the `90cc6e3f` v1
arithmetic. With only `_TEMPERATURE=1` a `rows == 1` sampled offer certifies;
with only `_MULTI_ROW=1` multi-row greedy offers certify. The forced-fallback
switch is not a production rollback switch: it still claims seam support and
counts offers/fallbacks.
Certification changes no cache or checkpoint state; tokens and flags are
identical either way.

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
  `Gemma4CertifiedHead.init`);
- `finalLogitSoftcapping` is finite and greater than zero (the head rejects
  non-positive softcap);
- the step is a CBv2 decode-shaped bf16 hidden `[rows, 1, hiddenSize]` with
  `1 <= rows <= rowLimit`, where `rowLimit = maxRows` when `maxRows == 1`
  (`supportsGeometry` skips the GPU geometry query while `_MULTI_ROW` is off)
  and `rowLimit = min(Gemma4CertifiedHeadGate.maxRows,
  Gemma4CertifiedHead.safeBatchRows(columns: hiddenSize, vocabulary: vocab))`
  when `_MULTI_ROW=1`. `maxRows` is 1 unless `_MULTI_ROW=1`, in which case it
  is at most `Gemma4CertifiedHead.maximumBatchRows = 8`. `safeBatchRows`
  mirrors MLX's `get_qmv_batch_limit` for this geometry and chip class (using
  `MLX_METAL_GPU_ARCH` when set, otherwise `GPU.deviceInfo().architecture`),
  returns 1 on an unknown/unparseable chip or when the default device is not
  the GPU, and caps the result at `min(maximumBatchRows, limit - 1)` and then
  at 7 when `allowed >= 8`, `columns % 64 == 0`, `vocabulary % 64 == 0` and
  `2048 <= vocabulary <= 8192`. At `M == 8`, an aligned output width of
  2048...8192 rows is eligible for MLX's NAX split-K quantized matmul route, so
  the cap keeps the exact stage on the full head's vector-kernel path.
  `qmvVectorLimit` honors `MLX_METAL_GPU_ARCH` like MLX's device selector.
  The offer's hidden shape, dtype, row count, vocabulary and hidden width must
  match (`Gemma4CertifiedHeadGate.supportsGeometry`), and
  `Gemma4BatchDecodeProjection.active` must be false
  (`Gemma4TextModel.certifiedLogits`);
- the step is entirely in the decode phase (`request.decodePhase`): the engine
  only offers when every row of the step feeds a generated token, so a
  one-token prompt or a one-token final prompt chunk (decode-shaped but still
  prefill phase) never receives an offer; this is enforced at the offer source
  (`EngineLoopV2.certifiedTokenRequest`, `CBv2CertifiedTokens`,
  `DefaultSamplerV2.planCertifiedTokens`) and re-checked in
  `Gemma4TextModel.certifiedLogits`;
- every row is either greedy (`greedy[r] == true`) or temperature-only
  (`greedy[r] == false`); a sampled row requires `_TEMPERATURE=1`. For sampled
  rows a non-nil `temperature` tensor must be float32 with one value per row
  (dtype/size are checked even for greedy rows), and each sampled-row value
  must be finite and `>= 1e-5` (nil means divisor 1 for all rows). `noise` must
  be a float32 `[rows, vocab]` tensor whose entries are finite and within
  `[2^-33, 2^24]` inclusive (the sampler's own `Exp(1)` noise). Every noise
  entry is checked, including entries of greedy rows in a mixed offer. Mixed
  greedy/sampled rows are allowed when every row's proof succeeds;
- the head can be built successfully (production `EngineV2` calls
  `cbv2WarmCertifiedTokens` at construction; direct model calls build lazily on
  the first accepted offer); a build failure is cached and every later step
  falls back.

The sampler seam decides whether an offer exists at all:
`DefaultSamplerV2.planCertifiedTokens` offers only when
`LogitsPipelineV2.appliesOnlyTemperature` is true and `masksLogits` is false.
Top-k, top-p and min-p on sampled rows (greedy rows ignore these), logit
bias, repetition/frequency/presence penalties, logprobs, token constraints
and reasoning budgets therefore never reach the model; they keep plain
sampling and count zero offers. Prefill-phase steps (including one-token prompts and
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
`certified`, `fallbacks` and `lastCandidates` (head-local `lastCandidates`
resets to 0 on an uncertified `select`; the receipt's `candidate_rows_last` is
harness telemetry and is preserved across fallback steps and runs).

**All-or-nothing per step.** `CBv2CertifiedTokenRequest.fulfill` takes tokens
and flags for every row of the step, so the head certifies a step only when
**every row** has a proof. If any row fails candidate capacity, containment,
validity or its margin, the whole step returns `certified: false` and the full
projection runs for all rows. There is no partial-row fulfillment.

`Gemma4Model` (the MLXLLM factory wrapper registered for `gemma4` and
`gemma4_unified`) forwards the certified-token protocol to `Gemma4TextModel`,
and its `callAsFunction` delegates to `languageModel`, which reaches the same
`Gemma4TextModel.applyLMHead` (its `sanitize` strips vision/audio/
`vision_embedder` weights at load). The separate MLXVLM `Gemma4` and
`Gemma4Unified` wrappers (registered for the same model types in
`VLMModelFactory`) do not conform to `CBv2CertifiedTokenModel` in this tree, so
EngineV2 never warms or offers certified tokens for them.

## Certification math

The 26B-A4B 8-bit checkpoint has a tied `262,144 x 2,816` embedding: the packed
8-bit weight is 738 MB plus bf16 scales/biases per 64-wide group, about 784 MB
read on every full projection. The certified head keeps no dense bf16 copy of
that weight; on a certified step it reads the proxy plus only the candidate
rows.

1. **Proxy and residual bounds.** At head construction
   (`cbv2WarmCertifiedTokens`, which `EngineV2` calls once per model at engine
   construction so no request pays for it; direct model/test calls outside
   `EngineV2` can build on the first accepted offer) the packed embedding is
   dequantized in 4,096-row chunks and each
   chunk is re-quantized to a 6-bit affine group-64 proxy (`MLX.quantized`,
   `Gemma4CertifiedHead.proxyBits = 6`), packed codes plus bf16 scales/biases
   (about 600 MB for the 26B head: 554 MB codes + 46 MB scales/biases,
   replacing a 1.47 GB bf16 copy). The per-chunk proxy arrays are concatenated
   while the chunks are still referenced, so the warm/init transient peak is
   about 2x the proxy (~1.2 GB for 26B) plus one 4,096-row fp32 dequant chunk
   (~46 MB); the chunks are released after init. Six bits is the smallest MLX
   precision whose per-row residual bound keeps the proven candidate set
   small; 4-bit residuals are too large for a Cauchy-Schwarz row bound to
   prune the vocabulary. For every vocabulary row `j`, per-row bounds are
   computed on the host from the dequantized full row `w_j` and proxy row `p_j`:
   `coef_j = ||w_j - p_j|| + 1e-3 ||w_j|| + 1e-3 ||p_j||` and `norm_j = ||w_j||`
   (each rounded up with a `1.001`/`1e-6` safety margin and `nextUp`).
   `coef` (`[N]` float32, 262,144 x 4 = 1,048,576 bytes, about 1 MB) and the
   host `norm_j` array (`[N]` float32, about 1 MB) are kept, about 2 MB combined.
2. **Softcap envelope.** The final-logit transform is tabulated over all
   65,536 bf16 bit patterns through `Inkling2CertifiedHead.Envelope` (reused
   without editing Inkling2), giving a table and monotone lower/upper
   envelopes. The model constructs the head with a transform closure calling
   the engine's own `gemma4CompiledLogitSoftcap` on the bf16 grid, so the table
   holds exactly what the full projection applies (including the compiled
   wrapper's result dtype); direct head construction in tests falls back to the
   raw float32 `tanh(x / cap) * cap`. A bf16 interval on the pre-softcap
   product therefore maps to an interval on the full logits even where the GPU
   transform is not monotone between adjacent bf16 values.
3. **Stage 1 — proxy logits and full-logit bounds.** For `rows` decode rows
   `hidden [R, K]` bf16, an overflow-safe per-row upper norm `||h_r||` (`+inf`
   for non-finite elements or magnitudes above `1e30`) is read to the host; a
   non-finite norm declines the offer. The 6-bit proxy projection
   (`quantizedMM` on `[R, 1, K]`, one proxy read for all rows) gives `a_{r,j}`
   and the engine's pre-softcap product `A_engine_{r,j}` is bounded per row by
   `|A_engine_{r,j} - a_{r,j}| <= (coef_j * ||h_r|| * 1.004 + 0.008 * |a_{r,j}| / (1 - 0.004)) * 1.001 + 1e-6`.
   Endpoints `a +/- radius` are widened outward by a conservative bf16 pad
   (`pad = max(|rMin|, |rMax|) * 0.008 + 1e-6`, more than one bf16 ulp at some
   binades, not literally one ulp), cast to bf16 (`rMin - pad`, `rMax + pad`),
   and mapped through the envelope (`lowerEnvelope[bits(rMin - pad)]`,
   `upperEnvelope[bits(rMax + pad)]`) to full-logit bounds
   `L_{r,j} <= F_{r,j} <= U_{r,j}`.
4. **Row scores.**
   - Greedy rows score on the full logit: `lo = L`, `hi = U`, margin 0.
   - Temperature-only rows (`T_r >= 1e-5` divisor, `noise_{r,j}` in `[2^-33, 2^24]` Exp(1))
     score on `s_{r,j} = F_{r,j} / T_r - ln(noise_{r,j})`. The sampler's
     `argmax(softmax(F / T) / noise)` is the same ordering in exact
     arithmetic; the bounds map through the score arithmetic with Inkling2's
     score-kernel widening:
     `sLo = (L/T - ln(noise)) - 1e-5*(|L/T| + |ln(noise)|) - 1e-6`,
     `sHi = (U/T - ln(noise)) + 1e-5*(|U/T| + |ln(noise)|) + 1e-6`
     (an upper `-inf` stays `-inf`; the widening covers fp32 division/log
     rounding). The race margin per row is
     `1e-3 + 4 * 2^-23 * (3 + 8 * softcap / T)` (Inkling2's formula with the
     Gemma softcap range `|F| <= softcap`, so `8*cap/T` is `240/T` at cap 30):
     it covers `fast::exp` (`(3 + 2|y|) ulp`), the softmax normalizer and
     three roundings, because the normalizer is never known.
   - A temperature below `1e-5`, a noise entry outside `[2^-33, 2^24]`, or a non-finite temperature, noise, score or bound declines the whole step.
5. **Candidates and readbacks.** One host sync reads the upper-score bounds
   for all rows plus each row's `max_j sLo_{r,j}` and validity flags. Rows are
   candidates when `sHi_{r,j} >= bestLower_r - margin_r` (`margin_r = 0` for
   greedy rows; excluded rows are those below that threshold and their
   `excludedMax_r` is their largest `sHi`). The **union** of candidate rows
   across all rows is capped at `candidateCapacity` (default 65,536); exceeding
   the cap returns an uncertified selection rather than truncating the proof.
   Candidates are padded to a multiple of 8 rows with a repeated index; when that
   multiple-of-8 padded width is a multiple of 64, an extra 8-row pad is added
   (making the padded width `% 64 == 8`) so the exact stage at `M >= 8` with a
   2048...8192-row width never becomes eligible for MLX's NAX split-K route. The
   selection has three synchronous host readbacks: (1) hidden norms and, for
   sampled steps, the temperature values; (2) the upper-score bounds, per-row
   best lower score and validity; (3) the gathered exact-stage arrays below.
6. **Stage 2 — exact candidate logits.** The original packed 8-bit
   weight/scales/biases rows of the candidate union are gathered (`take`) and
   run through `quantizedMM` with the **same row count `R`, hidden layout and
   affine 8-bit group-64 bf16 layout as the full head** (`hidden [R, 1, K]`
   with the 2D gathered weight, padded output rows to a multiple of 8). On
   `R == 1` this is the full head's `affine_qmv_fast` family; for `R >= 2` the
   full head uses MLX's `qmv_wide` (affine, generation >= 15) or row-parallel
   `qmv_fast`, and the exact stage uses the same `M = R` dispatch. The
   `safeBatchRows` chip/geometry check keeps `M` below MLX's qmv batch limit so
   the full head does not switch to matrix-multiply kernels. Before the exact
   stage runs, `select` also checks the padded exact width: `M` must stay below
   `get_qmv_batch_limit(columns, paddedCount)` and `get_qmv_batch_limit(columns,
   vocabularySize)`, and the padded width must not be a multiple of 64
   (`paddedCount % 64 != 0`), otherwise the step is uncertified. Each candidate
   logit is mapped through the exact softcap table; candidate bounds are
   gathered alongside for containment.
7. **Certification decision (host).** Every value, bound, score and noise is
   finite; containment checks each exacted candidate's exact logit against its
   stage-1 interval within `1e-4 + 0.002 * max(|v|, 1)` (excluded rows are
   covered solely by their stage-1 `sHi` bounds and are never re-exacted).
   - Greedy row: winner is the highest exact softcap logit (ties resolve to
     the lower vocabulary index for the scan, but a tie cannot pass the strict
     margin). `winnerLower = best - slack_win`,
     `competitor = max(excludedMax, max_{j != win} min(sHi_j, exact_j + slack_j))`,
     with `slack_j = 1e-4 * norm_j * ||h_r|| + 1e-5` covering the exact-stage
     vs full-head arithmetic difference. Certified only when
     `winnerLower - competitor > 1e-6`.
   - Sampled row: exact score `s_j = F_exact_j / T_r - ln(noise_j)` computed in
     double precision from the exact softcap value and the sampler's log-noise
     value, with the same log widening
     `w_j = 1e-5*(|F_exact_j/T_r| + |ln(noise_j)|) + 1e-6`.
     `winnerLower = s_win - slack_win/T_r - w_win`,
     `competitor = max(excludedMax, max_{j != win} min(sHi_j, s_j + slack_j/T_r + w_j))`.
     Certified only when `winnerLower - competitor > margin_r`.
   - Any failure (tie, margin, containment, non-finite) returns
     `Selection(certified: false)` for the whole step and the caller runs the
     full projection unchanged. A certified selection returns the winning
     tokens `[rows]` int32, a zero non-finite flag per row, and
     `candidateCounts = [distinct union candidates, padded rows]`.

The model hook is `Gemma4TextModel.certifiedLogits(_:)`, called as the first
statement of `applyLMHead`: it validates the offer, row count, sub-switches and
geometry, calls `head.select(hidden[0..., 0, 0...], greedy:temperature:noise:)`,
checks `selection.certified`, fulfills the request and returns placeholder
zeros `[rows, 1, 1]`; otherwise it returns nil so the parent projection plus
softcap run unchanged.

## Limitations

- **Rows and sampling limits.** v1 certified `rows == 1` greedy only. With
  `_MULTI_ROW=1`, rows `2...min(8, safeBatchRows)` can certify (safeBatchRows
  caps at 7 on aligned vocabularies 2048...8192); with
  `_TEMPERATURE=1`, temperature-only sampled rows (including mixed batches) can
  certify. A step with any unproven row, candidate-cap overflow, non-finite
  hidden/norm/noise/score, a tie, or a margin miss runs the full projection for
  all rows. Because certification is all-or-nothing per step, one unlucky row
  falls back the whole batch.
- **8-bit affine group-64 tied embedding with softcap > 0.** Untied `lm_head`,
  tensor-parallel heads, plain bf16 embeddings, 4-bit embeddings (including the
  4-bit QAT Gemma 4 checkpoint), other group sizes, non-multiple-of-256 hidden
  widths and non-positive softcap stay on the full projection.
- **CBv2 decode only.** Prefill, chunked prefill, vision/multimodal prefill,
  MTP verification windows, `forwardForMTP`, the assistant drafter head and
  legacy generation still read the full head. Steps that need the full logits
  for MTP history or a diagnostic decline the offer in the engine seam.
- **Exactness depends on the running MLX kernel arithmetic and softcap.**
  The exact stage uses the same `quantizedMM` affine 8-bit row layout as the
  full head and a slack margin rather than assuming bit equality across kernels;
  the host containment check catches an envelope/arithmetic mismatch only for
  the gathered candidates (excluded rows rely on their stage-1 `sHi`/envelope
  bounds and are never re-exacted, so an excluded-row envelope mismatch would
  not be detected by containment). The softcap envelope is built from the
  model's own compiled softcap closure when constructed by the model; direct
  head construction uses the raw float32 body. Unknown geometry, an unsupported
  head, a failed build, or any failed proof check falls back.
- **Bandwidth is not free.** The 6-bit proxy is read per certified step (about
  600 MB for the 26B head vs 784 MB for the 8-bit head) plus the gathered
  candidate rows (`take` copies about 3 KB per candidate, read again by the
  exact projection) plus three host readbacks. Multi-row reads the proxy once
  for all rows but exacts the union of each row's candidates, so exact-stage
  work scales with rows; sampled rows also pay log/noise score work and larger
  readback payloads. If the margin or candidate cap declines, the step runs the proxy
  plus the full projection, so repeated uncertain steps can be slower than the
  parent. Candidate counts and fallback counters are the telemetry to watch. No
  speedup is claimed here; measure on the target hardware before citing one.

## Measurement status

- **Swift/GPU tests and real 26B checkpoint (v2): not yet compiled or
  measured.** Only static parse/lint and benchmark harness self-tests have run
  for this branch; no completed full `MLXLLM` typecheck/build, XCTest, or
  M5/GPU receipt exists yet. The new tests/benchmark harness are written;
  running them on the assigned M5 lane requires the shared release build
  (coordinated with T3-HW/T3-VERIFY). Do not treat static/parse or harness
  self-test evidence as a build or test pass. M5 numbers must come from M5
  hardware.
- **v1 M3 Ultra Python-MLX prototype (lab-labelled, not the compiled Swift
  path):** on an M3 Ultra with `mlx 0.32.0.dev`, synthetic `N=262144, K=2816`
  affine 8-bit group-64 weights, one bf16 hidden row: full 8-bit head product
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

- `Gemma4CertifiedHeadEquivalenceTests` (always-included, GPU-required tiny
  Gemma 4 fixture; tests `XCTSkip` when no GPU: hidden 256, vocab 512, tied
  bf16 embedding quantized to affine 8-bit group 64): old v1 single-row greedy
  certification and v1 fallback expectations (with the parent gate on and both
  new sub-switches off, multi-row and sampled offers still decline and return
  bit-identical full logits).
- `Gemma4CertifiedHeadFallbackTests`: gate parsing, default-off parent bits,
  forced-fallback logits bits, geometry predicates, adversarial hidden rows and
  the v1 single-row greedy selection.
- `Gemma4CertifiedHeadV2Tests` (new):
  - `testV2SwitchDefaultsKeysAndRowLimit` — new switch keys parse default off;
    `maxRows` is 1 by default, 8 with the multi-row override; `safeBatchRows`
    stays in `1...8`.
  - `testV2OptionsDefaultOffKeepV1SingleRowOnly` — rows>1 and sampled offers
    fall back when the sub-switches are off; forced fallback builds nothing.
  - `testMultiRowGreedyRowsTwoFourEightCertifyExactTokens` — embedding-row
    hidden batches for rows 2/4/8 certify with exact tokens/flags/shape and the
    union candidate telemetry; random batches either certify exactly or return
    the unchanged full projection.
  - `testTemperatureRowsOneTwoFourCertifyAndMatchSampler` — temperature-only
    rows 1/2/4 at T=0.7/1.0/2.0 with the sampler's own `exp` noise certify for
    fixed seeds and match `argmax(softmax(F/T)/noise)`; fallback returns the
    unchanged full logits.
  - `testMixedGreedyAndSampledRowsCertifyAndMatchReference` — mixed rows
    certify against the per-row reference; gate/sub-switch off falls back.
  - `testInvalidTemperatureNoiseShapeAndCapacityFallBack` — T = 0/-1/NaN/+inf,
    a zero noise entry, wrong noise shape and candidate-cap overflow decline.
    It does not test noise above 2^24 or a positive temperature below 1e-5
    (the head rejects both).
  - `testEngineMultiRowGreedyAndTemperedRowsMatchParentTokens` —
    `EngineV2` + `CBv2DefaultSampler` streams for rows=4 greedy and rows=2
    T=0.7 fixed seeds match the parent and certify through the seam.
- `Gemma4CertifiedHeadRealModelV2Tests/testRealModelABBAReceiptV2` (opt-in):
  set `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`,
  `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL=<26B 8-bit dir>`, and the full
  per-cell switch/bench environment the script sets (`DARKBLOOM_CERTIFIED_TOKENS=1`,
  `DARKBLOOM_GEMMA4_CERTIFIED_HEAD=0|1`, `..._FORCE_FALLBACK=0|1`,
  `..._MULTI_ROW=0|1`, `..._TEMPERATURE=0|1`, and all
  `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_*` fields including `BENCH_MODE`).
  For a manual run the test defaults `BENCH_MODE=certified`, `ROWS=1`,
  `SEED=1729`, `STEPS=128`, `PROMPT_TOKENS=64`, but the in-process parent and
  sub-switch env must match the mode (`baseline`: all off; `certified`: parent
  on, force-fallback off, sub-switches equal `BENCH_TEMPERATURE`/
  `BENCH_MULTI_ROW`; `fallback`: parent and force-fallback on, both
  sub-switches off). It prints one `GEMMA4_CERTIFIED_HEAD_RECEIPT` JSON line for
  the ABBA report. The v1 `Gemma4CertifiedHeadRealModelTests` remain opt-in for
  prompts/seeds parity and the v1 single-row receipt.
- **Known guard test gaps at `495c10f6`.** No tests yet exercise the
  exact-stage full/padded `qmvVectorLimit` route guard, the `supportsGeometry`
  GPU-query skip when `_MULTI_ROW` is off, non-GPU/CPU single-row acceptance
  (`supportsGeometry` skips `safeBatchRows` for `maxRows == 1`, so a rows == 1
  greedy offer can still be accepted on a non-GPU default device), or malformed
  `MLX_METAL_GPU_ARCH` parsing. The real-model v2 test asserts only non-empty
  token rows, drops `finishReason`, does not assert exact token lengths, ignores
  `BENCH_CONFIG`, and silently defaults malformed `BENCH_*` env values
  (`Gemma4CertifiedHeadV2Tests.swift`); it does guard against `seed` overflow
  after `495c10f6`, and the parser does not cross-check `prompt_tokens` against
  meta.

Commands for the tiny suites (one suite at a time, from the package root):

```sh
MLX_ENABLE_TF32=0 swift test --build-system native --jobs 4 --disable-automatic-resolution \
  --filter 'Gemma4CertifiedHeadV2Tests'
MLX_ENABLE_TF32=0 swift test --build-system native --jobs 4 --disable-automatic-resolution \
  --filter 'Gemma4CertifiedHeadEquivalenceTests'
MLX_ENABLE_TF32=0 swift test --build-system native --jobs 4 --disable-automatic-resolution \
  --filter 'Gemma4CertifiedHeadFallbackTests'
```

These are debug-build commands; on the M5 lane run the release build with
`-c release --skip-build` after building release.

## Benchmark protocol

`benchmarks/gemma4-certified-lm-head.sh` is the v1 single-stream ABBA
benchmark (baseline / certified / force-fallback).
`benchmarks/gemma4-certified-lm-head-v2.sh` extends the matrix with paired
mirrored ABBA configs (`baseline, treatment, treatment, baseline` per
repetition), each cell a fresh release test process so the process-once
switches are read cleanly:

- `greedy-r1`: rows 1 greedy, baseline vs certified (`MULTI_ROW=0`,
  `TEMPERATURE=0`);
- `greedy-r2`, `greedy-r4`: rows 2/4 greedy with `MULTI_ROW=1`;
- `temp-r1`: rows 1 temperature-only with `TEMPERATURE=1`;
- `temp-r4`: rows 4 temperature-only with `TEMPERATURE=1`, `MULTI_ROW=1`;
- `fallback-r1`: rows 1 greedy, gate on + `FORCE_FALLBACK=1` with sub-switches
  off.

### v2 receipt schema

Each real cell process prints one line:

```text
GEMMA4_CERTIFIED_HEAD_RECEIPT {json}
```

`benchmarks/gemma4-certified-lm-head-v2.sh` takes the last such line, strips
the prefix, adds the shell fields below, and appends the object to its
results JSONL. `benchmarks/gemma4_report_v2.py` reads that file plus a separate
meta JSON. The tables below describe the fields emitted by
`Gemma4CertifiedHeadRealModelV2Tests/testRealModelABBAReceiptV2`; `config`,
`cell`, `label`, `order` and `repetition` are added by the shell. The
dry-run/self-test simulator emits the same required test-emitted fields plus
the shell fields, but omits the informational `greedy_rows_token_hashes`,
`sampled_rows_token_hashes` and `head_built` fields.

**Test-emitted receipt fields**

| field | JSON type | meaning |
|---|---|---|
| `schema_version` | int | Receipt schema version; `2` for the v2 harness. |
| `mode` | string | Bench cell mode from `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_MODE`: `baseline`, `certified` or `fallback`; equals `cell`. |
| `seed` | int | `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_SEED` (default `1729`): synthetic prompt seed and base for per-row sampled seeds (`seed + row`). Added in `040b0c53`. |
| `rows` | int | Concurrent decode rows: `1`, `2` or `4`; matches the config geometry. |
| `bench_temperature` | bool | Config-level `BENCH_TEMPERATURE` flag (true for `temp-*` configs, including their baseline cells); not the in-process switch state. |
| `multi_row` | bool | Config-level `BENCH_MULTI_ROW` flag (true for `greedy-r2`/`greedy-r4`/`temp-r4`, including their baseline cells); not the in-process switch state. |
| `gate_enabled` | bool | In-process `DARKBLOOM_GEMMA4_CERTIFIED_HEAD` gate state. |
| `force_fallback` | bool | In-process `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_FORCE_FALLBACK` state. |
| `certified_support` | bool | `Gemma4TextModel.cbv2SupportsCertifiedTokens` (geometry and parent gate). |
| `multi_row_enabled` | bool | In-process `_MULTI_ROW` sub-switch state. |
| `temperature_enabled` | bool | In-process `_TEMPERATURE` sub-switch state. |
| `prompt_tokens` | int | Synthetic prompt length. |
| `steps` | int | Greedy run `maxTokens`. |
| `sampled_steps` | int | Sampled run `maxTokens`: `min(steps, 64)`. |
| `greedy_rows_tokens` | `[[int]]` | Per-row greedy token IDs; outer list length `rows`, each row non-empty and at most `steps` tokens (current requests set no stop tokens/strings and run to `steps`). |
| `sampled_rows_tokens` | `[[int]]` | Per-row fixed-seed T=0.7 sampled token IDs; outer list length `rows`, each row non-empty and at most `sampled_steps` tokens (current requests run to `sampled_steps`). |
| `greedy_rows_token_hashes` | `[string]` | Lowercase hex SHA-256 of each greedy row's little-endian `UInt32` token bytes; length `rows`. |
| `sampled_rows_token_hashes` | `[string]` | Same hash for each sampled row; length `rows`. |
| `greedy_token_count` | int | Sum of greedy row token counts. Added in `040b0c53`. |
| `sampled_token_count` | int | Sum of sampled row token counts. Added in `040b0c53`. |
| `greedy_decode_tps` | number | Greedy aggregate generated tokens per second of decode wall span. |
| `greedy_per_row_decode_tps` | number | Greedy median per-row decode tokens per second. |
| `greedy_decode_steps_per_second` | number | Greedy decode steps per second. |
| `sampled_decode_tps` | number | Sampled run aggregate decode tokens per second. |
| `sampled_per_row_decode_tps` | number | Sampled run median per-row decode tokens per second. |
| `sampled_decode_steps_per_second` | number | Sampled run decode steps per second. |
| `greedy_certified_steps` | int | Engine `certifiedTokenSteps` fulfilled during the greedy run. |
| `greedy_certified_rows` | int | Engine `certifiedTokenRows` fulfilled during the greedy run. |
| `sampled_certified_steps` | int | Engine certified steps during the sampled run (total minus greedy). |
| `sampled_certified_rows` | int | Engine certified rows during the sampled run (total minus greedy). |
| `greedy_offers` | int | Model certified-seam per-step offers counted during the greedy run. |
| `greedy_certified` | int | Greedy offers fulfilled by the certified head (all-or-nothing per step). |
| `greedy_fallbacks` | int | Greedy offers declined to the full projection. |
| `sampled_offers` | int | Model certified-seam per-step offers counted during the sampled run. |
| `sampled_certified` | int | Sampled offers fulfilled by the certified head. |
| `sampled_fallbacks` | int | Sampled offers declined to the full projection. |
| `certified_steps` | int | Cumulative engine certified steps across both runs. |
| `certified_rows` | int | Cumulative engine certified rows across both runs. |
| `offers` | int | Sum of greedy and sampled `offers`. |
| `certified` | int | Sum of greedy and sampled `certified`. |
| `fallbacks` | int | Sum of greedy and sampled `fallbacks`. |
| `head_builds` | int | `certifiedHead.buildCount`: `0` for baseline/fallback cells, `1` for a certified cell. |
| `head_built` | bool | `certifiedHead.isBuilt`. |
| `mlx_peak_memory_bytes` | int | `MLX.Memory.peakMemory` from before `EngineV2` construction (head build/warm included) through the end of the sampled run; model load is excluded. |
| `candidate_rows_last` | int | Exact-stage candidate rows of the most recent fulfilled certified step across both runs; not cleared between runs and not cleared by fallback steps (`0` if none). |
| `candidate_rows_sum` | int | Sum of exact-stage candidate rows over all fulfilled certified steps in both runs. |

**Shell-added receipt fields**

| field | JSON type | meaning |
|---|---|---|
| `config` | string | Config name from `--configs` (`greedy-r1`, `greedy-r2`, `greedy-r4`, `temp-r1`, `temp-r4`, `fallback-r1`). |
| `cell` | string | Cell mode (`baseline`, `certified` or `fallback`); equals the test's `mode` for a real receipt. |
| `label` | string | `"{config}:{cell}"`. |
| `order` | int | Mirrored ABBA position `1...4` within a repetition. |
| `repetition` | int | Repetition number `1...repeats`. |

**Field notes**

- **Config geometry and treatment.** The canonical table lives in
  `CONFIG_SPECS` in `benchmarks/gemma4_report_v2.py` and in `config_spec` in
  the benchmark script: `greedy-r1` (rows 1, T 0, multi-row 0, treatment
  `certified`), `greedy-r2` (2, 0, 1, `certified`), `greedy-r4` (4, 0, 1,
  `certified`), `temp-r1` (1, 1, 0, `certified`), `temp-r4` (4, 1, 1,
  `certified`), and `fallback-r1` (1, 0, 0, `fallback`). The parser rejects
  unknown configs, geometry mismatches, disallowed cells and non-mirrored
  ABBA order.
- **Config flags versus runtime switches.** For baseline cells of temperature
  or multi-row configs, `bench_temperature`/`multi_row` stay true (they
  describe the config geometry passed in `BENCH_*`), while `gate_enabled`,
  `force_fallback`, `certified_support`, `multi_row_enabled` and
  `temperature_enabled` are false (the in-process switches are off). For
  certified cells `gate_enabled` and `certified_support` are true,
  `force_fallback` is false, and the sub-switch flags match the config; for
  fallback cells `gate_enabled`, `force_fallback` and `certified_support` are
  true and both sub-switches are false.
- **JSON types and validation.** The real test, simulator and parser fixtures
  emit JSON booleans for all flag fields, JSON integers for
  row/step/seed/counters/peak/memory/candidate fields, finite non-negative JSON
  numbers for the six timing fields, and arrays for tokens (the real test also
  emits the token-hash arrays). The
  parser checks these required fields/types, rejects non-finite or negative
  timings, enforces `sampled_steps == min(steps, 64)`, token lengths at most
  the step budgets, token-count sums, positive `prompt_tokens`/`steps` and
  non-negative `seed`/counters, head build counts, baseline/fallback zero
  counters, greedy+sampled totals, and multi-row step coverage. `validate_cell`
  reports missing `REQUIRED_FIELDS` and wrong-typed fields as validation
  errors, but `order`/`repetition`/`label` are not in `REQUIRED_FIELDS` and the
  order/report path reads keys directly: missing `config`/`repetition` raises
  `KeyError` in `validate_order`, and a missing `order` or `rows` can raise
  `KeyError` while building the report instead of returning a clean FAIL;
  `label` is not required, type-checked or used.
  `greedy_rows_token_hashes`/`sampled_rows_token_hashes` and `head_built` are
  real-test-only informational fields, omitted by the simulator/fixtures and not
  required/type-checked.

The v2 script/parser self-checks (`bash -n`, `python3
benchmarks/test_gemma4_report_v2.py`, `--dry-run`, `--self-test`) validate the
harness logic only; they are not measurements. The real cells invoke
`Gemma4CertifiedHeadRealModelV2Tests/testRealModelABBAReceiptV2` and the
report generator (`benchmarks/gemma4_report_v2.py`) enforces cell
eligibility, mirrored ABBA order, and per-row greedy and fixed-seed sampled
token equality against the first baseline row per config, and prints medians
and paired ratios. A run requires the 8-bit checkpoint
(`gemma-4-26b-8bit` on m5u-sandiego; the 4-bit QAT cache is ineligible), an
exclusive GPU lane, and the host lock on shared machines.

```sh
DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL=/path/to/gemma-4-26b-8bit \
  benchmarks/gemma4-certified-lm-head-v2.sh --steps 128 --prompt-tokens 64 --repeats 2
```

### M5 measurement plan

Only M5 hardware may be labelled M5. Run from a release build on the pushed
branch head with the exact weights, `/tmp`/local SSD model directory and the
shared host lock (one heavy/GPU job per Mac; never stop oMLX or a live
provider). Record the report under `benchmarks/reports/`; include the host
chip, weights manifest SHA-256, commit SHA, load/pins, and whether the resident
provider made the run contended (`--allow-busy` labels it contended). Until
such a report is recorded, no TPS gain is claimed and both new sub-switches
stay off by default.
