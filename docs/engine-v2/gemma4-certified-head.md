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
  `Gemma4CertifiedHead.init`). **The production catalog
  `gemma-4-26b-qat-4bit` checkpoint has an affine 4-bit group-64 tied
  embedding and is not eligible:** gate-on reports
  `cbv2SupportsCertifiedTokens == false`, builds no head, takes zero seam
  offers through `EngineV2` and runs the parent full projection unchanged
  (token-identical); the real-model tests/benchmark report that as an
  expected-ineligible no-op (receipt `embedding_bits: 4`,
  `embedding_group_size: 64`, `embedding_quantized: true`,
  `head_geometry_supported: false`, `certified_support: false`) instead of
  requiring certification. Production `gemma-4-26b-qat-4bit` gets **no
  benefit** from this path; only an 8-bit checkpoint such as
  `gemma-4-26b-8bit` is certifiable. A 4-bit head would need a proxy below
  4 bits to save bandwidth, and those residual bounds are too loose for the
  Cauchy-Schwarz candidate proof; 4-bit support is future work. The synthetic
  4-bit QAT-style negative test asserts unsupported/no-op/token parity, and
  `head_geometry_supported` is derived from embedding rank/bits/group;
- `finalLogitSoftcapping` is finite and greater than zero (the head rejects
  non-positive softcap);
- the step is a CBv2 decode-shaped bf16 hidden `[rows, 1, hiddenSize]` with
  `1 <= rows <= rowLimit`, where
  `rowLimit = min(Gemma4CertifiedHeadGate.maxRows,
  Gemma4CertifiedHead.safeBatchRows(columns: hiddenSize, vocabulary: vocab))`
  and `maxRows` is 1 unless `_MULTI_ROW=1` (then at most
  `Gemma4CertifiedHead.maximumBatchRows = 8`). `supportsGeometry` requires a
  GPU default device even for rows == 1; a non-GPU default device fails closed.
  `safeBatchRows` mirrors MLX's `get_qmv_batch_limit` for this geometry and
  chip class (process-cached `MLX_METAL_GPU_ARCH` when set, otherwise
  `GPU.deviceInfo().architecture`), returns 1 on an unknown/unparseable chip
  or non-GPU default device, and caps the result at `min(maximumBatchRows,
  limit - 1)` and then at 7 when `allowed >= 8`, `columns % 64 == 0`,
  `vocabulary % 64 == 0` and `2048 <= vocabulary <= 8192`. At `M == 8`, an
  aligned output width of 2048...8192 rows is eligible for MLX's NAX split-K
  quantized matmul route, so the cap keeps the exact stage on the full head's
  vector-kernel path. `qmvVectorLimit` mirrors MLX's last-three-character
  parser (two-digit generation + class letter) over the process-cached
  architecture; an unusual forced value such as `applegpu_g17d13s` is gen 13
  class s (limit 7), not gen 17 class d. Unknown/empty architectures return 2
  so single-row (`M = 1 < 2`) remains available while multi-row fails closed.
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
  `Gemma4TextModel.certifiedLogits`. One engine nuance: after a decode-shaped
  prefill step `EngineV2` may optimistically launch one chained-decode
  successor before finalizing; that successor is pure decode and is discarded
  when the request reaches `maxTokens`. With `maxTokens: 1` it can create one
  decode-phase offer (and certified step) whose token is never emitted, while
  the prefill-shaped step itself is never offered;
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
   `coef_j = ||w_j - p_j|| + gamma(K) (||w_j|| + ||p_j||)` and
   `norm_j = ||w_j||` (each rounded up with a `1.001`/`1e-6` safety margin
   and `nextUp`), where `gamma(K) = (K + 64) * 2^-22 / (1 - (K + 64) * 2^-22)`
   is derived per hidden width K from the Higham fp32 dot-product budget
   (for example 6.87e-4 at K=2816 and 1.30e-3 at K=5376) instead of a fixed
   1e-3; hidden widths whose budget is non-finite are rejected at init.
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
   Candidate telemetry readback in the real-model harness is deferred to a
   non-timed post-run pass (never inside the timed forward).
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
   gathered alongside for containment. The exact stage checks that hidden is
   row-contiguous (`strides == [K, 1]`), otherwise declines the offer.
7. **Certification decision (host).** Every value, bound, score and noise is
   finite; containment checks each exacted candidate's exact logit against its
   stage-1 interval within `Gemma4CertifiedHead.containmentTolerance = 1e-5`
   full-logit units (the interval is a proven two-sided bound for both full and
   exact products, so only floating-point comparison room remains; excluded
   rows are covered solely by their stage-1 `sHi` bounds and are never
   re-exacted).
   - Greedy row: winner is the highest exact softcap logit (ties resolve to
     the lower vocabulary index for the scan, but a tie cannot pass the strict
     margin). `winnerLower = best - slack_win`,
     `competitor = max(excludedMax, max_{j != win} min(sHi_j, exact_j + slack_j))`,
     with `slack_j = 2 * gamma(K) * norm_j * ||h_r||` (two fp32 products each
     within `gamma * ||w_j|| * ||h_r||`, softcap 1-Lipschitz) covering the
     exact-stage vs full-head arithmetic difference. Certified only when
     `winnerLower - competitor > 1e-6`. Exact-stage raw bf16 bits are also
     checked against the full projection in
     `testExactStageRawBitsEqualFullProjectionAcrossRowsAndPadding`.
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
  tensor-parallel heads, plain bf16 embeddings, other group sizes,
  non-multiple-of-256 hidden widths and non-positive softcap stay on the full
  projection. **The production `gemma-4-26b-qat-4bit` checkpoint (4-bit
  group-64 embedding) is unsupported and gets no benefit:** gate on is an exact
  no-op through `EngineV2`, and the real-model tests/benchmark explicitly
  report/validate that expected-ineligible no-op instead of requiring
  certification.
- **CBv2 decode only.** Prefill, chunked prefill, vision/multimodal prefill,
  MTP verification windows, `forwardForMTP`, the assistant drafter head and
  legacy generation still read the full head. Steps that need the full logits
  for MTP history or a diagnostic decline the offer in the engine seam.
- **Exactness relies on proven bitwise-identical exact-stage routing and a
  per-K bound budget.** The exact stage uses the same `quantizedMM` affine
  8-bit row layout and dispatch route as the full head; the containment
  interval is a proven two-sided bound for both products and the decision slack
  is the per-K `2 * gamma(K) * ||w_j|| * ||h_r||` arithmetic budget. Exact-stage
  raw bf16 bits are tested equal to the full projection across rows 1...8 and
  candidate/padded layouts (including `% 64 == 0` +8 pad), with both
  `qmv_fast` and `qmv_wide` geometries; containment catches an
  envelope/arithmetic mismatch only for the gathered candidates (excluded rows
  rely on their stage-1 `sHi`/envelope bounds). The softcap envelope is built
  from the model's own compiled softcap closure when constructed by the model;
  direct head construction uses the raw float32 body. Unknown geometry/arch, a
  non-GPU default device, an unsupported head, a failed build, or any failed
  proof check falls back.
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

- **M5 release build, XCTest and minimal real-model ABBA at `d769bc99`:
  PASS validity/equality, negative speed result (contended, single
  repetition).** This branch includes T3-LM's IMP-527 fix head (`daf0e9ea`);
  the inherited gate-on test-expectation failures are fixed by that merge
  without weakening assertions.
  - **Build:** `swift build -c release --build-system native --build-tests
    --jobs 4 --disable-automatic-resolution -Xswiftc -enable-testing` + Xcode
    toolchain flags at `d769bc998c9cefef17fed34c0f47184aa593bd57` completed
    `BUILD_RC=0` (2026-12-16T10:06:51Z -> 11:16:15Z, `Build complete!
    4157.21s`; log `~/o1-lm/results/build-tests-d769bc99....log`). Staged
    `mlx.metallib` SHA-256
    `49145a2c8e5c0951e13d3bb8cb327f96eddcb707e308f573b35148fd1a9f962a`
    matched for both release bin and test bundle.
  - **Release XCTest** via direct Xcode `xctest -XCTest <suite> <bundle>`
    (the host's `swift test --enable-xctest` cannot query xcrun; pre-existing
    CLT issue), gate envs unset, `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`,
    `MLX_ENABLE_TF32=0`, `taskpolicy -b nice -n 19`: V2Tests 11/11,
    EquivalenceTests gate-on 12/12, EquivalenceTests no-env 12/12,
    FallbackTests 6/6; 0 failures, 0 skips, all RC=0 (logs
    `~/o1-lm/results/tests-*-d769bc99.log`; runner log
    `~/o1-lm/logs/o1-lm-run-tests-direct-d769`, `OVERALL=0`).
  - **Minimal real 26B 8-bit ABBA** (`MODE=minimal`, 12 cells:
    `greedy-r2,temp-r1,fallback-r1`, repeats=1, steps/prompt=64) on M5 Ultra
    80 GPU cores / 256 GB, macOS 27.2.1, Swift 6.4, commit `d769bc99` (0
    dirty), 8-bit snapshot weights manifest SHA
    `b73c7855fa5a41e4c6ac056b22480f9e3bad8faba3d4544277da2b2da58f7449`,
    metallib `49145a2c...`, load `2.98 1.66 1.34`, resident oMLX so
    **contended** (`--allow-busy`). Report
    [`benchmarks/reports/gemma4-certified-lm-head-v2-20261216T151329Z.md`](../../benchmarks/reports/gemma4-certified-lm-head-v2-20261216T151329Z.md).
    Validator: **PASS** 12 cells satisfy receipt contract, eligibility and
    mirrored ABBA order; **PASS** greedy and fixed-seed sampled tokens are
    identical to each config's baseline across all 12 cells. Receipt fields
    include `embedding_quantized=true`, `embedding_bits=8`,
    `embedding_group_size=64`, `head_geometry_supported=true`.
  - **Paired medians vs baseline (greedy agg TPS / sampled agg TPS / mean
    peak delta):** `greedy-r2` certified `91.51` vs baseline `122.85`
    (ratio **0.745**; per-row 45.76 vs 61.44), sampled `119.36` vs `120.99`
    (0.986), peak `26.20` vs `25.55` GiB (**+0.65**), certified steps/rows
    57/114, offers/certified/fallback 128/57/71; `temp-r1` certified
    `51.19` vs baseline `71.56` (ratio **0.715**), sampled `51.62` vs `71.75`
    (0.720), peak `26.09` vs `25.33` GiB (**+0.76**), steps/rows 115/115,
    offers/certified/fallback 128/115/13, sampled certified 57; `fallback-r1`
    greedy `72.06` vs `72.55` (0.994), sampled ratio 1.006. The certified
    path is materially slower and uses more peak memory on this M5 release
    path; **no speedup is claimed**, all switches stay **default OFF**, and
    production `gemma-4-26b-qat-4bit` remains an unsupported no-op (no
    benefit). This is a single-repetition contended lab result; treat as
    provisional.
  - Harness fixes found by the real runs are on the branch: `2cda036a`
    (Bash 3.2 empty-array guard for real-cell commands plus both paths in
    `--self-test`) and `d769bc99` (real-model test KV admission budget raised
    to 4 GiB; Gemma 4 26B's 25 sliding-window layers allocate a 1024-token
    ring, ~207.5 MiB per row, so the previous 256 MiB serialized rows and
    failed the multi-row assertion).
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

- `Gemma4CertifiedHeadEquivalenceTests` (always-included tiny Gemma 4 fixture,
  GPU-required; hidden 256, vocab 512, tied bf16 embedding quantized to affine
  8-bit group 64, plus the tiny affine 4-bit group-64 QAT-style negative
  fixture): includes the IMP-527 fix-head expectations
  (`testDirectHeadGreedyRowsOneThroughFourEqualFullProjection` counts
  certified single-row steps instead of a reset bug; rows 2...4 engine tests
  expect multi-row offers to fall back while a solo greedy step may certify one
  row; the prefill test expects the prefill-shaped step never offers and at
  most one optimistic discarded chained-decode successor offers);
  `testTiny4BitGroup64TiedHeadIsUnsupportedAndGateOnStaysOnParentPath` asserts
  a 4-bit tied head reports unsupported with gate on, builds no head, takes
  zero engine offers, returns parent-identical tokens, and forces fallback
  counters only if support is forcibly claimed.
- `Gemma4CertifiedHeadFallbackTests`: gate parsing, default-off parent bits,
  forced-fallback logits bits, geometry predicates, adversarial hidden rows and
  the v1 single-row greedy selection; all override scopes pin enabled,
  multi-row, temperature and force-fallback TaskLocals so env-on tiny runs can
  not invert expectations.
- `Gemma4CertifiedHeadV2Tests` (new):
  - `testV2SwitchDefaultsKeysAndRowLimit` — exact key names, default-off
    parse, TaskLocal-pinned `maxRows` 1/8, and process architecture env
    resolution.
  - `testQMVLimitParserMatchesMLXLastThreeCharactersAndCaps` — deterministic
    `qmvVectorLimit` values for gen 12/13/15/17 standard and `d`/`s`/`g`
    classes, odd `applegpu_g17d13s` -> 7 (last three chars), unknown/empty
    -> conservative 2 (single row `1 < 2` still allowed), `safeBatchRows`
    8 / 6 / 7 cap / non-aligned 8 / unknown 1 / non-GPU 1, and per-K gamma.
  - `testV2OptionsDefaultOffKeepV1SingleRowOnly` — rows>1 and sampled offers
    fall back when the sub-switches are off; forced fallback builds nothing.
  - `testFourBitEmbeddingIsIneligibleNoOpForV2Switches` — synthetic 4-bit
    group-64 fixture: `cbv2SupportsCertifiedTokens == false`, direct gate-on
    offer falls back, zero certified, no head build, bit-identical parent
    logits.
  - `testMultiRowGreedyRowsTwoFourEightCertifyExactTokens` — embedding-row
    hidden batches for rows 2/4/8 (asserts GPU fixture allows 8; no skip
    loops) certify with exact tokens/flags/shape and a `[2]` candidate-count
    vector; random batches either certify exactly or return unchanged full
    logits.
  - `testTemperatureRowsOneTwoFourCertifyAndMatchSampler` — temperature-only
    rows 1/2/4 at T=0.7/1.0/2.0 with sampler `exp` noise certify for fixed
    seeds and match `argmax(softmax(F/T)/noise)`; fallback returns unchanged
    full logits.
  - `testMixedGreedyAndSampledRowsCertifyAndMatchReference` — mixed rows
    certify against the per-row reference; gate/sub-switch off falls back.
  - `testTemperatureNoiseBoundariesAndZeroHiddenTieAreSafe` — positive
    temperature at 1e-5 and just above, inclusive noise boundaries
    `2^-33`/`2^24`, out-of-range noise `2^-34`/`2^25` falling back, and a
    zero-hidden greedy tie falling back.
  - `testInvalidTemperatureNoiseShapeAndCapacityFallBack` — T = 0/-1/NaN/+inf,
    a zero noise entry, wrong noise shape and candidate-cap overflow decline.
  - `testExactStageRawBitsEqualFullProjectionAcrossRowsAndPadding` — rows
    1...8 raw bf16 exact-stage bits equal the full projection for candidate
    sets 1/7/63/64/512 rows, asserting multiple-of-8 padding, `% 64 == 0`
    +8 pad (72/520) and no `% 64 == 0` padded width.
  - `testEngineMultiRowGreedyAndTemperedRowsMatchParentTokens` —
    `EngineV2` + `CBv2DefaultSampler` streams for rows=4 greedy and rows=2
    T=0.7 fixed seeds match the parent and certify through the seam; greedy
    asserts `certifiedRows > certifiedSteps` (multi-row steps, not only solo
    rows).
- `Gemma4CertifiedHeadRealModelV2Tests/testRealModelABBAReceiptV2` (opt-in):
  set `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`,
  `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL=<model dir>`, and the full per-cell
  switch/bench environment the script sets (including `BENCH_CONFIG` checked
  against rows/temperature/multi-row and `BENCH_ROWS` 1/2/4/8). On an 8-bit
  26B checkpoint it requires `certified_support == true` and certification;
  on an expected-ineligible checkpoint such as production
  `gemma-4-26b-qat-4bit` it asserts geometry false, support false, zero
  offers/fallbacks/certified steps/head builds and emits the eligibility fields
  for the parser's expected-ineligible no-op validation (tokens must equal the
  config baseline across ABBA cells). The receipt records
  `embedding_quantized`, `embedding_bits`, `embedding_group_size` and
  `head_geometry_supported`. The v1
  `Gemma4CertifiedHeadRealModelTests` remain opt-in for prompts/seeds parity
  and the v1 receipt.
- The real harness defers candidate-count telemetry readback to a post-run
  `takeTelemetry()` pass, so timed certified forwards pay no extra host sync
  that baseline/fallback cells do not.
- **M5/GPU status at `d769bc99`:** release build, the three tiny suites and
  the minimal real 8-bit ABBA matrix completed as recorded under Measurement
  status. The 7-config 2-repeat full matrix (`greedy-r1`, `greedy-r4`,
  `greedy-r8`, `temp-r4` included) has not been run. The parser does not
  cross-check `prompt_tokens` against meta.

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
`-c release --skip-build --enable-xctest` after building release.

## Benchmark protocol

On hosts where `swift test --enable-xctest` cannot query xcrun (the M5 lane's Xcode-app/CLT setup), set `DARKBLOOM_XCTEST_BIN` (the Xcode toolchain `usr/bin/xctest`) and `DARKBLOOM_XCTEST_BUNDLE` (already-built release `mlx-swift-lmPackageTests.xctest` directory) to run each cell as `xctest -XCTest <filter> <bundle>` directly without rebuilding; the parser/receipt contract is unchanged.

`benchmarks/gemma4-certified-lm-head.sh` is the v1 single-stream ABBA
benchmark (baseline / certified / force-fallback).
`benchmarks/gemma4-certified-lm-head-v2.sh` extends the matrix with paired
mirrored ABBA configs (`baseline, treatment, treatment, baseline` per
repetition), each cell a fresh release test process so the process-once
switches are read cleanly:

- `greedy-r1`: rows 1 greedy, baseline vs certified (`MULTI_ROW=0`,
  `TEMPERATURE=0`);
- `greedy-r2`, `greedy-r4`, `greedy-r8`: rows 2/4/8 greedy with
  `MULTI_ROW=1` (the rows>=6/8 cell exercises the padded-width/route
  guard after the M5 build check);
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
results JSONL. `benchmarks/gemma4_report_v2.py` reads that file plus a
separate meta JSON (which must list `configs` and positive `repeats`). The
tables below describe the fields emitted by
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
| `seed` | int | `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_BENCH_SEED` (default `1729`): synthetic prompt seed and base for per-row sampled seeds (`seed + row`). |
| `rows` | int | Concurrent decode rows: `1`, `2`, `4` or `8`; matches the config geometry. |
| `bench_temperature` | bool | Config-level `BENCH_TEMPERATURE` flag (true for `temp-*` configs, including baseline cells); not the in-process switch state. |
| `multi_row` | bool | Config-level `BENCH_MULTI_ROW` flag (true for `greedy-r2`/`greedy-r4`/`greedy-r8`/`temp-r4`, including baseline cells); not the in-process switch state. |
| `gate_enabled` | bool | In-process `DARKBLOOM_GEMMA4_CERTIFIED_HEAD` gate state. |
| `force_fallback` | bool | In-process `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_FORCE_FALLBACK` state. |
| `certified_support` | bool | `Gemma4TextModel.cbv2SupportsCertifiedTokens` (geometry and parent gate); false on baseline/expected-ineligible cells. |
| `embedding_quantized` | bool | Whether the tied embedding is a `QuantizedEmbedding`. |
| `embedding_bits` | int | Embedding quantization bits (`4` or `8`; `0` when unquantized). |
| `embedding_group_size` | int | Embedding group size (`64`; `0` when unquantized). |
| `head_geometry_supported` | bool | Gate-independent geometry predicate: affine 8-bit group-64 quantized embedding; false for production 4-bit qat. |
| `multi_row_enabled` | bool | In-process `_MULTI_ROW` sub-switch state. |
| `temperature_enabled` | bool | In-process `_TEMPERATURE` sub-switch state. |
| `prompt_tokens` | int | Synthetic prompt length. |
| `steps` | int | Greedy run `maxTokens`. |
| `sampled_steps` | int | Sampled run `maxTokens`: `min(steps, 64)`. |
| `greedy_rows_tokens` | `[[int]]` | Per-row greedy token IDs; outer list length `rows`, each row non-empty and at most `steps` tokens (current requests set no stop tokens/strings and run to `steps`). Legacy `greedy_tokens` is accepted only when `rows == 1`. |
| `sampled_rows_tokens` | `[[int]]` | Per-row fixed-seed T=0.7 sampled token IDs; outer list length `rows`, each row non-empty and at most `sampled_steps` tokens. Legacy `sampled_tokens` is accepted only when `rows == 1`. |
| `greedy_rows_token_hashes` | `[string]` | Informational lowercase hex SHA-256 of each greedy row's little-endian `UInt32` bytes; length `rows`. |
| `sampled_rows_token_hashes` | `[string]` | Informational token hash for each sampled row; length `rows`. |
| `greedy_token_count` | int | Sum of greedy row token counts. |
| `sampled_token_count` | int | Sum of sampled row token counts. |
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
| `head_builds` | int | `certifiedHead.buildCount`: `0` for baseline/fallback and expected-ineligible cells, `1` for a supported certified cell. |
| `head_built` | bool | Informational `certifiedHead.isBuilt`. |
| `mlx_peak_memory_bytes` | int | `MLX.Memory.peakMemory` from before `EngineV2` construction (head build/warm included) through the end of the sampled run; model load is excluded. |
| `candidate_rows_last` | int | Exact-stage candidate rows of the most recent fulfilled certified step across both runs; not cleared between runs or by fallback steps (`0` if none). |
| `candidate_rows_sum` | int | Sum of exact-stage candidate rows over all fulfilled certified steps in both runs. |

**Shell-added receipt fields**

| field | JSON type | meaning |
|---|---|---|
| `config` | string | Config name from `--configs` (`greedy-r1`, `greedy-r2`, `greedy-r4`, `greedy-r8`, `temp-r1`, `temp-r4`, `fallback-r1`). |
| `cell` | string | Cell mode (`baseline`, `certified` or `fallback`); equals the test's `mode` for a real receipt. |
| `label` | string | `"{config}:{cell}"`. |
| `order` | int | Mirrored ABBA position `1...4` within a repetition. |
| `repetition` | int | Repetition number `1...repeats`. |

**Field notes**

- **Config geometry and treatment.** The canonical table lives in
  `CONFIG_SPECS` in `benchmarks/gemma4_report_v2.py` and in `config_spec` in
  the benchmark script: `greedy-r1` (rows 1, T 0, multi-row 0, treatment
  `certified`), `greedy-r2` (2, 0, 1, `certified`), `greedy-r4` (4, 0, 1,
  `certified`), `greedy-r8` (8, 0, 1, `certified`), `temp-r1` (1, 1, 0,
  `certified`), `temp-r4` (4, 1, 1, `certified`), and `fallback-r1`
  (1, 0, 0, `fallback`). The parser rejects unknown configs, geometry
  mismatches, disallowed cells, non-mirrored ABBA order, and unexpected groups.
- **Expected-ineligible 4-bit no-op.** A non-baseline cell with
  `certified_support: false` is accepted only for a non-8-bit embedding
  geometry (for example production `gemma-4-26b-qat-4bit`, bits 4 group 64):
  it requires zero offers/certified/fallbacks/steps/rows/head_builds, and the
  cell tokens must equal the same-repetition baseline. An 8-bit gate-on cell
  reporting `certified_support: false` is rejected.
- **Config flags versus runtime switches.** For baseline cells of temperature
  or multi-row configs, `bench_temperature`/`multi_row` stay true (they
  describe the config geometry passed in `BENCH_*`), while `gate_enabled`,
  `force_fallback`, `certified_support`, `multi_row_enabled` and
  `temperature_enabled` are false. For supported certified cells
  `gate_enabled` and `certified_support` are true, `force_fallback` is
  false, and the sub-switch flags match the config; for supported fallback
  cells `gate_enabled`, `force_fallback` and `certified_support` are true
  and both sub-switches are false. Expected-ineligible gate-on cells keep the
  config's `multi_row_enabled`/`temperature_enabled` in certified mode and
  off in fallback mode, but zero counters/head builds.
- **JSON types and validation.** The real test, simulator and parser fixtures
  emit JSON booleans for all flag fields, JSON integers for
  row/step/seed/order/repetition/counters/peak/memory/candidate fields, finite
  non-negative JSON numbers for the six timing fields, and arrays for tokens
  (the real test also emits the token-hash arrays). `REQUIRED_FIELDS` includes
  `config`, `cell`, `mode`, `order`, `repetition`,
  `embedding_quantized`, `embedding_bits`, `embedding_group_size`,
  `head_geometry_supported` and all counters; missing/invalid fields produce
  clean validation errors (the report omits result tables when validity fails
  instead of raising `KeyError`). The parser enforces complete
  `configs x 1...repeats` mirrored ABBA groups from meta, `sampled_steps ==
  min(steps, 64)`, token lengths/counts, finite timings, head build counts,
  embedding-geometry/support consistency, baseline/fallback/expected-ineligible
  zero counters, greedy+sampled totals, and multi-row step coverage
  (`certified_rows > certified_steps`). It accepts legacy single-row
  `greedy_tokens`/`sampled_tokens` only when `rows == 1`. Token equality is
  checked against the baseline of the **same config and repetition** (including
  comparing the second baseline to the first). The informational
  `greedy_rows_token_hashes`, `sampled_rows_token_hashes` and `head_built`
  fields are omitted by the simulator/fixtures and not required/type-checked;
  the union candidate telemetry is asserted as shape `[2]` by the direct
  tests and reported (not equality-asserted) by the harness.

The v2 script/parser self-checks (`bash -n`,
`python3 benchmarks/test_gemma4_report_v2.py`, `--dry-run`, `--self-test`;
28 simulated cells by default) validate the harness logic only; they are not
measurements. The real cells invoke
`Gemma4CertifiedHeadRealModelV2Tests/testRealModelABBAReceiptV2` and the
report generator enforces cell eligibility, mirrored ABBA order, and per-row
greedy and fixed-seed sampled token equality against the same-repetition
baseline, and prints medians and paired ratios. A run requires the 8-bit
checkpoint (`gemma-4-26b-8bit` on m5u-sandiego; production
`gemma-4-26b-qat-4bit` is ineligible and gets no benefit), an exclusive GPU
lane, and the host lock on shared machines.

```sh
DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MODEL=/path/to/gemma-4-26b-8bit \
  benchmarks/gemma4-certified-lm-head-v2.sh --steps 128 --prompt-tokens 64 --repeats 2
```

### M5 measurement plan

Only M5 hardware may be labelled M5. Run from a release build on the pushed
branch head (which includes IMP-527 `daf0e9ea`) with the exact weights,
`/tmp`/local SSD model directory and the shared host lock (one heavy/GPU job
per Mac; never stop oMLX or a live provider). Record the report under
`benchmarks/reports/`; include the host chip, weights manifest SHA-256,
commit SHA, load/pins, and whether the resident provider made the run contended
(`--allow-busy` labels it contended). The recorded minimal report above shows
certified ratios below 1.0 (0.745 on `greedy-r2`, 0.715 on `temp-r1`), so no
TPS gain is claimed and all switches stay off by default. The same harness can
be pointed at the production 4-bit directory as an expected-ineligible no-op
check (receipt shows bits 4 / support false / zero offers / baseline-identical
tokens); that check does not change the no-benefit scope statement.
