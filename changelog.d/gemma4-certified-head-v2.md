### Gemma 4 certified LM head v2: multi-row and temperature-only rows (default off)

- Extends the default-off Gemma 4 certified LM-head path
  (`DARKBLOOM_GEMMA4_CERTIFIED_HEAD`) with two additional default-off
  sub-switches: `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MULTI_ROW=1` certifies greedy
  decode steps with `2...min(8, safeBatchRows)` rows (`safeBatchRows` mirrors
  MLX's `get_qmv_batch_limit` using `MLX_METAL_GPU_ARCH`/device architecture,
  caps at `min(8, limit - 1)` and at 7 on aligned vocabularies 2048...8192, and returns
  1 on unknown chips or a non-GPU default device); sampled rows still require
  `_TEMPERATURE=1`. `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_TEMPERATURE=1` certifies
  temperature-only sampled rows and mixed greedy/sampled batches through exact
  log-score bounds `F/T - ln(noise)` with Inkling2's race margin, using the
  sampler's own temperature divisor and noise tensor.
- A step is certified only when every row's proof succeeds; any candidate
  union cap overflow, invalid temperature/noise, non-finite bound, tie,
  containment or margin miss declines the whole step and runs the unchanged
  full projection. Mixed batches with rows>1 require `_MULTI_ROW=1` in
  addition to `_TEMPERATURE=1`; with `_MULTI_ROW=0`, rows>1 offers fall back;
  with `_TEMPERATURE=0`, sampled/mixed offers fall back; with both off and the
  parent gate on, only rows==1 greedy offers certify (via the tightened v2
  proof path). With the parent gate off, nothing runs.
- Scope is explicitly 8-bit checkpoints only: production `gemma-4-26b-qat-4bit`
  is affine 4-bit group-64, so gate on reports `cbv2SupportsCertifiedTokens ==
  false`, builds no head, takes zero offers and is a token-identical no-op
  (no production benefit). A synthetic 4-bit negative test asserts
  unsupported/no-op/token parity; v2 receipts now carry `embedding_quantized`,
  `embedding_bits`, `embedding_group_size` and `head_geometry_supported`,
  and the validator accepts a 4-bit expected-ineligible cell only with zero
  offers/steps/builds and baseline-identical tokens.
- Includes T3-LM's IMP-527 test-expectation/4-bit note fix head `daf0e9ea`
  (chained-successor offers and solo-row batch splits are expected; assertions
  are not weakened).
- Tightened math: the softcap envelope is built from the model's own compiled
  softcap closure; the fp32 accumulation coefficient is derived per hidden
  width K (`(K + 64) * 2^-22 / (1 - ...)`) instead of a fixed 1e-3; the
  heuristic greedy winner margin is replaced by a strict proof-backed
  comparison using the winner's exact value minus a bound-consistent slack
  `2 * gamma(K) * ||w_j|| * ||h||` against candidate upper bounds
  `min(sHi, exact + slack)` (sampled rows add the log-score widening and
  `slack / T` plus the race margin); containment tolerance is tightened from
  `1e-4 + 0.002*|v|` to `1e-5`; the exact stage has a route guard
  (`rowCount < qmvVectorLimit(...)` for both vocabulary and padded width, and
  `paddedCount % 64 != 0`) plus an 8-row pad when the padded width is a
  multiple of 64, keeping it off MLX's qmv matrix/NAX split-K routes; the
  candidate union is gathered once and exacted with the same row
  count/layout as the full head. `qmvVectorLimit` mirrors MLX's last-three-
  character architecture parser and caches the architecture per process;
  unknown arch returns 2 (single-row still available, multi-row closed). The
  head requires a GPU default device and row-contiguous hidden, guards rank
  before dim access, and sets `_warmed` only after a successful warm without
  wiping concurrent stats.
- Tests: new `Gemma4CertifiedHeadV2Tests` (deterministic qmv/safeBatch parser
  and cap tests, exact-stage raw-bit equality for rows 1...8 and padded
  layouts, temperature/noise boundaries and zero-hidden tie, multi-row and
  sampled certification, 4-bit ineligible no-op, engine multi-row assertion)
  and the opt-in `Gemma4CertifiedHeadRealModelV2Tests/testRealModelABBAReceiptV2`
  (8-bit must-certify, expected-ineligible 4-bit no-op, embedding fields);
  `Gemma4CertifiedHeadEquivalenceTests` keeps the `import Tokenizers` and
  `CBv2SamplingParams` argument-order fixes and the T3-LM 4-bit negative test.
  New harness `benchmarks/gemma4-certified-lm-head-v2.sh` (optional direct `xctest -XCTest` mode via `DARKBLOOM_XCTEST_BIN`/`DARKBLOOM_XCTEST_BUNDLE` when `swift test --enable-xctest` cannot query xcrun; default configs now
  include `greedy-r8`; simulated 28 cells) with report validator
  `benchmarks/gemma4_report_v2.py` and self-test
  `benchmarks/test_gemma4_report_v2.py` (22 unit tests: complete
  `configs x repeats` ABBA matrices, required matrix keys without KeyError,
  same-repetition baseline equality, expected-ineligible 4-bit no-op,
  embedding geometry consistency, legacy single-row fallback). M5 release
  build/tests/bench and measurements are still pending the shared lane; all
  switches stay off by default and no speedup is claimed.
