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
  full projection. With `_MULTI_ROW=0`, rows>1 offers fall back; with
  `_TEMPERATURE=0`, sampled/mixed offers fall back; with both off and the
  parent gate on, only rows==1 greedy offers certify (via the tightened v2
  proof path). With the parent gate off, nothing runs.
- Tightened math: the softcap envelope is built from the model's own compiled
  softcap closure; the heuristic greedy winner margin is replaced by a strict
  proof-backed comparison using the winner's exact value minus its own slack
  against candidate upper bounds `min(sHi, exact + slack)` (sampled rows add
  the log-score widening and `slack / T` plus the race margin); the exact stage
  has a route guard (`rowCount < qmvVectorLimit(...)` for both vocabulary and
  padded width, and `paddedCount % 64 != 0`) plus an 8-row pad when the padded
  width is a multiple of 64, keeping it off MLX's qmv matrix/NAX split-K routes;
  the candidate union is gathered once and exacted with the same row
  count/layout as the full head.
- Tests: new `Gemma4CertifiedHeadV2Tests` and the opt-in
  `Gemma4CertifiedHeadRealModelV2Tests/testRealModelABBAReceiptV2`; the
  existing `Gemma4CertifiedHeadEquivalenceTests` also builds with
  `import Tokenizers` and the corrected `CBv2SamplingParams` argument order. New
  harness `benchmarks/gemma4-certified-lm-head-v2.sh` with report validator
  `benchmarks/gemma4_report_v2.py` and self-test
  `benchmarks/test_gemma4_report_v2.py` (16 unit tests). M5 measurements
  required before enabling; both sub-switches stay off by default.
