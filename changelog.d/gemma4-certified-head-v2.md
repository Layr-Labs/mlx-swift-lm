### Gemma 4 certified LM head v2: multi-row and temperature-only rows (default off)

- Extends the default-off Gemma 4 certified LM-head path
  (`DARKBLOOM_GEMMA4_CERTIFIED_HEAD`) with two additional default-off
  sub-switches: `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MULTI_ROW=1` certifies
  decode steps with up to `min(8, safeBatchRows)` rows (safeBatchRows
  reproduces MLX's qmv batch limit for the head geometry/chip and caps at 7 on
  aligned vocabularies 2048...8192; unknown chips stay at one row), and `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_TEMPERATURE=1`
  certifies temperature-only sampled rows and mixed greedy/sampled batches
  through exact log-score bounds `F/T - ln(noise)` with Inkling2's race
  margin, using the sampler's own temperature divisor and noise tensor.
- A step is certified only when every row's proof succeeds; any candidate
  union cap overflow, invalid temperature/noise, non-finite bound, tie,
  containment or margin miss declines the whole step and runs the unchanged
  full projection. With both sub-switches off, only rows == 1 greedy offers can
  certify; `_TEMPERATURE=1` alone enables single-row sampled certification and
  `_MULTI_ROW=1` alone enables multi-row greedy certification. With the parent
  gate off nothing runs.
- Tightened math: the softcap envelope is built from the model's own compiled
  softcap closure; the heuristic greedy winner margin is replaced by a strict
  proof-backed comparison using candidate upper bounds `min(sHi, exact +
  slack)` against `exact - slack` (sampled rows add the log-score widening and
  `slack / T` plus the race margin); the candidate union is gathered once and
  exacted with the same row count/layout as the full head.
- Tests: new `Gemma4CertifiedHeadV2Tests` and the opt-in
  `Gemma4CertifiedHeadRealModelV2Tests/testRealModelABBAReceiptV2`; new
  harness `benchmarks/gemma4-certified-lm-head-v2.sh` with report validator
  `benchmarks/gemma4_report_v2.py` and self-test
  `benchmarks/test_gemma4_report_v2.py`. M5 measurements required before
  enabling; both sub-switches stay off by default.
