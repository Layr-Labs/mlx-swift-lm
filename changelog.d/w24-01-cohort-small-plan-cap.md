### Qwen4 MTP small-plan cohort depth cap (opt-in)

- Adds `DARKBLOOM_QWEN4_MTP_COHORT_SMALL_PLAN_CAP` (off by default; an on word
  `1`, `true`, `yes`, `on`, trimmed and case-insensitive) for exact
  `qwen4_moe` / `qwen4_moe_text` targets on the M5 family (`Apple M5`,
  `Apple M5 Pro`, `Apple M5 Max`, `Apple M5 Ultra`): 1-row cohort plans draft
  at most depth 2 and 2-row plans at most depth 1 through the shared
  `cohortMaximumDraftDepth(decodeRows:)` hook, min'd with explicit
  `DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH` and
  `DARKBLOOM_QWEN4_MTP_COHORT_ROW_BUDGET`. Under the opt-in an explicit valid
  depth cap and row budget are also honoured for rows >= 3, including on M5
  Max; off, the aligned parent path (`cohortDepthMinimumRows = 3` guards and
  the W16-02 Ultra production pair) runs byte for byte and raw
  `COHORT_MAX_DEPTH` stays ignored outside that pair.
- Policy only: tokens remain target-authored at any depth; no numeric kernel
  or target cache geometry changes. Unset/off/malformed values and other
  models/chips leave 1-2 rows uncapped. Per-chip H1 parity/timing required
  before promotion (M5 Max its own cell). Read once per process; forwarded by
  the provider LaunchAgent at any non-empty value. Tests:
  `Qwen4ExpMTPSmallPlanCapTests`.
