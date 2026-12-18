### Qwen 3.5 family: decode rows can speculate together (opt-in)

- Until now only one Qwen 3.5-family decode row speculated per step; beside
  another decode row, every row decoded without drafts. A cohort of up to
  `Qwen35InlineMTPAssistant.speculativeBatchLimit` rows (1 to 8) can now draft
  and verify together: each row drafts on its own history, one captured
  `[B, 1 + k]` verification scores every row's window, and each row commits its
  own accepted prefix. Loading takes the limit from `DARKBLOOM_QWEN_MTP_MAX_BATCH`
  (an integer 1 to 8; any other set value is 1), else 1, which keeps the earlier
  single-row path. Only plain rectangular verification of a standard inline
  assistant forms cohorts. Cohorts are distribution-exact, not row-identical to
  a lone row. Tests: `Qwen35MTPCohortTests`, `Qwen35MTPCohortRowsTests`.
- Engine: `CBv2MTPRequestStatefulDrafter.draftRowsStep` (default nil) builds a
  cohort's draft steps as shared launches, and
  `CBv2MTPDrafter.verifySortMinimumAssignments` (default nil) sets the expert-sort
  threshold inside a cohort's verify windows (`SwitchGLUSortScope`). A lone
  speculating row keeps the target's threshold. New metrics: `batchedDraftSteps`,
  `rowWidthSplitSteps`.
- Switches, read once per process: `DARKBLOOM_QWEN_MTP_ROW_WIDTHS=0` commits
  one common width, `DARKBLOOM_QWEN_MTP_COHORT_DRAFTS=0` drafts row by row, and
  `DARKBLOOM_QWEN_MTP_VERIFY_SORT_MIN` sets the cohort sort threshold (256; `0`
  keeps the target's). `DARKBLOOM_QWEN_MTP_EARLY_DRAFTS=1` is a measurement
  switch. `DARKBLOOM_QWEN_MTP_BATCHED_ATTENTION` remains opt-in (default off;
  `1`, `true`, `yes` or `on` enables the batched paged verify passes).
