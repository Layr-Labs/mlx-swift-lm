### Qwen4 QSA selector refresh opt-in (L1 numeric, default off)

- New default-OFF L1 numeric switch `DARKBLOOM_QWEN4_QSA_SELECT_REFRESH`
  (trimmed integer; only exact `2` enables it, unset/`1`/other keeps the
  parent refresh-every-step selection). Scoped to exact `qwen4_moe` /
  `qwen4_moe_text` on the Apple M5 family with the compact decode selector
  active, width 1...6 (width-1 plain decode and compact verify windows).
- At stride 2 the first window computes the exact selector, the next reuses
  that window's ascending selected blocks for one step, and the third
  recomputes, halving the selector score scan and top-k launches (the
  context-linear QSA selector terms). Reused steps are one-step stale; tokens
  are not guaranteed identical to the parent.
- State is per QSA layer cache object and forward-only: a non-successor
  offset, width, block count or selection shape, an owner change, or
  `Qwen4ExpPooledIndex.reconcileCommittedFrontier` seeing a rewind clears the
  entry and recomputes. Power-of-two `[qwen4-qsa-select-refresh]` stderr
  receipts report fresh/reused/invalidated counters.
- Batched sparse deferral (stage A and stage B) keeps the parent selection;
  stage B returns before selection and stage A's deferral gate disables
  refresh before `gatherAndDefer`.
- Off/default path is the parent path byte for byte and runs no state, lock,
  key lookup or counter. The LaunchAgent forwards the key at any non-empty
  value. Promotion requires the W16-05 `refresh2` L1 quality gate (canonical
  v4 plus pre-registered extended 131K/300K plan), G7 static/quality review,
  runtime rollback/trim/prefix evidence and locked OFF/ON ABBA speed; no GPU
  receipt yet.
- Tests: `Qwen4ExpSelectorRefreshTests` (Unit parser and model/chip/width
  scope) and `Qwen4ExpSelectorRefreshStateTests` (Kernel stride, successor
  guards, weak-owner cleanup, rewind invalidation and counters).
