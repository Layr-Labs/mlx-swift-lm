### CBv2 MTP: default-off verify-width depth planner

- `DARKBLOOM_CBV2_MTP_VERIFY_WIDTH_PLANNER=1` (off by default) replaces the
  stateful marginal depth policy's selection with an explicit physical
  verify-width cost ledger: a plan's target work is
  `draftRows * (depth + 1) + fixedRows` decode columns, and measured round
  costs are keyed by that exact width instead of a power-of-two decode-row
  bucket. Expected committed tokens (per-row or common-width commits, with
  the existing top-two margin cap) are scored against measured, interpolated
  and bounded frontier-probe widths. Unset or any other value runs the parent
  `marginalDepth` / `batchMarginalDepth` paths unchanged. Tokens are unchanged
  at every depth because verification stays target-authoritative.
- Tests: `CBv2MTPVerifyWidthPlannerTests` (pure ledger/planner, driver switch
  wiring, and deterministic verify-width replay trace
  `tools/fixtures/mtp-verify-width-replay.json`).
