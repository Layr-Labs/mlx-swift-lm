### MTP draft/verify: exact verify-width depth learning and early stateless draft submission

Both changes are default-off process switches; unset or `0` runs the parent path
unchanged, and every depth still verifies target-authoritatively so emitted
tokens are unchanged.

- **Exact verify-width depth learning** (`DARKBLOOM_CBV2_MTP_WIDTH_LEARNING=1`):
  the depth controller and marginal policy key costs, conditional acceptance,
  committed baselines and raw cost estimators by the exact planned decode rows
  instead of the power-of-two bucket. Three- and four-row plans previously
  shared bucket 4, mixing a wider verify window's cost and acceptance into the
  narrower width's curve; the opt-in keeps each width's curve separate. Fixed-depth
  plans bypass learned state, and non-drafting neighbor rows count as planned
  decode rows.
- **Early draft-step submission for stateless drafters**
  (`DARKBLOOM_CBV2_MTP_EARLY_DRAFTS=1`): when a stateless drafter already opts
  into early draft submission (`supportsEarlyDraftSubmission`), every chained
  draft step is submitted as soon as its graph is built, not just step zero, so
  the GPU drafts step k while the host builds step k + 1 and the target
  verification window. Draft graphs and emitted tokens are unchanged; only
  submission timing differs. Stateful drafters keep their own
  `submitsEveryDraftStepEarly` opt-in.
