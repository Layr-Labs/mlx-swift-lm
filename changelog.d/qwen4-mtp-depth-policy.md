### Qwen4 MTP depth policy (opt-in)

- Adds a default-OFF policy lever, `DARKBLOOM_QWEN4_MTP_DEPTH_POLICY`
  (trimmed, case-insensitive `1`/`true`/`yes`/`on`, read once per process;
  every other value or unset stays off). On Apple M5, M5 Pro, M5 Max and
  M5 Ultra `qwen4_moe`/`qwen4_moe_text` targets it caps draft depth by planned
  decode rows: one row at two drafts (the default width gate still chooses one
  or two), two to four rows at one draft per row, and five or more rows plain,
  so every verify window fits at most eight token rows and width three. The
  policy's cohort row cap is five while on unless the operator sets
  `DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS` explicitly: it supersedes only the
  provider-injected default `2` named in `DARKBLOOM_SDK_DEFAULTS_INJECTED`
  (while its value is still `2`), so three- and four-row plans still draft at
  depth one instead of being held plain by the provider default; an explicit
  operator value is respected. `DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH` and
  `DARKBLOOM_QWEN4_MTP_COHORT_ROW_BUDGET` still combine by the tighter value.
  Narrowed rounds record their executed depth so the controller samples the
  executed depth and stops exploring an unexecutable planned depth; the policy
  width cap trims the marginal offer only in the on state, and the policy
  bundles batched sparse verify widths 2-6 on M5 Ultra's verified architecture
  without `DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH`. Other models, other chips and
  the off state keep the parent path unchanged (policy-off marginal offers keep
  `config.maxDraftTokens` even with cohort caps set); policy only (tokens are
  the target's at any depth).
- Provider LaunchAgent forwarding sends any non-empty value of the switch to
  the installed service (`LaunchAgent.inferencePassthroughEnvKeys`);
  `docs/qwen4-kill-switches.md`, `docs/reference/configuration.md` and the
  Qwen4 support reference record it. Tests:
  `Qwen4ExpMTPDepthPolicyTests` (parser, scope, row table, cap combination,
  injected-default vs explicit operator row-cap precedence, sparse-verify
  gating), `CBv2MTPDepthControllerTests`
  (`narrowedPlannedDepthIsSkippedOnlyWithExecutedDepthRecording`,
  `narrowedMeasurementRecordsExecutedDepthOnlyWhenDrafterOptsIn`,
  `policyOffMarginalOfferKeepsParentWidthUnderCohortCaps`),
  `KillSwitchForwardingTests` and `SDKOptInSpeedSwitchesTests` (forwarding,
  near-name rejection and default OFF reachability).
