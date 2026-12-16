### CBv2 mixed-step single prompt chunk (opt-in)

- `DARKBLOOM_CBV2_MIXED_STEP_SINGLE_PROMPT_CHUNK` (`1`, `true`, `yes` or
  `on`; unset or any other value off) bounds prompt work in a step that also
  carries decode-ready rows to one ordinary text prompt chunk
  (`prefillChunkSize`). A prompt chunk runs whole or waits untouched (no trim,
  no optimistic advance, same queue position). A finishing text prompt that
  would have shared a continuing mid-prefill row's step claims its own step
  first: its chunk runs beside one reserved token for every decode row,
  widened to `decodeRows * (1 + speculationDraftTokenUpperBound)` when a
  speculation planner is set (the claim is dropped if that bound is
  unavailable); other prompt rows wait that step, and the mid-prefill row is
  passed by at most `SchedulerV2.maxFinishingClaimsPerPartialPrefill` claims.
  The claimed chunk is the exact cut the paired plan computed, so prompt chunk
  geometry and per-row arithmetic are unchanged. Pure-prefill plans (no decode
  rows) keep the parent path and drop any armed claim, as do multimodal rows,
  prefix-reuse plans, demanded-checkpoint cuts or continuations, and
  fixed-grid models. Off restores the parent plan byte for byte. The
  first-token deadline projection refuses to forecast under the switch, so
  deadline-constrained submits fail closed (`.deadlineUnreachable`) while it
  is on. Tests: `CBv2MixedStepPromptChunkTests`.
