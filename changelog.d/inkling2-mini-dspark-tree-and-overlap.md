### Inkling 2 Mini: exact router, verification and DSpark overlap

The following switches default on for eligible work. Set a switch to `0` and restart to roll it back.

- `DARKBLOOM_INKLING2_GATE_FEW`: reuse weights across 2–8 rows for message-gate down projections and for router logits when the fused selector declines.
- `DARKBLOOM_INKLING2_CERTIFIED_VERIFY` and `DARKBLOOM_CBV2_MTP_CERTIFIED_VERIFY`: rectangular greedy verification. Full logits remain required for diagnostics, policy margins, grammar and logprobs. `DARKBLOOM_CERTIFIED_TOKENS=0` disables certified offers including prefill.
- `DARKBLOOM_INKLING2_ROW_SKIP` and `DARKBLOOM_INKLING2_SIBLING_VERIFY`: device row limits and eligible width-3/4 sibling rounds. Classic, bucketed, partitioned and unsupported KV configurations keep linear verification.
- `DARKBLOOM_INKLING2_POST_VERIFY_OVERLAP`: DSpark post-verify overlap. `DARKBLOOM_CBV2_MTP_POST_VERIFY_SPEC` and `DARKBLOOM_INKLING2_DSPARK_POST_VERIFY_SPEC` control device-outcome speculation separately.

`DARKBLOOM_INKLING2_BURST_STREAK` stays at −1 (fixed-depth policy); zero selects depth 2, positive values allow a depth-3 burst after consecutive accepts. Experimental approximation, shortlist, alternate KV formats, prelaunch, suffix lookup and adaptive depth remain explicit options. Measure load, peak, TTFT and parity with identical settings before rollout.
