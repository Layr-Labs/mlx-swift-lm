### CBv2 prefill/decode budget & priority policy (default OFF) and Q14 slice forwarding

- New default-OFF switches: `DARKBLOOM_CBV2_DECODE_PRIORITY`,
  `DARKBLOOM_CBV2_PREFILL_DECODE_MAX_ROWS` (1...8),
  `DARKBLOOM_CBV2_PREFILL_DECODE_BUDGET` (1...1,000,000 work units) and its
  optional calibration `DARKBLOOM_CBV2_DECODE_FIXED_COST` (41),
  `DARKBLOOM_CBV2_DECODE_ROW_COST` (16) and
  `DARKBLOOM_CBV2_PREFILL_TOKEN_COST` (1), read once per process through one
  `CBv2PrefillDecodePolicy` resolver (cost keys are not read unless the budget
  key is on).
- Decode priority reserves schedulable decode rows' token width before prompt
  work; `PREFILL_DECODE_MAX_ROWS` caps mixed-step prompt rows; the work-token
  bucket accrues `max(0, budget - (fixed + rowCost * verifyRows))` credit per
  plan and admits prompt work only when credit covers the actual chunk (slice
  cost scaled by `prefillSliceLayers / prefillModelLayerCount`). The static
  decode-only hold debt is replaced while the budget is on. Policy only:
  chunk partition and emitted tokens are unchanged. Default OFF executes no
  snapshot, filter, reorder, reserve, credit arithmetic, log or cost lookup;
  unset every switch for the byte-identical parent plan.
- The first-token deadline projection refuses under any of these policy
  switches rather than under-counting holds. Startup logs report only when a
  switch is on.
- Provider LaunchAgent forwarding added for the six policy keys and for the
  Q14 slice keys `DARKBLOOM_QWEN4_PREFILL_SLICE_LAYERS` and
  `DARKBLOOM_QWEN4_PREFILL_SLICE_PENDING_ROWS`; docs updated
  (`qwen4-kill-switches.md`, `configuration.md`). Forwarding/provider tests:
  `KillSwitchForwardingTests`, `SDKOptInSpeedSwitchesTests`; scheduler tests:
  `CBv2PrefillDecodePolicyTests`.
