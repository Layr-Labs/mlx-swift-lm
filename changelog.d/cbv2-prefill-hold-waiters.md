### CBv2 waiter-aware prefill hold suppression (opt-in)

- Adds a default-OFF scheduler lever, `DARKBLOOM_CBV2_PREFILL_HOLD_WAITERS`
  (trimmed non-negative integer 0...64, or `on`/`true`/`yes` for 0, read once
  per process; unset, `off`, negative, above 64 or malformed stays off). While
  a plan assigns prompt work and any schedulable prompt row is still waiting
  (`!isPaused && !cancelRequested && pendingSamples == 0 && remainingTokens >
  0`), the decode-only hold burst owed after that step is capped at
  `min(decodeOnlyStepsOwed, cap)` instead of the full configured hold, so a
  queued prompt is not delayed behind co-resident decoders' hold quantum.
  With no waiter, `layerSlicedPrefillEnabled` or a decode-only plan, the
  existing holds apply. Chunk geometry and tokens are unchanged,
  and the first-token projection still charges the configured holds. The
  switch is separate from `DARKBLOOM_CBV2_MULTI_DECODE_HOLD_CAP`, is forwarded
  to the launchd provider job at any non-empty value, and logs
  `CBv2 prefill hold waiters cap: N steps` at engine start when set.
