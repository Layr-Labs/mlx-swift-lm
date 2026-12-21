### CBv2 chained decode past deferred waiters (opt-in)

- `CBv2SchedulerConfig.chainPastDeferredWaiters` (default off;
  `DARKBLOOM_CBV2_CHAIN_PAST_DEFERRED_WAITERS` accepts `1`, `true`, `yes` or
  `on`) keeps chained decode on its overlap path when waiting rows cannot be
  admitted this plan: decode-only interleave steps
  (`decodeStepsBetweenPrefillChunks`), a zero `mixedStepPrefillTokenCap`, all
  waiters paused, a cancel-pending or pending-sample head waiter, or decode
  rows filling the step budget. The pure-decode plan is unchanged; only the
  next decode step launches on the previous step's lazy tokens instead of
  breaking the chain for a host-sync finalize. Off: the earlier break. Exact
  rollback: unset or any other value.
  Tests: `CBv2DeferredWaiterChainTests` and
  `CBv2SchedulerLoopTests.testChainedDecodeContinuesPastZeroMixedCapWaiter`.
