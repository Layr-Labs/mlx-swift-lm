### Opt-in fair batch formation for `SchedulerV2`

- **`CBv2FairBatchPolicy` / `DARKBLOOM_CBV2_FAIR_BATCH` (default off):** when
  enabled by the exact on-word or an explicit `CBv2SchedulerConfig.fairBatchPolicy`,
  `SchedulerV2` plans running decode rows before prefill chunks (except an
  existing deferred block/grid claim), shares a contested prefill budget by
  least-served prompt tokens, lets waiting rows in one priority class admit
  the shortest remaining prompt with at most `maxWaitingBypasses` passes before
  the head is forced, and lets a single-chunk finishing text prompt pass a full
  `maxConcurrentPartialPrefills` complement. With the policy nil the parent
  planner runs unchanged; rollback restores the fair accounting (including a
  prefill-completing plan's served tokens), running-relative and waiting order
  after undoing optimistic advance. Bypass counters charge reordering even when
  a step admits nothing and at-bound/protected waiters block candidates behind
  them. First-token work projection fails closed
  under the policy (`unsupportedScheduler`). Pure scheduler tests and a
  deterministic replay harness cover parent parity, decode protection, prefill
  share rotation, bounded bypass/aging/priority, churn/no-admission reorders,
  preemption/rollback, speculation and CPU step-level fairness metrics;
  real-model token parity and speed are unrun qualification gates.
