# Opt-in fair batch formation (`CBv2FairBatchPolicy`)

Status: default-off SDK scheduler option. Last updated: 2026-12-16. No model or
chip enables it implicitly; `SchedulerV2` keeps the parent planning path while
`CBv2SchedulerConfig.fairBatchPolicy` is `nil`.

## Switch and rollback

- Environment: `DARKBLOOM_CBV2_FAIR_BATCH` — `1`, `true`, `yes` or `on`
  (trimmed, any case) selects `CBv2FairBatchPolicy()`; unset or any other value
  leaves the scheduler unchanged. Read once per process into
  `CBv2FairBatchPolicy.environmentDefault`.
- Host config: set `CBv2SchedulerConfig.fairBatchPolicy` explicitly (for a
  scoped model/caller); `nil` is the parent scheduler.
- Rollback: unset the switch or leave the config `nil`. The `fairBatchPolicy`
  property is the only switch; with it `nil`, `SchedulerV2.plan()` does not
  reorder `running`/`waiting`, does not create fair-policy undo state and does
  not touch the new policy accounting. Existing plans, traces and tokens are
  the parent behavior.
- Cache identity: batch order does not change token ids, positions, KV
  geometry or checkpoint ranges, so checkpoints remain layout-compatible with
  the parent scheduler. This SDK change does not alter provider cache
  identity; a host whose own numeric/configuration fingerprint includes
  scheduling switches should include `fairBatchPolicy` (or the environment
  switch) in that fingerprint. Provider LaunchAgent forwarding is a separate
  `d-inf` change; this repository only defines the SDK switch.

## What changes when on

The parent single-budget planner is kept. The policy changes only the order in
which admissible rows are visited:

1. **Decode before prefill.** Eligible running decode rows are planned before
   prefill chunks, preserving their relative order. A deferred block/grid claim
   keeps its existing first-claim slot ahead of both. This prevents a resumed
   prefill (for example after consumer backpressure) from taking the whole step
   budget while a younger decode row receives nothing.
2. **Prefill fair share.** Mid-prefill running rows are ordered by the prompt
   tokens this policy has served them (least first, arrival sequence breaks
   ties). When the budget left by decode rows and the chunk cap can cover only
   part of the active prefills, the next step shortens a different row instead
   of always shortening the same younger prompt. The counters are cleared when
   a row leaves prefill (finishes its prompt, is preempted, or finishes).
3. **Bounded shortest-remaining waiting admission.** Within one priority class,
   waiting rows may move the shortest remaining prompt ahead. A waiter may be
   passed over at most `maxWaitingBypasses` times (default 2); after that it is
   forced to the front and acts as a barrier so no candidate behind it can pass
   it again. Preempted rows, paused rows and rows with unconfirmed samples are
   barriers too and are never bypassed, and priority classes are never crossed.
   A pass is charged whenever the waiting order moves a shorter row ahead of the
   waiter, even if the step admits nothing, so persisted reordering cannot carry
   a waiter past the bound without consuming its budget; a row's counter is
   cleared when it is admitted or leaves waiting.
4. **Single-chunk finishing prompt past a full partial-prefill cap.** When
   `letsFinishingPromptsPassPartialCap` is true (default), a text prompt whose
   whole remaining prompt fits one chunk may pass a full
   `maxConcurrentPartialPrefills` complement, using the parent finishing-lane
   eligibility. This removes head-of-line waiting for short prompts behind a
   long serialized prefill.

Chunk caps, capacity reservation, preemption (lowest priority / youngest),
optimistic advance and rollback remain the parent implementation. With an
exception for the finishing-prompt admission above, the policy only reorders
rows.

## Rollback of an unexecuted plan

`CBv2StepPlan` carries the fair-policy state snapshot from before the plan.
`rollback(_:)` subtracts the plan's optimistic advance first, then restores the
served-token counters (filtered to live mid-prefill rows after the advance is
undone), bypass counters, relative order of `running` rows that remain running,
and waiting relative order together with the parent rollback, except that:

- preemptions are not undone, as in the parent;
- rows admitted from waiting stay in `running` with zero progress, as in the
  parent, and appear after the restored pre-plan running rows;
- a row preempted during the plan keeps its front-of-class waiting position.

## Limits and qualification

- **Projection:** `firstTokenWorkProjection` does not model the fair policy and
  returns `.unbounded(reason: .unsupportedScheduler)`, so first-token deadline
  admission fails closed while the policy is enabled.
- **Token parity:** scheduling order does not change a request's tokens,
  sampling state, positions or KV layout, but batch composition can change and
  co-batched rows can move near-ties. The pure replay harness asserts the
  scheduling-independent token oracle is identical across arms; **real-model
  parity is unrun and is a required gate before enabling on any model/chip**:
  greedy + sampled fixed seeds, plain vs MTP, B=1–4, delayed arrivals, restored
  prefixes, every rollback switch, asserting the policy actually ran, on an
  assigned GPU lane.
- **Speed:** the replay harness reports scheduler-step metrics only (TTFT in
  steps, decode gaps, assigned tokens per step); no wall-clock or GPU
  measurement is claimed. Optimistic advancement means the decoding row's
  completion time inside a mixed step still tracks that step's forward.
- **Model/chip scope:** the policy is shared scheduler code; it stays default
  off and should be enabled only by a qualified caller/model type for a chip
  family after the parity and speed gates above.

## Replay harness

`Tests/MLXLMTests/Unit/Scheduling/CBv2FairBatchReplayHarness.swift` replays
deterministic arrival traces through parent and fair arms on `SchedulerV2`
alone (no MLX arrays, model or Metal library). Scenarios: a short-prompt burst
behind a serialized long prefill, contested prefill budget share, a resumed
prefill beside a decode row, and a seeded mixed Poisson workload. Run:

```sh
CBV2_FAIR_REPLAY_OUT=/tmp/fair-batch-replay.json \
  MLX_ENABLE_TF32=0 taskpolicy -b nice -n 19 swift test --build-system native \
  --jobs 4 --disable-automatic-resolution --filter 'CBv2FairBatchSchedulerTests'
```

The test asserts completion, budget/concurrency invariants, token-sequence
parity across arms and the fairness improvements; the receipt file is written
only when `CBV2_FAIR_REPLAY_OUT` is set.
