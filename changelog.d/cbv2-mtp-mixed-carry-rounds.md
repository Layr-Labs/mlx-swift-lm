### CBv2 MTP: mixed carry rows keep their round (opt-in)

- A positive-depth MTP plan that held any eligible row without a valid carry
  used to force every row into one synchronized seed step
  (`synchronized_seed`), so one delayed arrival or a restored-prefix row that
  still needed a carry discarded the incumbents' round for that step. With the
  new process opt-in `DARKBLOOM_CBV2_MTP_MIXED_CARRY_ROUNDS=1/true/yes/on`
  (default off; also `CBv2EngineLoopConfig.mtpMixedCarryRounds` for tests),
  a genuinely mixed plan keeps its selected positive depth: carry-ready rows
  verify their round while carry-missing rows decode as seeds in the same
  step. A plan whose eligible rows all lack carries keeps the parent seed
  plan, and a plan whose rows all hold carries never enters the fallback.
- Every emitted token stays target-authoritative: rounds verify
  target-authoritatively and seeds are ordinary hidden-returning decodes.
  Under the switch, a mixed verify+seed step is excluded from the depth
  controller's cost curve (`attachMTPMeasurement` sets `costEligible` false
  when a verify round carries seed rows; the parent predicate is unchanged
  when off), acceptance still learns from each verified row, and the
  finalize path's existing seed and acceptance readbacks cover both kinds of
  row. Counted in `CBv2MTPMetrics.mixedCarryCohortPlans`.
- With the switch off (unset or any other value) the parent synchronized
  seed path runs byte for byte. Tests:
  `CBv2MTPMixedCarryRoundsTests` (switch parsing and decision table) and
  `CBv2QwenMTPIntegrationTests.mixedCarryRowsSeedBesideIncumbentRound`
  (delayed joining row seeds beside an incumbent's round; tokens equal the
  MTP-off baseline with the switch off and on).
