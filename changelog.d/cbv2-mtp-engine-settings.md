### CBv2 MTP: two process switches can be set per engine

- `CBv2MTPConfig.countsPlainEmissions` and `CBv2MTPConfig.defersRecurrentCommits`
  set plain-token accounting and deferred recurrent commits for one engine.
  Both default to nil, which follows the process switches
  `DARKBLOOM_CBV2_MTP_ACCOUNTING` and `DARKBLOOM_MTP_DEFER_RECURRENT_COMMIT` as
  before. `CBv2MTPMetrics.countsPlainEmissions` says whether an engine counts
  them. A process that serves several models can now turn them on for one of
  them. Neither changes tokens.
