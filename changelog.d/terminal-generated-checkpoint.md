### Terminal generated-token prefix checkpoints (opt-in)

- `DARKBLOOM_PREFIX_CHECKPOINT_GENERATED` (`1`, `true`, `yes`, `on`, trimmed
  any case; default off, read once per process) stages a terminal
  complete-checkpoint copy when a plain decode range ends on a 256-token block
  boundary past the prompt. At most two rolling terminal positions stay beside
  prompt retention, and a natural `stop`/`length` donation publishes the full
  confirmed token vector including the last sampled token so the terminal
  position is below `tokens.count` and its block is in the provider's chain
  hash. MTP decode steps stay excluded, and decode-vs-prefill parity, MTP
  assistant continuity and verbatim-render adoption are qualification gates
  before enabling it.
  Tests: `CBv2TerminalGeneratedCheckpointTests`,
  `CBv2CompleteCheckpointEngineTests.testTerminalGeneratedCheckpointPublishesFullConfirmedVectorAndKeepsPromptRetention`.
