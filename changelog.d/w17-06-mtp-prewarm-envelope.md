### Qwen4 MTP verify-envelope prewarm (opt-in)

- Adds a default-OFF, scope-gated load-time warm-up extension,
  `DARKBLOOM_QWEN4_MTP_PREWARM_ENVELOPE` (trimmed `1`, `true`, `yes` or `on`;
  other values and unset stay off). On a verified M5 Ultra
  (`applegpu_g17d`) exact multirow `qwen4_moe` target it warms every
  `(decodeRows, width)` shape of the W15-07 verify envelope (`width <= 6`,
  `decodeRows * width <= 16`: widths 6, 6, 5, 4 for 1–4 decode rows) that the
  parent warm-ups miss: target GDN fused steps beyond batch 1–2 / steps 1–4,
  PLE, MoE and hyper-connection solo/folded windows, `CBv2TopTwo` at 3–4 rows,
  and the MTP module forward with cohort acceptance at widths 5/6 (solo widths
  5/6 on exact multirow even with cohorts off; cohort-bank shapes only where
  cohorts exist). Warm-up
  only: draft, verify and token values are unchanged; other model types, chips,
  values and unset execute no envelope branch and leave the parent warm-ups
  byte-identical (`DARKBLOOM_QWEN4_PREPARE_MTP_KERNELS=0` still skips all
  warm-ups). On, the load-time `[qwen4-mtp-prepare]` stderr lines append
  `envelope=on rows=1...N widths=... shapes=...`, and
  `Qwen4ExpMTPPrewarmInvocation` counts warmed shapes per subsystem.
- Provider LaunchAgent forwarding sends any non-empty value of the switch to
  the installed service (`LaunchAgent.inferencePassthroughEnvKeys`,
  passthrough-only); `docs/qwen4-kill-switches.md` and
  `docs/reference/configuration.md` record it. Tests:
  `Qwen4ExpMTPPrewarmTests` (parser, scope and architecture gate, width/shape
  and extra-shape tables, folded token rows), `Qwen4ExpMTPPrefoldTests`
  (`envelopeWarmupsLeaveDraftsUnchangedAndCountTheirShapes`, GPU fixture
  parity/activation), `W17MTPPrewarmForwardingTests` (LaunchAgent forwarding,
  near-name rejection and default OFF reachability).
