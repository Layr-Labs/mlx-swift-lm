### Qwen4 plain B=1 single-command-buffer opt-in (default OFF)

- Adds `DARKBLOOM_QWEN4_PLAIN_SINGLE_CB` (trimmed, case-insensitive
  `1`/`true`/`yes`/`on`; unset or anything else keeps the parent path). For
  plain B=1 decode only, `Qwen4ExpLayerSubmission.plan` returns no per-layer
  early-submission plan, so the width-1 step runs as one final evaluation;
  MTP verify widths 2–6 keep their existing per-layer schedule. The flag is
  parsed once at load into `plainSingleCBProcessEnabled`; when off, `plan`
  does no per-step environment lookup or string parsing.
- When the flag is on and `DARKBLOOM_QWEN4_DECODE_CB_OPS` is unset,
  `Qwen4ExpDecodeCommandBuffers` allows up to 100000 operations per plain
  decode command buffer instead of the default 400. An explicit
  `DARKBLOOM_QWEN4_DECODE_CB_OPS` stays authoritative, and
  `DARKBLOOM_QWEN4_MTP_CB_OPS` is unchanged.
- Scheduling only: the same kernels and arithmetic compute the same tokens.
  Forwarded by the LaunchAgent at any non-empty value; setting it drops the
  Mac's reviewed serving profile (any `DARKBLOOM_QWEN4_` override does).
  Expected small gain (~0.1 ms/token at 4K, ~0.07 ms/token at 300K from the
  global single-CB A/B); not a standalone >=200 tok/s lever.
