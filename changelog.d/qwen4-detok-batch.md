### Qwen4 batched multi-token detokenizer push (opt-in)

- `DARKBLOOM_QWEN4_DETOK_BATCH=1` builds Qwen4 engines with
  `CBv2TextDetokenizerFactory(batchPush: true)`: `CBv2TextDetokenizer.push` sends
  a multi-token push (an MTP round emitted without stop strings) to
  `DetokenizerV2.append(contentsOf:)`, which appends the tokens to the current
  segment and decodes it once instead of once per token. Trailing U+FFFD
  holdback, clean-boundary segment restarts, stop-string holdback and flush are
  unchanged; byte-level BPE text is byte-exact with the per-token loop. Off by
  default and scoped by the provider to `qwen4_moe`/`qwen4_moe_text` only; every
  other model family, including Flash-Next/`qwen4_exp`, keeps the per-token loop.
  Setting `DARKBLOOM_QWEN4_DETOK_BATCH` drops the reviewed serving profile.
  Tests: `CBv2DetokenizerBatchTests`.
