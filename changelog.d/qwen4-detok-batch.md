### Qwen4 batched multi-token detokenizer push (opt-in)

- `DARKBLOOM_QWEN4_DETOK_BATCH=1` builds Qwen4 engines with
  `CBv2TextDetokenizerFactory(batchPush: true)`: `CBv2TextDetokenizer.push` sends
  a multi-token push (an MTP round emitted without stop strings) to
  `DetokenizerV2.append(contentsOf:)`, which appends the tokens to the current
  segment and decodes it once instead of once per token. Trailing U+FFFD
  holdback, clean-boundary segment restarts, stop-string holdback and flush are
  unchanged; byte-level BPE text is byte-exact with the per-token loop. Off by
  default and Qwen4-scoped (the provider checks QSA layer kinds); every other
  model keeps the per-token loop. Tests: `CBv2DetokenizerBatchTests`.
