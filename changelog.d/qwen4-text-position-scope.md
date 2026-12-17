## Qwen4 positioned forwards share one text-position classification

- `DARKBLOOM_QWEN4_DECODE_TEXT_POSITIONS` (default off) now also covers MTP
  verify windows and hoists the batch-one plane-equality check out of each
  Qwen4 full-attention layer: `withQwen4PositionScope` classifies `[1, length]`
  and `[3, 1, length]` positions once per forward
  (`CBv2Qwen4PositionTextScope`), and `canonicalText` reads the verdict without
  `.item` host readbacks. Batched `[B, length]` and `[3, B, length]` positions
  keep their per-row check, and the `[3, B, length]` reshape guard now admits
  only `B == 1`. With the switch off the parent positions and per-layer check
  run unchanged.
