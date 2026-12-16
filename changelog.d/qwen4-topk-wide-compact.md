### Qwen4 opt-in wide compact legacy top-512

- **Default-off opt-in `DARKBLOOM_QWEN4_QSA_TOPK_WIDE_COMPACT=1`**:
  `Qwen4ExpNativeIndexer.topKIndices` (parent/legacy order, `v2: false`)
  takes a 1,024-thread register-cached 3-pass 11-bit coalesced radix kernel
  for rows of at most 8,192 blocks (32K tokens at ratio 4). It reads each
  score row once instead of the compact parent kernel's four times, then
  reverses its ascending bitonic sort into the parent kernel's strictly
  descending uint32 order. The selected set, `(key desc, index desc)` tie
  rule, and output arrays match the parent compact kernel bit for bit.
- Unset, any value other than exact `1`, `DARKBLOOM_QWEN4_QSA_TOPK_COMPACT=0`,
  `v2: true`, and rows wider than 8,192 blocks all keep the parent kernels
  unchanged. Exact rollback: unset the switch (no new kernel launch, no
  cache or checkpoint identity change; tokens are identical either way).
- Tests: `Qwen4TopKWideCompactTests` (switch, flag interactions, parent and
  host-order parity across ties/specials/masked rows, feature-ran counter,
  decode selection parity, opt-in bench).
- Hardware parity, throughput, and qualification remain **UNRUN on M5
  Ultra/M5 Max**; see `docs/qwen4/topk-wide-compact.md` for the plan.
