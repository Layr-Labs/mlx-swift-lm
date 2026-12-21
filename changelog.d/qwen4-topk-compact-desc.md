### Qwen4 opt-in compact descending legacy top-512

- **Default-off opt-in `DARKBLOOM_QWEN4_QSA_TOPK_COMPACT_DESC=1`**:
  `Qwen4ExpNativeIndexer.topKIndices` (parent/legacy order, `v2: false`)
  takes a 256-thread coalesced 3-pass 11-bit radix kernel (the V2 compact
  source) with its output store reversed into the parent kernel's strictly
  descending uint32 order. The selected set, `(key desc, index desc)` tie
  rule, and output arrays match the parent compact kernel bit for bit.
- Unset, any value other than exact `1`, `DARKBLOOM_QWEN4_QSA_TOPK_COMPACT=0`,
  and `v2: true` all keep the parent kernels unchanged. Exact rollback: unset
  the switch (no new kernel launch, no cache or checkpoint identity change;
  tokens are identical either way).
- Tests: `Qwen4TopKCompactDescTests` (switch, flag interactions, parent and
  host-order parity across ties/specials/masked rows through 32,768 blocks,
  feature-ran counter, decode selection parity, opt-in bench).
- Hardware parity, throughput, and qualification remain **UNRUN on M5
  Ultra/M5 Max**; see `docs/qwen4/topk-compact-desc.md` for the plan and M3
  Ultra lab evidence.
