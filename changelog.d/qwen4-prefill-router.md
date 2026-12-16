### Qwen4 prompt-window router fusion (opt-in)

- **Default-off opt-in `DARKBLOOM_QWEN4_ROUTER_PREFILL=1`**:
  `Qwen4ExpPrefillRouter.route` (used by `Qwen4ExpSparseMoePrefill` for A3B
  prompt windows) and wider rows in `Qwen35SparseMoeBlock.forwardBody` take
  the existing exact `qwen4_a3b_softmax_top8_bf16_exact` kernel instead of
  `MLX.softmax(..., precise: true)` plus the stock `argPartition` / slice /
  `takeAlong` / sum / divide route. The router's precise softmax and top-8
  finalizer run in one launch per MoE layer per prompt chunk, with the same
  ids, order and BF16 scores bit for bit.
- Default (unset or any value other than exact `1`) keeps the parent route
  unchanged; `DARKBLOOM_QWEN4_FUSED_ROUTER=0` still disables the fused lane.
  No numeric, token or cache/checkpoint identity change; SDK-only (no
  provider forwarding yet).
- Tests: `Qwen4PrefillRouterTests` (switch parse, default-off rollback,
  wide-row parity through 4,096 rows including quarter-grid ties, constants,
  boundary ties, shape and feature-ran counter, decode-lane isolation, kill
  switch, prefill dispatch wiring). Hardware throughput and M5 qualification
  remain **UNRUN**; see `docs/qwen4/prefill-router.md`.
