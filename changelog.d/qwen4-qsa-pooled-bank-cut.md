### Qwen4 pooled-bank SliceUpdate spike: complementary default-OFF switches

- Adds `DARKBLOOM_QWEN4_QSA_POOLED_BANK_KEEP=1` (default OFF): in the non-V2
  pooled path (`DARKBLOOM_QWEN4_INDEX_CAPACITY_V2` off), speculative rollback
  keeps the padded pooled capacity bank and rewinds only
  `qwen4PooledIndexBlocks`, and `Qwen4ExpMTP.trim` keeps raw and pooled
  capacity under the initialized-frontier guard; capacity V2 already retains
  capacity and is unchanged. Avoids storing a slice view and the full
  realloc/copy on the next append after rejected verify columns. Exact values;
  unset/off keeps the original paths.
- Adds `DARKBLOOM_QWEN4_QSA_POOLED_BANK_TIGHT=1` (default OFF): pooled bank
  growth uses the bounded slack rule when capacity V2 is off, reducing a
  non-donated SliceUpdate copy at 300K from ~335 MB to ~194 MB over 10 layers
  (bounded ~75,776 blocks vs unbounded 131,072); capacity V2 is already bounded
  and unchanged. Exact values; only capacity changes.
- Adds `DARKBLOOM_QWEN4_QSA_POOLED_APPEND_EVAL=1` (default OFF, diagnostic
  only): evaluates the appended pooled bank in `Qwen4ExpQSA.extend` (both V2
  and non-V2) before the logical slice view is built, probing the SliceUpdate
  donation blocker. Exact values but may add host overhead; not a throughput
  or parity promotion.
- All three keys are forwarded by `LaunchAgent` at any non-empty value,
  documented in `libs/mlx-swift-lm/docs/qwen4-kill-switches.md` and
