### Qwen4 plain long-context decode stack (default OFF)

- Adds `DARKBLOOM_QWEN4_PLAIN_LONGCTX_STACK` (an on word; unset/off restores
  the parent byte for byte). Scoped to `qwen4_moe` / `qwen4_moe_text` on
  Apple M5 Ultra only; other model types, chips and unknown GPU names keep the
  parent path unchanged.
- On, it selects exact plain long-context levers together: the v2 decode
  selector's wide score kernel at BN=8 for plain width-1 decode (explicit
  `DARKBLOOM_QWEN4_QSA_WIDE_BN` 8/16/32 wins), `Qwen4ExpWideSelect` for
  batched sparse rows when `DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE` is unset
  (explicit off wins), and the plain B=1 single-command-buffer schedule when
  `DARKBLOOM_QWEN4_PLAIN_SINGLE_CB` is unset (explicit value wins), with the
  plain decode command-buffer limit raised to 100000 only when
  `DARKBLOOM_QWEN4_DECODE_CB_OPS` is also unset (explicit value wins).
  Headpack score, pooled overlay and pooled-bank in-place append remain
  explicit opt-in A/B keys; the stack never enables pooled in-place (W12E
  measured the in-place arm at 132.91-133.56 vs overlay 145.62-146.31 tok/s
  at 300K).
- Adds `DARKBLOOM_QWEN4_QSA_WIDE_BN` forwarding and docs (8/16 keys per wide
  decode-selector subtile; exact per-key arithmetic; +2–4% on M5 Ultra), and
  an exact `DARKBLOOM_QWEN4_QSA_TOPK_PARTITIONS` (1...32) cap for the
  two-stage radix top-K inside the stack; the top-K and wide-BN helpers take
  the exact model type and the pooled in-place scope gate requires exact
  `qwen4_moe` / `qwen4_moe_text`, so non-matching models are rejected even on
  M5 Ultra. Adds the
  `DARKBLOOM_QWEN4_QSA_SELECTOR_V2` kill switch to the reviewed provider kill
  switches so `0` reaches an installed service and keeps its reviewed serving
  profile.
- Every selected path is bit-exact (same scores, block IDs and tokens); no
  numeric change or cache-state change. Forwarded by the LaunchAgent at any
  non-empty value; setting an opt-in drops that Mac's reviewed serving
  profile.
