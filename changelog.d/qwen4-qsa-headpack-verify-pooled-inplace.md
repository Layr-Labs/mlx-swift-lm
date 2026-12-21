### Qwen4 headpack M=2..8 and pooled-bank in-place append (default OFF)

- Extends `DARKBLOOM_QWEN4_QSA_HEADPACK_SCORE=32|64` from `queryTokens == 1`
  to `queryTokens` 1..8 so MTP verify windows use the coalesced head-packed
  wide-selector score kernel. Pairs of query rows share one 8-row MMA chain
  (rows 0..3 query 2p heads, rows 4..7 query 2p+1 heads, zero past M), with the
  same MMA chain, head-order ReLU sum, mask and scale as the stock wide kernel;
  standalone Metal harness 608 cases (M 1..8, half/bf16, blocks 1..75,001)
  matched the stock kernel bit-for-bit. The standalone harness is reference
  evidence on H0 M3 Ultra only, not production-weights/all-shapes/ties/overflow
  proof; enabling or claiming exactness requires production-weights locked
  OFF/ON canonical parity (including M=7) or the Section-1 L1 gate >=32,768
  tokens, plus the default-OFF rollback. Unset/off keeps the stock wide path.
- Adds `DARKBLOOM_QWEN4_QSA_POOLED_INPLACE` (default OFF, `qwen4_moe` on M5
  family only): incremental decode and MTP verify windows append completed
  pooled index blocks in place into the retained capacity bank through a
  `mutableInputs` Metal kernel and a `depends` fence, replacing the
  slice-update copy with the same bytes. Falls back to the stock copy on
  growth, guard or load-time self-check mismatch; prefill chunks, other model
  types/chips and OFF leave `extend` on the parent path with no precheck, lock
  or allocation.
- Forwarded by the LaunchAgent at any non-empty value; docs
  `qwen4-kill-switches.md` and `docs/reference/configuration.md` updated.
  Tests: `Qwen4ExpW11BTaperTests` (parser/scope, M=1..8 bit parity, in-place
  copy parity, chained/rewritten-frontier parity, fallback guards).
