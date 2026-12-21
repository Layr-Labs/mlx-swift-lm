### Qwen4 QSA head-packed decode score + pooled-key overlay (both default OFF)

- Adds `DARKBLOOM_QWEN4_QSA_HEADPACK_SCORE=32|64` (also `1`/`true`/`yes`/`on`
  for 32; profiling aliases `W7F_SCORE_HEADPACK4=1`, `W7F_SCORE_HEADPACK4_64=1`),
  a head-packed indexer score kernel for `queryTokens` 1..8 (decode and MTP
  verify): each query pair packs its four heads into MMA rows 0..3 (query 2p)
  and 4..7 (query 2p+1, zero past M), pooled key rows are staged into
  threadgroup memory with coalesced `uint4` loads (BN=32/SGS=4 or BN=64/SGS=8),
  and the same MMA chain, head-order ReLU sum, mask and scale preserve every
  score bit. Unset/off keeps the stock wide kernel; non-v2 paths are untouched.
- Adds `DARKBLOOM_QWEN4_QSA_POOLED_OVERLAY=1` (alias `W7F_POOLED_OVERLAY=1`),
  active only with `DARKBLOOM_QWEN4_QSA_HEADPACK_SCORE=32`: plain B1 compact
  decode appends completed pooled blocks to a 256-block overlay instead of
  writing into the capacity-sized base bank, and the head-packed overlay score
  kernel reads base plus overlay. Incompatible paths (non-v2, packed score,
  Steel/native fallback, batched deferral, MTP verify) clear the overlay and
  use the original incremental bank; score-resolution fallbacks merge base plus
  overlay so no block is dropped. Flushes into the grown base bank past 256 new
  blocks. Default OFF executes no overlay state, lock or key lookup.
- Adds profiling-only default-OFF attribution switches
  `DARKBLOOM_QWEN4_QSA_DIAG_{SKIP_SELECTOR,SKIP_SCORE,SKIP_TOPK,SKIP_ATTEND,GATHER_PIN,TOPK_PARTS,TOPK_SINGLE}`
  (not parity paths). All keys are forwarded by the LaunchAgent at any
  non-empty value; docs/qwen4-kill-switches.md and docs/reference/configuration.md
  record them. Tests: `Qwen4ExpHeadpackScoreTests` (parser/default off, bit-exact
  stock wide across ragged/masked tails and both activation dtypes, strided
  queries, multi-row/non-v2 fallback), `Qwen4ExpPooledOverlayTests` (parser and
  bit-exact base+overlay score parity), `KillSwitchForwardingTests` and
  `SDKOptInSpeedSwitchesTests` (forwarding and default-OFF reachability).
