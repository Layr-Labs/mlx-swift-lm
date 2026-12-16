### Millisecond warm cache hits for Qwen4-35B-A3B and CBv2 prefix caches

- **Company-invariant demanded checkpoint cuts & bounded `manifestFits`**:
  `SchedulerV2` permits demanded prompt-end and fork-target checkpoint cuts on
  company-invariant grids (`disarmsSoloStripe == true`, e.g. `qwen4_moe`) with
  256-aligned minimum gain, eliminating missed checkpoints on `< 4,096`-token
  prompts and bounding off-grid suffix re-prefill. `CompleteCheckpointCapture`
  checks a conservative bound on qualified A3B/M5 before full JSON/base64 encoding. Packed and
  tight unpacked bounds scan the prefix; only loose unpacked bounds avoid it.
- **L1 RAM ahead of L2 SSD, zero-copy aux staging & retained paged segments**:
  `EngineV2` resolves `hybridPrefixCache` (RAM L1) ahead of
  `completePrefixCache` (SSD L2) whenever L1 matches at least as deeply,
  captures/publishes to both tiers with a retirement barrier, and uses
  leaf-first LRU eviction in `HybridPrefixCache` by default on A3B/M5. On
  that same profile `CompleteCheckpointTransfer` uses `cbv2ZeroFilledPages`
  for aligned auxiliary tensors when `hostZeroedSegments` is enabled, and
  indexed pools can opt into preserving idle cached segments within the
  retained-segment budget (`DARKBLOOM_CBV2_RETAIN_CACHED_PREFIX=1`).
- **Bounded Qwen4 MTP tail checkpoints (`qwen4-hc-residual-tail-v2`) & live
  backlog trim**: `Qwen4ExpInlineMTPAssistant` lowers `qwen4MoEPrimeTokens`
  from 4,096 to 512 (keeping `DARKBLOOM_QWEN4_MTP_PRIME_TOKENS` override),
  trims cold backlogs past the limit during `observeCommittedTarget` (draining
  detached slices through `historyMaintenanceTargets`), versions prefix
  checkpoints to persist only the newest `min(count - 1, tailLimit)` pairs
  (8 MiB vs 3.13 GiB at 200K) with backward-compatible v1 restore, and avoids
  redundant full-history compaction copies.
- **Warm-suffix QSA fast path**: `Qwen4ExpPrefillMirror.admits` refuses mirror
  arming on single/final warm-hit suffix chunks with no live mirror, and
  `Qwen4ExpCompactQSA.attend` tiles short warm-hit suffixes (`L` in `7...64` at
  `offset >= 16_384` where `L * 2051 < offset + L`) in `<= 6`-token compact
  selected-KV micro-batches with zero new Metal kernel variants.
