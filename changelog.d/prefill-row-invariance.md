### Prompt chunks that round like the reference rows (opt-in, dense Qwen 3.5)

- With `DARKBLOOM_CBV2_PREFILL_ROW_INVARIANCE=1`, the engine builds each prompt
  chunk of a dense Qwen 3.5 model (Qwen 3.5 9B, Qwen 3.8 27B) in MLX's
  prefill-row scope (`GPU.withPrefillRowInvariance`, Layr-Labs/mlx-swift#78 on
  Layr-Labs/mlx#71). Quantized products of a chunk then split K as the engine's
  longest chunk does (at least 4,096 rows); head-dim 256 attention on NAX GPUs
  fuses from 16 queries. A prompt then has the same bits however it is cut on
  multiples of 128, so a prefix restored at such a position continues a cold
  run bit for bit and checkpoints need no canonical prefill grid.
- Off by default. The switch key starts with `DARKBLOOM_CBV2_` so the
  provider's complete-checkpoint `numericsFingerprint` filter includes it;
  `CBv2PrefillRowInvariance.cacheIdentityToken(rows:)` gives providers the
  matching identity fragment for process-local cache identities, and `EngineV2`
  appends it to the in-memory hybrid prefix cache `buildID` when the scope is
  on (`scopedHybridConfig(_:rows:)`; unchanged when off).
  `CBv2PrefillRowInvariance.defaultOn` turns a qualified family on by default
  (empty). Decode rows, mixed decode and prompt steps, MTP verification and
  drafts stay outside the scope; MTP prompt (`prefill`) forwards are inside it.
  Configured `prefillChunkSize` and a positive `soloPrefillStripeTokens` must be
  multiples of 128 or the scope stays off; with the scope on, T4 prompt-end
  sub-block capture is refused at prompt ends off the 128 grid.
- Not covered: one-row products keep `qmv` and attention with eight or fewer
  queries keeps the vector kernels, so a final prompt tail of one token is not
  chunk-invariant, and NAX chunks of 9-15 queries stay composed (restore
  positions should leave at least 16 tokens on NAX or end on the checkpoint).
  Cuts off the 128-token grid differ on GPUs without neural accelerators.
  Long chunks keep today's bits; prompts or prompt tails of 256 rows or fewer
  (M3) or under 1,024 queries / up to 512 rows (M5) move to the long-chunk
  rounding. Gemma 4, Qwen 4 and MoE Qwen 3.5 models are not qualified and run
  the parent path unchanged.
