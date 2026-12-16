### Prompt chunks that round like the reference rows (opt-in, dense Qwen 3.5)

- With `DARKBLOOM_CBV2_PREFILL_ROW_INVARIANCE=1`, the engine builds each prompt
  chunk of a dense Qwen 3.5 model (architecture-wide `numExperts == 0` gate;
  9B and 27B measured, per-model census required before production) in MLX's
  prefill-row scope (`GPU.withPrefillRowInvariance`, Layr-Labs/mlx-swift#78 on
  Layr-Labs/mlx#71). Quantized products of a chunk then split K as the engine's
  longest chunk does (at least 4,096 rows); head-dim 256 attention on NAX GPUs
  fuses from 16 queries. A prompt cut on multiples of 128 then has the same bits
  for every chunk, so a prefix restored at such a position continues a cold run
  bit for bit; no separate canonical turn-continuation prefill grid is carried
  beyond the scheduler's enforced 128-token cut grid. The qualification covers
  128-aligned partitions; one-row products and short NAX tails (under 16
  tokens; 9-15 query chunks stay composed) remain outside the scope.
- Off by default. The switch key starts with `DARKBLOOM_CBV2_` so the
  provider's complete-checkpoint `numericsFingerprint` filter includes it;
  `CBv2PrefillRowInvariance.cacheIdentityToken(rows:)` and
  `identityAdditionalNumerics(rows:)` give providers the matching identity
  fragment, because `rows` also depends on the scheduler chunk/stripe config.
  `EngineV2` appends the token to the in-memory hybrid prefix cache `buildID`
  when the scope is on (`scopedHybridConfig(_:rows:)`, exact token match;
  metadata only, lookups do not key on `buildID`). The provider must pass
  `identityAdditionalNumerics(rows:)` in its complete-checkpoint
  `additionalNumerics`; this library cannot rewrite the provider's identity.
  `CBv2PrefillRowInvariance.defaultOn` turns a qualified family on by default
  (empty). Decode rows, mixed decode and prompt steps, `.mixedFrontier` prompt
  rows, MTP verification and non-prefill drafts stay outside the scope; MTP
  prompt (`prefill`) forwards, including drafter prompt forwards, are inside it.
- While the scope is on, the scheduler trims every non-final prompt cut to the
  128-token grid (running, waiting and deferred paths; final prompt tails are
  allowed; multimodal block rows keep block snapping — this exception is not
  code-gated, so block-bearing prompts are unqualified and must be excluded from
  scoped traffic), and checkpoint geometry
  rejects recurrent capture boundaries off the grid (including the
  `position % chunkSize == 0` clause) in both normal and chunk-grid branches,
  through durable and resident capture validation. Configured chunk sizes, solo
  stripes, positive media ceilings, the step budget (with per-decode-row
  reserve), and the mixed-step quota (including the environment fallback) must
  all permit positive 128-grid cuts or the scope stays off. With the scope on,
  T4 prompt-end sub-block capture is refused at prompt ends off the 128 grid.
- Dependency: `Package.swift` pins draft Layr-Labs/mlx-swift#78 `6e3f4415`,
  whose nested MLX pin is draft Layr-Labs/mlx#71 `5d7fbfa0`. Both upstream PRs
  are marked "Draft, not for merge yet"; do not merge this branch into a shared
  base or `main` until they merge and the pins re-point to merged SHAs. SPM
  resolve, Metal library CI and all GPU qualification (concurrent-load bits
  census, MTP/mixed/restored-prefix parity, ZDR, cold cost) remain unrun on
  this branch.
- Not covered or unqualified: Gemma 4 26B QAT (digest moved; cause inferred),
  Qwen 4 (zero census evidence), MoE Qwen 3.5 and Prism Hadamard models return
  no family and run the parent path unchanged. Prompt tails of one token (and
  NAX under 16 tokens) are not chunk-invariant. Full evidence (corrected V10
  figures: 11.07x/7.81x median per-turn M5/M3, 8.22x/6.68x summed TTFT;
  cold-cost M3 PR-binary 0.0-1.7% on measured shapes) and integration
  follow-ups are in `docs/engine-v2/prefill-row-invariance.md`.
