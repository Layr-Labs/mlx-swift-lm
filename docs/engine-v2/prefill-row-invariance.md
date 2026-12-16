# Prefill-row invariance: chunk-invariant exact prefix reuse (opt-in)

Last updated: 2026-12-16

## What it does

A prompt's outputs depend on how the scheduler cuts it into prefill chunks: 4-bit
products and head-dim 256 attention take different routes at short row counts.
`CBv2PrefillRowInvariance` gates, per model family, building each `.prefill`
forward inside MLX's per-thread prefill-row scope (`GPU.withPrefillRowInvariance`,
Layr-Labs/mlx-swift#78 on Layr-Labs/mlx#71):

- quantized `x @ w.T` products of two or more rows split K as a product of the
  reference rows would (at least 4,096, or the engine's longest chunk:
  `max(4096, prefillChunkSize, soloPrefillStripeTokens)`);
- head-dim 256 causal attention on NAX takes the fused kernel from 16 queries
  (MLX's unscoped threshold is 1,024). `CBv2AttentionV1.mlxFusesCausalAttention`
  mirrors the same scope.

Paged prompt attention already blocks queries in 128s from the chunk start, so
a prompt then has the same bits however it is cut on multiples of 128, and a
prefix restored at such a position continues a cold run bit for bit. The
canonical prefill grid of the earlier turn-continuation stack is not needed and
is not carried here.

## Switch and rollback

| | |
|---|---|
| Environment switch | `DARKBLOOM_CBV2_PREFILL_ROW_INVARIANCE` (`1/on/true/yes` on for qualified families; `0/off/false/no` off; anything else keeps `defaultOn`) |
| Default | Off (`defaultOn` is empty; `qualified` = `[.qwen35Dense]`) |
| Rollback | Unset or `0`: the engine never opens a scope, `prefillRowInvarianceRows == 0`, and no new code runs (no prechecks or warm-ups). |
| Scope | Dense Qwen 3.5 text models only: `Qwen35Model` / `Qwen35TextModel` with `numExperts == 0` (Qwen 3.5 9B, Qwen 3.8 27B). `Qwen35MoEModel`, `PrismHadamardQwen35TextModel`, Gemma 4, Qwen 4 and every other model return no family and run the parent path unchanged. |
| Identity | The key starts with `DARKBLOOM_CBV2_`, so the provider's complete-checkpoint `numericsFingerprint` filter includes it. `CBv2PrefillRowInvariance.cacheIdentityToken(rows:)` gives the matching token (`prefill-row-invariance=off` or `prefill-row-invariance=v1:rows=N`) for process-local cache identities, and `EngineV2` appends it to the in-memory hybrid prefix cache `buildID` through `scopedHybridConfig(_:rows:)` when the scope is on (config unchanged when off). |

The dependency pin moves `Layr-Labs/mlx-swift` from `c633d221` to `6e3f4415`
(head of draft Layr-Labs/mlx-swift#78, whose `Source/Cmlx/mlx` pin points at
Layr-Labs/mlx#71 `5d7fbfa0`). Ops built outside the scope, and with the switch
off, keep their parent routes by construction of #71/#78; the pin only adds
the thread-local accessor and the build-time capture.

## Where the hook sits

`EngineLoopV2.checkedModelForward(phase:)` wraps every forward built with
`phase == .prefill` in the scope, keyed on `prefillRowInvarianceRows`
(`CBv2PrefillRowInvariance.engineRows(model:config:)` at engine init). This
covers per-request prompt chunks, packed prompt chunks, one-token final
prompt chunks in a decode-shaped batch whose rows are all prompt rows, and
MTP prompt (`prefill`) forwards. Decode rows, `.mixedFrontier` steps (a
decode-shaped batch holding both prompt and decode rows), `.mtpVerification`,
drafts and warm-ups stay outside the scope. `NativeBlockEngine` and the
MLXVLM Qwen 3.5 path do not open the scope.

Paged attention is unchanged (the absolute-128-query-block variant was dropped:
a partial first block still rounded differently).

Configuration guards when the scope is on: `prefillChunkSize` and a positive
`soloPrefillStripeTokens` must be multiples of 128 (`validChunkConfiguration`;
otherwise `engineRows` is 0 and the scope stays off), and T4 prompt-end
sub-block capture is refused when the prompt end is not on the 128-token grid
(`allowsPromptEndSubBlock`). Dynamic scheduler cuts shorter than the configured
chunk (mixed-step budget/quota or KV headroom, e.g. a 3,996-token remainder)
can still land off the 128 grid: off-grid cuts differ on GPUs without neural
accelerators, so qualification under concurrent load or scheduler cut
alignment is required before enabling anything beyond the quiet-host proof.

## Evidence ledger

Measured proof (dense Qwen 3.5 9B unless noted, in-memory hybrid prefix bank on
paged storage, production geometry 512-token chunks / 4,096-token solo stripe /
checkpoints near each prompt end, 12 recorded conversations):

- Research binary with process-wide MLX routes: 268/268 follow-ups and 17/17
  first turns bit-equal to a cold no-cache engine across both GPUs (M5 Max
  205/205 + 12/12, M3 Ultra 63/63 + 5/5), against stock 69/268 + 1/17 (stock
  already gives 10.31x/8.16x M5, 7.83x/6.70x M3: the speed is prefix reuse).
  Median of per-turn cold/bank TTFT ratios 11.07x on M5 Max / 7.81x on M3
  Ultra (ratio of medians 13.08x/10.92x); summed per-turn TTFT ratio 8.22x /
  6.68x. Equality is over 8 greedy tokens + per-step top-20 log-prob bits
  (B=1, MTP off). Source: `local-research/2026-11-11-m5-fixed-route/FINDINGS.md`
  §22.58–22.60, `results/reuse-*`, and independent V10-PROVE recompute.
- PR stack binary (this code shape, `DARKBLOOM_PREFILL_ROW_INVARIANCE=1` on the
  old name): M3 Ultra reuse proof 63/63 + 5/5, 7.76x median / 6.69x summed
  TTFT; M3 bits census for 9B (all 128-aligned partitions equal today's
  4,096-row digest) and 27B (bits-only, 2 prompts, 5 partitions, 1 sample/arm;
  no 27B reuse proof); switch `0` equals stock on every partition.
- Cold cost (M3 Ultra, clean PR-binary pass, medians; old "+0.0–0.5%" claim is
  disproven): 6,000-token stripes +0.04%, 512/640 0.0%, 256 chunks +0.5%;
  2,779 stripes 0.0%, 256 chunks +1.7%. No measurable cost on the noisy M5 Max
  research timing; M5 PR timing and contexts >8K unmeasured.
- Denser checkpoints (M3 Ultra, sessions 0-2, separate baseline run):
  256-token checkpoints 40/40 exact, median first token 0.71 s vs 0.84 s,
  summed-TTFT speedup 7.53x vs 6.78x (+11%). Stock gives 3/40.

Not re-measured in this port, and gaps found during review:

- The M5 Max PR-binary raw outputs are not present locally (only the FINDINGS
  §22.60 summary table); the M5 11.1x/205/205 number is the research binary.
- Gemma 4 26B QAT is **not qualified**: the 6,000-token prompt moved today's
  4,096-row digest (`4a6d…` to `f590…`), a 112-row tail still differs (expert
  `gather_qmm`, narrow 128-expert router K-split, row-specific fused paths are
  candidates). Qwen 4 was never in a census. Both return no family here.
- One-row products keep `qmv` and attention with eight or fewer queries keeps
  the vector kernels; NAX chunks of 9-15 queries stay composed and NAX rows up
  to 32 use `qmm_nax` (untested equivalence). A final prompt tail of one token
  (or under 16 tokens on a NAX GPU) is therefore not chunk-invariant; restored
  prefixes should leave at least 16 suffix tokens on NAX (at least 2 on other
  GPUs) or end on the checkpoint.
- Cuts off the 128-token grid differ on GPUs without neural accelerators.
- MTP prompt forwards are inside the scope; plain-vs-MTP parity is not yet
  measured.
- A prompt row computed inside a `.mixedFrontier` decode-shaped batch is not
  scoped; plain vs mixed decode/prefill batch composition needs verification.
- With the scope on, short prompts and tails move from today's bits to the
  long-chunk rounding (owner decision).
- `DARKBLOOM_PREFIX_RECURRENT_PROMPT_END` (T4 prompt-end sub-block capture,
  default off) keeps its own `chunkGrid == nil` rule; with the scope on this
  port additionally refuses a prompt end that is not on the 128-token grid,
  but aligning the final suffix/last-query behavior to the scope is still a
  qualification item before enabling it on any model.
- Durable complete-checkpoint identity is provider-supplied (`numericsFingerprint`
  is a hash, so this library cannot inspect it). The switch must reach the
  provider environment snapshot used to compute the identity (the
  `DARKBLOOM_CBV2_` filter then changes the hash on flip); the engine does not
  rewrite the provider's identity token because manifests and the provider
  store compare identities verbatim.
- The scope hook is per forward and cannot align dynamic scheduler cuts; only
  the configured chunk/stripe sizes are validated here.
- Provider integration needed outside this repo: forward
  `DARKBLOOM_CBV2_PREFILL_ROW_INVARIANCE` through the LaunchAgent registry at
  reviewed values, include `cacheIdentityToken(rows:)` in any provider-owned
  durable cache identity string derived outside the complete-checkpoint
  identity, bump the `libs/mlx-swift-lm` pin, and add the provider
  docs/changelog. The engine already appends the token to the in-memory hybrid
  cache `buildID`; the provider's `PrefixCachePolicy+Hybrid.swift` buildID is
  still a provider-version string.

## Tests

- `Tests/MLXLMTests/CBv2PrefillRowInvarianceTests.swift`: gate table, reference
  rows, environment key/identity token, phase eligibility, dense vs MoE family
  mapping through the steppable adapter, tiny 4-bit dense Qwen 3.5 partitioned
  prefill bit-pattern equality (cuts [128], [256], [128, 256], [128, 128, 128]).
- `Tests/MLXLMTests/Kernel/Cache/CBv2FusedCausalPrefillTests.swift`:
  `routingMirrorFollowsThePrefillRowScope`,
  `pagedChunksOnTheGridKeepTheOneChunkBitsInTheScope`.

Run (one suite at a time, serialized with other Swift/GPU builds on the host):

```sh
MLX_ENABLE_TF32=0 swift test --build-system native --jobs 4 --disable-automatic-resolution \
  --filter 'CBv2PrefillRowInvarianceTests|CBv2FusedCausalPrefill'

MLX_ENABLE_TF32=0 swift test --build-system native --jobs 4 --disable-automatic-resolution \
  --filter 'CBv2PrefillRowInvarianceTests|CBv2PrefillLogitDigestTests|CBv2CompleteCheckpointEngineTests'
```

## Qualification commands (M3 Ultra / M5, bits-only census first)

Use a quiet lab host (never a host running `darkbloom`/`omlx`), one GPU job per
Mac, `taskpolicy -b nice -n 19`, `pgrep -fl "darkbloom|omlx"` empty, and the
guarded bench runner (`BENCH_MLX_CACHE_GB=2`, `BENCH_MLX_MEMORY_GB=40` or 24 on
M5 Max, `--kv-gb 4`, start at >= 60% memory free, watchdog at 48/32 GB
resident). Expected: switch `0` equals the parent digests on every partition;
switch `1` gives one digest for every 128-aligned partition equal to today's
4,096-row digest for long chunks; M3 Ultra median per-turn follow-up TTFT
ratio 7.8x / M5 Max 11.1x with 100% bit-equal follow-ups; cold cost within
noise on stripes and up to +1.7% on all-256 chunks; 256-token checkpoints
+11% summed-TTFT speedup with 40/40 exact.

1. Build `BenchCBv2` from this branch plus the census/reuse probes
   (`DARKBLOOM_CHUNK_CENSUS=1`, `DARKBLOOM_REUSE_PROOF=1`) and run bits-only
   census per partition (4,096 reference, 512, 1,024, 256, 640) for 6,000 and
   2,779-token prompts, 2 repeats, dense Qwen 3.5 9B and 27B.
2. Run the reuse proof on the recorded conversations (cold vs in-memory bank),
   with the switch `0` and `1`, on M3 Ultra then M5 Max.
3. Repeat 1-2 as a bits-only census for Gemma 4 26B QAT (segmented bf16 pool,
   `BENCH_SEGMENTED=1`) and Qwen 4-35B-A3B; do not add a family until all
   128-aligned partitions match.
4. Plain vs MTP parity (L=1..k, B=1-4, natural and forced draft rejection),
   mixed prefill/decode company, prompt-end/hybrid checkpoints, ZDR/memory_only
   zero shared-tier touches, cache identity isolation on flag flip, then cold
   cost ABBA (stock/on/on/stock, first sample dropped) and 256-token checkpoint
   timing.
