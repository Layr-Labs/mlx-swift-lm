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
a prompt cut on multiples of 128 then has the same bits for every chunk, and a
prefix restored at such a position continues a cold run bit for bit. The
scheduler enforces that 128-token cut grid when the scope is on, so the earlier
turn-continuation stack's separate canonical prefill grid is not needed and is
not carried here. The one-row/short-tail exceptions are listed under
[Not qualified or unmeasured](#not-qualified-or-unmeasured).

## Switch and rollback

| | |
|---|---|
| Environment switch | `DARKBLOOM_CBV2_PREFILL_ROW_INVARIANCE` (`1/on/true/yes` on for qualified families; `0/off/false/no` off; anything else keeps `defaultOn`) |
| Default | Off (`defaultOn` is empty; `qualified` = `[.qwen35Dense]`) |
| Rollback | Unset or `0`: the scope never opens (`prefillRowInvarianceRows == 0`), forward routes and scheduler configuration are unchanged, and no scope precheck or warm-up runs. The environment read and the engine-init `enabled(family, environment:)` gate still run; `validChunkConfiguration` is evaluated only after the switch is on and returns 0 rows before that check when off. The reference build still depends on the draft pins below; rollback does not remove the dependency pin. |
| Scope | Architecture-wide dense Qwen 3.5 text models only: every `Qwen35Model` / `Qwen35TextModel` with `numExperts == 0` (any dense Qwen 3.5-family size/config) returns `.qwen35Dense`. Only 9B and 27B were measured, so a census per model file is required before production enablement. `Qwen35MoEModel`, `PrismHadamardQwen35TextModel`, Gemma 4, Qwen 4 and every other model return no family and run the parent path unchanged. |
| Identity | The key starts with `DARKBLOOM_CBV2_`, so the provider's complete-checkpoint `numericsFingerprint` filter includes the environment flip. `CBv2PrefillRowInvariance.identityAdditionalNumerics(rows:)` gives the provider the `additionalNumerics` fragment that also encodes the engine's `rows` (which depends on the scheduler chunk/stripe configuration, not only the environment switch). `cacheIdentityToken(rows:)` is the matching token (`prefill-row-invariance=off` or `prefill-row-invariance=v1:rows=N`). `EngineV2` appends the token to the in-memory hybrid prefix cache `buildID` via `scopedHybridConfig(_:rows:)` (exact token match, so `rows=4096` is not treated as present inside `rows=40960`). That hybrid `buildID` is metadata/provenance only: `CBv2HybridPrefixCache` is process-local per engine and does not key lookups by `buildID`. Complete-checkpoint identity is provider-owned (see below). |

### Dependency pin: stacked on two unmerged draft PRs

`Package.swift` currently pins `Layr-Labs/mlx-swift` to `6e3f4415`, the head of
**draft** `Layr-Labs/mlx-swift#78` ("Draft, not for merge yet"), whose nested
`Source/Cmlx/mlx` pin points at **draft** `Layr-Labs/mlx#71` `5d7fbfa0`
("Draft, not for merge yet"). At review time #71 was dirty/conflicting and 24
commits behind `main` and must be rebased before either PR merges. Do not merge
this branch into a shared base or `main` until #78 and #71 merge and
`Package.swift` and the nested MLX pin are re-pointed to the merged SHA(s).
Ops built outside the scope, and with the switch off, keep their parent routes
by construction of #71/#78, not by an independent re-measurement in this port.
SPM resolution, the Metal library build, and CI for this pin were not run in the
port workspace. Integration into d-inference must bump both `libs/mlx-swift-lm`
and `libs/mlx-swift` (and its nested MLX) together.

## Where the hook sits and how cuts are constrained

`EngineLoopV2.checkedModelForward(phase:)` wraps every forward built with
`phase == .prefill` in the scope, keyed on `prefillRowInvarianceRows`
(`CBv2PrefillRowInvariance.engineRows(model:config:)` at engine init). This
covers per-request prompt chunks, packed prompt chunks, one-token final prompt
chunks in a decode-shaped batch whose rows are all prompt rows, and MTP prompt
(`prefill`) forwards, including drafter prompt forwards that use `.prefill`.
Decode rows, `.mixedFrontier` steps (a decode-shaped batch holding both prompt
and decode rows), `.mtpVerification`, drafts that do not use `.prefill`, and
warm-ups stay outside the scope. `NativeBlockEngine` and the MLXVLM Qwen 3.5
path do not open the scope.

### 128-grid prompt cuts

When the scope is on, `EngineV2` (and `EngineLoopV2` itself) sets
`scheduler.promptChunkCutAlignment = CBv2PrefillRowInvariance.promptCutAlignment`
(128). `SchedulerV2.alignedPromptCut` trims every non-final prompt cut in the
running, waiting-admission, and deferred-row paths down to the largest multiple
of 128 before the proposed end. A final chunk that ends at the prompt end is
left untrimmed, and rows carrying multimodal blocks keep their block snapping.
That multimodal exception is **not code-gated**: the family gate is per model
architecture (dense Qwen 3.5 text), so block-bearing/multimodal prompts were not
censused and must be excluded from scoped traffic until a gate/probe qualifies
them; if one runs under the scope, its block-snapped cuts can still be off-grid
and differ on non-NAX GPUs. A prompt row whose aligned cut would be zero waits
for a step with enough budget/quota; it does not arm the multimodal starvation
claim or take an off-grid cut. Reservation shrink-to-plain-chunk fallbacks are
aligned because the validated configured chunk is a multiple of 128.

### Fail-closed configuration guards

`CBv2PrefillRowInvariance.validChunkConfiguration` keeps the scope off (`engineRows`
returns 0) unless every scheduler input that can shorten a cut permits positive
128-grid cuts:

- `prefillChunkSize` and a positive `soloPrefillStripeTokens` must be multiples
  of 128;
- positive `soloPrefillStripeMediaCeiling` and
  `bidirectionalMediaPrefillChunkCeiling` values must be multiples of 128;
- `maxBatchedTokensPerStep` must be at least `128 + 8 * maxConcurrentRequests`
  (a conservative per-decode-row reserve covering one token plus
  `CBv2MTPConfig.testedMaxDraftTokens` = 7 draft tokens, rounded up to 8);
- `mixedStepPrefillTokenCap` (configured or supplied through the provider's
  `DARKBLOOM_CBV2_MIXED_PREFILL_CAP` environment fallback) must be unset or at
  least 128.

An off-grid configured chunk/stripe/media ceiling or cap too small for one grid
cut therefore disables the scope rather than allowing an off-grid non-final
chunk. With the scope on, T4 prompt-end sub-block capture is refused when the
prompt end is not on the 128-token grid (`allowsPromptEndSubBlock`).

### Checkpoint boundary grid guard

`CBv2RecurrentCheckpointGeometry.record` and `isRecurrentBoundary` accept a
`boundaryAlignment`; the engine passes 128 when the scope is on. The old
`position % chunkSize == 0` clause no longer captures a recurrent checkpoint at
an off-grid position: an off-grid position is not a boundary even when an
off-grid cap divides it. The guard is passed through the durable
`CompleteCheckpointCapture.capture` and resident `CBv2HybridPrefixCache.capture`
validation as well. With the scope off (`boundaryAlignment == nil`) the parent
geometry is byte-for-byte unchanged.

## Qualification gates before merge / enablement

The scheduler and geometry guards above are implemented and unit-tested (tests
were not run in the port workspace), but the following GPU qualification is
still required before this opts in on any Mac or production service:

- Bits-only census under concurrency: tight budget, tight mixed quota, mixed
  prefill/decode company, media ceilings, preempt/restore, and company rows
  arriving/departing; every 128-aligned partition must match the reference
  digest and switch `0` must match stock on every partition.
- Plain vs MTP parity for L=1..k and B=1..4, with natural and forced draft
  rejection, restored prefixes, mixed company, and all-prompt multi-row vs
  single-row batches. MTP prompt forwards (including drafter prompt forwards)
  are inside the scope; decode, `.mtpVerification`, `.mixedFrontier` prompt rows
  and drafts outside `.prefill` are not. Mixed-frontier behavior is deliberately
  unscoped today and must be proven equal or kept out of qualified traffic.
- Restored-prefix parity at checkpoint boundaries and prompt ends (including
  T4 prompt-end sub-block capture), plus ZDR/`memoryOnly` zero shared-tier
  touches and cache identity isolation on flag flip.
- The tests in this repo were added/updated but remain unrun: no Swift build,
  SPM resolve, Metal library build, or GPU test run was performed in this port
  workspace.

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
  TTFT. M3 Ultra bits census for 9B (all 128-aligned partitions equal the
  author's 4,096-row digest) and 27B (bits-only, 2 prompts, 5 partitions, 1
  sample/arm; author-reported, not independently re-run; no 27B reuse proof);
  switch `0` equals stock on every partition in that author run.
- Cold cost (M3 Ultra, clean PR-binary pass, medians; the earlier
  "+0.0–0.5%" claim is disproven): 6,000-token stripes +0.04%, 512/640 0.0%,
  256 chunks +0.5%; 2,779 stripes 0.0%, 256 chunks +1.7%. No measurable cost on
  the noisy M5 Max research timing; M5 PR timing and contexts >8K unmeasured.
- Denser checkpoints (M3 Ultra, sessions 0-2, separate baseline run):
  256-token checkpoints 40/40 exact, median first token 0.71 s vs 0.84 s,
  summed-TTFT speedup 7.53x vs 6.78x (+11%). Stock gives 3/40.
- Headline qualification caveat: all reuse/bits results above cover 128-aligned
  partitions and the qualified prompt tails described below; a one-row final
  tail (and NAX tails under 16 tokens) is not chunk-invariant.

Not qualified or unmeasured:

- The M5 Max PR-binary raw outputs are not present locally (only the FINDINGS
  §22.60 summary table); the M5 11.1x/205/205 number is the research binary.
- Gemma 4 26B QAT is **not qualified**: the 6,000-token prompt moved today's
  4,096-row digest (`4a6d…` to `f590…`), a 112-row tail still differs (the
  cause is inferred, candidates are expert `gather_qmm`, narrow 128-expert
  router K-split, and row-specific fused paths; no trace proved it). Qwen 4 has
  zero census evidence and was never in a census. Both return no family here.
- One-row products keep `qmv` and attention with eight or fewer queries keeps
  the vector kernels; NAX chunks of 9-15 queries stay composed, and NAX rows up
  to 32 using `qmm_nax` are untested equivalence (the <=32 bound is inferred
  from the upstream PR description). A final prompt tail of one token (or under
  16 tokens on a NAX GPU) is therefore not chunk-invariant; restored prefixes
  should leave at least 16 suffix tokens on NAX (at least 2 on non-NAX GPUs) or
  end on the checkpoint.
- Cuts off the 128-token grid differ on GPUs without neural accelerators; this
  port now enforces the grid in the scheduler and checkpoint boundary rule, but
  a concurrent-load bits census with tight budget/quota/media/company is still
  unrun.
- MTP prompt forwards are inside the scope, including drafter prompt forwards
  using `.prefill` (`MTPExecution.swift:489,517-523`,
  `MTPRecurrentDecode.swift:12-17,62`); decode/verify are out. Plain-vs-MTP
  parity (L=1..k, B=1..4, natural/forced draft rejection, restored prefixes,
  mixed company, all-prompt multi-row vs single-row) is not measured.
- A prompt row computed inside a `.mixedFrontier` decode-shaped batch is not
  scoped; plain vs mixed decode/prefill batch composition needs verification.
- With the scope on, short prompt chunks and tails move from today's bits to the
  long-chunk rounding (owner decision).
- `DARKBLOOM_PREFIX_RECURRENT_PROMPT_END` (T4 prompt-end sub-block capture,
  default off) keeps its own `chunkGrid == nil` rule; with the scope on this
  port additionally refuses a prompt end that is not on the 128-token grid, but
  aligning the final suffix/last-query behavior to the scope is still a
  qualification item before enabling it on any model.
- Complete-checkpoint identity is provider-owned (`numericsFingerprint` is a
  hash, so this library cannot inspect it). The environment switch enters the
  provider's `DARKBLOOM_CBV2_` filter, but the **rows** value also changes with
  `prefillChunkSize`/`soloPrefillStripeTokens`; the provider must add
  `CBv2PrefillRowInvariance.identityAdditionalNumerics(rows:)` to its
  `additionalNumerics` at complete-checkpoint identity construction
  (`EngineV2SlotFactory+CompletePrefixCache.swift:72-80`), otherwise a
  checkpoint written with one chunk configuration could be restored under
  another. The engine does not rewrite the provider's identity token because
  manifests and the provider store compare identities verbatim.
- The engine's `scopedHybridConfig` append to `CBv2HybridPrefixCache`'s
  `buildID` is metadata only (the cache does not key lookups by `buildID`); it
  is not a substitute for the provider complete-checkpoint identity above.

### Provider / d-inference integration still needed (outside this repo)

- Forward `DARKBLOOM_CBV2_PREFILL_ROW_INVARIANCE` through the LaunchAgent
  registry at exact reviewed values: `LaunchAgent.swift:1130-1151,725-1128`
  allowlist and `Qwen4KillSwitches.swift:352-360` (restoring-only list —
  foreground currently can receive the key while installed service cannot,
  breaking parity). Add tests; document profile drop in
  `ServingPerformanceProfile.swift:153-169` (geometry switches drop served
  profiles; plain kill switches keep them).
- Add the switch to provider config/model-support docs and a changelog; add
  `identityAdditionalNumerics(rows:)` in
  `EngineV2SlotFactory+CompletePrefixCache.swift:72-80` alongside
  `PrefixCachePolicy+CheckpointIdentity.swift:44-59`'s `DARKBLOOM_CBV2_` filter;
  review `PrefixCachePolicy+Hybrid.swift:23-26` buildID provider-version string.
- Bump both `libs/mlx-swift-lm` and `libs/mlx-swift` (and nested MLX) together
  once the draft upstream pins merge; do not enable an installed service until
  #78/#71 merge and provider parity/tests pass.

## Tests

- `Tests/MLXLMTests/CBv2PrefillRowInvarianceTests.swift`: gate table, reference
  rows, exact hybrid identity token/`identityAdditionalNumerics`, phase
  eligibility, fail-closed budget/quota/media ceiling guards, `alignedPromptCut`
  trimming (final tail/multimodal exceptions), scheduler planning under tight
  budget and mixed quota, checkpoint geometry boundary grid guard (normal and
  chunk-grid branches), dense vs MoE/Prism/non-conforming Gemma 4/Qwen 4 family
  mapping, production-shape `quantizedMM` on-scope equality + off-scope route
  control, tiny 4-bit dense Qwen 3.5 partitioned prefill bit-pattern equality,
  and an engine-level scope-on `memoryOnly` ZDR test over hybrid and durable
  checkpoint caches.
- `Tests/MLXLMTests/Kernel/Cache/CBv2FusedCausalPrefillTests.swift`:
  `routingMirrorFollowsThePrefillRowScope`,
  `pagedChunksOnTheGridKeepTheOneChunkBitsInTheScope` (1,280 rows / cuts of
  1,024 and 256, whole-chunk route control, off-NAX unscoped equality, NAX
  short-chunk route difference).
- `Tests/MLXLMTests/CBv2SchedulerTests.swift` and T4 prefix-cache suites remain
  the regression home for the scheduler/geometry parent behavior.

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
   2,779-token prompts, 2 repeats, dense Qwen 3.5 9B and 27B, including tight
   budget/quota/media/company configurations.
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
