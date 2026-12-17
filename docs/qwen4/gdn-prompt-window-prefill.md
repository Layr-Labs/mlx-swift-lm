# Qwen4 GDN short prompt-window launch

Last updated: 2026-12-16

`DARKBLOOM_QWEN4_GDN_PREFILL_WINDOW=1` (exact `1`, default off) runs
one-request Qwen4 (`qwen4L2`) Gated DeltaNet prompt windows of 2...16 rows
through one Metal launch, `darkbloom_qwen4_gdn_prompt_window`
(`Qwen4ExpGDNWindowPrefill`), instead of the composed chain.

## Pipeline coverage

| window | path before | path with the switch at exact `1` |
|---|---|---|
| decode, 1 row | `Qwen4ExpGDNFusedStep` / compiled decode step | unchanged |
| prompt, 2...16 rows | input projection, conv + SiLU, L2 q/k + gates, stock recurrence, gated norm, output projection (6 or more launches a layer) | input projection, `Qwen4ExpGDNWindowPrefill`, output projection (3 launches a layer) |
| capture-verify, 2...16 rows | `Qwen4ExpGDNFusedStep` with per-position stacks | unchanged |
| prompt, 17+ rows | `Qwen4ExpGDNPrefill` (prework + blocked/packed recurrence) | unchanged |
| several rows at once | shared `Qwen35GatedDeltaNet.cbv2Recurrent` | unchanged |

The dispatch hook is the Qwen4 decoder layer's single-request prompt branch in
`Qwen4ExpDecoderLayer.cbv2ForwardDeferred` (`Qwen4Exp.swift`), before
`Qwen4ExpGDNPrefill.recurrent`. With the switch off, the hook checks
`Qwen4ExpGDNWindowPrefill.isEnabled` first, so no model check, probe or extra
state lookup runs and the parent chain runs byte for byte.

## What the launch does

One threadgroup per value head (1,024 threads, 32 SIMD groups) runs the same
arithmetic as the composed chain, in the order the existing fused kernels use:

1. conv + SiLU of each position's q, k and v channels with
   `GatedDeltaConvolution`'s float tap accumulation and precise sigmoid;
2. L2 q/k norm with `Qwen4ExpGDNL2QK`'s reduction order and q scale;
3. gates `g` and `beta` with the compiled chain's `LogAddExp`/`Sigmoid`;
4. the recurrence over the window with the stock `gated_delta_step` lane
   layout, Kahan `kv_mem`, `simd_sum` and fp32 state;
5. the gated output norm with `Qwen4ExpGDNGatedNorm`'s arithmetic.

It writes `y [1, S, HV, 128]` (gated-norm output), the final conv state
`[1, 3, C]` and the final recurrent state `[1, HV, 128, 128]` fp32. Unlike the
capture-verify kernel, it does not write a per-position state stack
(`S × HV × 128 × 128 × 4` bytes a layer) or conv stack, and it keeps conv
output, normed q/k, v and gates in threadgroup memory rather than global
buffers.

## Guards

The launch runs only when the switch is exact `1`, the GPU is in
`ResidualRMSNorm.verifiedFamilies`, `Qwen4ExpFusions`, `Qwen4ExpGDNL2QK`
(and gates), `Qwen4ExpGDNGatedNorm`, `Qwen4ExpGDNFusedConvolution` and
`GatedDeltaConvolution` are on, `qkNormalization == .qwen4L2`, conv kernel is 4,
heads are 128-wide, value heads are a multiple of key heads, conv has no bias,
the input projection is not `HadamardQuantizedLinear`, the output gate is
sigmoid, dtype is bfloat16, rows are 2...16 and batch is 1. Otherwise the
parent chain runs. The output projection takes the parent `qwen4AffineLinear`
route: the narrow tile when `qwen4NarrowTile` covers `out_proj`, else the
affine QMM with the parent `qwen4Tile ? true : nil` selection.

## Rollback

Unset `DARKBLOOM_QWEN4_GDN_PREFILL_WINDOW` or set it to any value other than
`1`. No other switch changes. The parent chain is the unmodified code path.

## Evidence and open gates

All SwiftPM/XCTest runs, CPU and GPU, are UNRUN in this pre-push pass: there
is no build cache or test log for this worktree at this head. The bit-parity
claim below rests on static reconstruction of the existing kernels' arithmetic
until the GPU parity tests run.

- CPU-only test methods added (not yet executed):
  `testSwitchDefaultsOffAndAcceptsOnlyExactOne`,
  `testGeometryMatchesOnlyTwoThroughSixteenRows`, and
  `testPromptWindowPipelineLaunchAndTrafficModel` in
  `Qwen4ExpGDNWindowPrefillBenchTests`.
- GPU-gated test methods added (not yet executed; need
  `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`):
  `testDisabledAndUncoveredWidthsReturnNil`,
  `testPromptWindowKeepsTheParentChainBits`,
  `testPromptWindowCarriesAcrossChunksIntoDecode`,
  `testPromptWindowTiedStatesKeepTheBits`,
  `testPromptWindowDropsTheMultirowBatch`, and
  `testDecoderHookRoutesQwen4MoePromptWindowsAndKeepsParentBits` (decoder hook
  switch-off/S=1/S=17/capture-verify/multi-request fallthrough plus the
  production `qwen4_moe_text` `qwen4Tile` route).
- ABBA timing bench (not yet executed; needs an assigned GPU host and
  `DARKBLOOM_QWEN4_GDN_WINDOW_BENCH=1`): `testPromptWindowTimingABBA` in
  `Qwen4ExpGDNWindowPrefillBenchTests`.
- Derived per-layer write-traffic model (not a timing measurement; A3B geometry:
  16 key / 32 value heads of 128, 8,192 channels): 6 -> 3 launches a layer for
  2...8 rows and at least 8 -> 3 for 9...16 rows; intermediate global writes
  avoided are 147,968 B at 2 rows, 444,416 B at 8 rows, 493,824 B at 9 rows and
  839,680 B at 16 rows a layer. At 30 GDN layers that is 4.44 MB / 13.33 MB /
  14.81 MB / 25.19 MB a chunk of 2 / 8 / 9 / 16 rows.
- UNRUN: SwiftPM build/link/typecheck and every XCTest (CPU-only and GPU),
  GPU bit-parity and dispatch-hook tests, ABBA timing, real-model token parity,
  M5 qualification, provider forwarding. No speedup is claimed from the derived
  model alone.
