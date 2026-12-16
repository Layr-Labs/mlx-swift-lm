# Qwen4 kernel roadmap, Phase 1 slice: selector dispatch and Flash-Next MoE folds

Last updated: 2026-12-16.

This page documents the Phase 1 slice from the 0.10.27 Qwen4 kernel roadmap
(RW-07 sections 6 and 7.1-7.4, 7.7) carried on
`feat/w6n-qwen4-kernel-roadmap-20261216` (base `70a1522f`, stacked on
`feat/qwen4-ms-cache-hits`, PR #610):

- **P1.1** - T4-06-F1/F2 selector flag forwarding into verify, decode and the
  crossover / canonical verify-column callers behind the default-off exact-`1`
  opt-in `DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD=1`; T2-07-F2 `dropPrefillMirrorsForDecodeCall`
  and T2-04-F1 `CBv2LayerSubmission.layerBoundary` in the compact selected-block
  paged-layer writes.
- **P1.4** - T2-05-F1 Flash-Next routed and shared MoE decode folds behind the
  default-off, exact-`1` opt-in `DARKBLOOM_QWEN4_MOE_FLASHNEXT_FOLDS`.

Every item is bit-exact. The new optional dispatch paths (P1.1 selector
forwarding and P1.4 Flash-Next folds) add default-off switches; the
compact-write mirror drop and layer boundary (T2-07-F2 / T2-04-F1) are
mirror-lifecycle / engine-ordering alignments listed under "Changes without a
switch" in `docs/qwen4-kill-switches.md` and use the existing model and mirror
switches (see each section's Rollback). None changes a default, a
serving profile, a cache format, the provider repository, pricing or
coordinator behavior. **Hardware evidence is UNRUN**: the ms/round and ms/step
figures below are roadmap estimates, not measurements; parity suites were run
only on the M3 Ultra development host (see [Verification](#verification)). M5
Ultra and M5 Max measurements must come from those Macs, never from an M3 run.

## Scope at a glance

| Item | What changes | New switch | Rollback | Evidence |
|---|---|---|---|---|
| T4-06-F1 | `attendVerify` accepts and forwards `decodeSelector`, `selectorV2` to `verifySelectedBlocks` | `DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD` (exact `1`, default off) | unset/anything but exact `1` restores parent `(false, false)` at the call sites; `DARKBLOOM_QWEN4_QSA_DECODE_SELECTOR=0` also resolves both false | bit-parity tests; ms estimate ~0.2-1.5 ms/round, needs hardware |
| T4-06-F2 | `attendDecode` accepts both flags; `attendCrossover` and `attendCanonicalSparseColumns` thread them; `attendProjected` call sites pass the resolved flags only under the opt-in | `DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD` (exact `1`, default off) | same; `DARKBLOOM_QWEN4_QSA_SELECTOR_V2=0` only disables V2 scoring/top-k | bit-parity tests; ~50 launches less per boundary round, needs hardware |
| T2-07-F2 | `dropPrefillMirrorsForDecodeCall()` before the compact selected-page / selected-block writes | none | mirror arming/release switches; no separate off switch for the drop (mirror lifecycle alignment, listed under Changes without a switch) | mirror and bit tests |
| T2-04-F1 | `CBv2LayerSubmission.layerBoundary(layer: [keys, values])` before row mutation in the same compact writes | none | existing `DARKBLOOM_QWEN4_PREFILL_LAYER_SUBMIT=0` (no Qwen4 layer scope; `DARKBLOOM_CBV2_LAYER_SUBMIT=0` alone does not close it) | layer-submission and token tests |
| T2-05-F1 | Flash-Next top-10 (hidden 2,560, routed/shared intermediate 640, 512 experts, `flatIndices.size < 64`) routed + shared MoE folds | `DARKBLOOM_QWEN4_MOE_FLASHNEXT_FOLDS` (exact `1`, default off) | unset or any value but exact `1`; per-fold switches still restore parent launches | kernel parity tests; 0.7-1.9 ms/step estimate, needs hardware |

## P1.1 - selector flags reach verify, decode and boundary columns

### Problem

`Qwen4ExpGatheredQSA.verifySelectedBlocks` and `decodeSelectedBlocks` already
accept `decodeSelector` and `selectorV2`, but the dispatch above them dropped
them:

- `attendVerify` (`Libraries/MLXLLM/Models/Qwen4ExpQSA.swift`) had no selector
  parameters and called `verifySelectedBlocks` with both defaults (`false`).
  The production call site in `Qwen4Exp.swift` (`gatheredVerifyEligible`) also
  passed neither.
- `attendDecode` accepted only one `decodeSelector` parameter and passed it as
  both flags (`decodeSelector: decodeSelector, selectorV2: decodeSelector`).
- `attendCrossover` (`Qwen4ExpQSACrossover.swift`) and
  `attendCanonicalSparseColumns` (`Qwen4ExpCanonicalVerifyQSA.swift`) called
  `attendDecode` without either flag, and the two `Qwen4Exp.swift` call sites
  threaded neither.

On an A3B (`qwen4_moe`) target with the decode selector enabled (and selector
V2 on M5 Ultra) this left the gathered verify window and crossover/canonical
boundary columns on the parent score/top-k path even though the model had
resolved the narrower selector. (The compact QSA verify path already received
the resolved flags at `Qwen4Exp.swift`'s compact `attend` call and is outside
this switch.) The selected blocks are identical either way; the gap costs
extra launches and work (roadmap estimate: 10 QSA layers x (0.02-0.10 ms score
delta + 0.02-0.05 ms launch saving) = ~0.2-1.5 ms per verify round at 16K-32K
keys on M5 Ultra; about 50 launches at a 2,048-token crossover round, once per
request).

### Change

- `Qwen4ExpQSA.swift`: add `decodeSelector: Bool = false, selectorV2: Bool = false`
  to `attendVerify`, pass them to `verifySelectedBlocks`; add
  `selectorV2: Bool = false` to `attendDecode` and pass it to
  `decodeSelectedBlocks` instead of duplicating `decodeSelector`.
- `Qwen4ExpQSACrossover.swift` and `Qwen4ExpCanonicalVerifyQSA.swift`: accept
  both flags and thread them into every `attendDecode` call.
- `Qwen4ExpDecodeSelector.swift`: add the exact-`1` default-off opt-in
  `DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD` (`forwardingEnabled`,
  `forwardingEnabledInProcess`, `@TaskLocal forwardingOverride`,
  `forwardedFlags(decodeSelector:selectorV2:forwarding:)`), which returns
  `(false, false)` when off and the resolved pair when on.
- `Qwen4Exp.swift`: compute `forwardedDecodeSelector` / `forwardedSelectorV2`
  once in `Qwen4ExpAttention.init` via `forwardedFlags` and pass them at the
  `attendCrossover`, `attendCanonicalSparseColumns` and `attendVerify` call
  sites (no per-call selector work when the opt-in is off). The gathered-decode
  call keeps its pre-existing `decodeSelector: selectorV2, selectorV2:
  selectorV2` form.

With the opt-in off (default), those three call sites pass `false, false`
exactly as the parent; none of the new selector-forwarding path runs. With `1`,
A3B on M5 Ultra takes selector V2, other A3B chips take the legacy narrow
selector on those gathered verify / crossover / canonical-column paths, and
Flash-Next (both resolved flags false) is unchanged. The compact QSA verify
path already resolved both flags before this branch and is unchanged.

### Rollback

- Unset `DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD` or any value other than exact
  `1`: `forwardedFlags` returns `(false, false)`, restoring the parent verify /
  crossover / canonical-column calls byte for byte.
- `DARKBLOOM_QWEN4_QSA_DECODE_SELECTOR=0` (or `false`, `no`, `off`): resolved
  `decodeSelector` and `selectorV2` are both false (so even with forwarding on
  the call sites pass false, false).
- `DARKBLOOM_QWEN4_QSA_SELECTOR_V2=0`: restores legacy narrow scoring and
  256-thread top-k in the selector while keeping the narrow decode selector
  where it is enabled; it is not by itself a full parent rollback when
  `DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD=1`.
- No cache or checkpoint schema changes. Selection is bit-identical; token
  parity is checked by the GPU suites below.

## P1.1 - compact paged-layer write housekeeping

### Problem

The compact selected-page write methods in
`Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/PagedLayerCache.swift`
wrote K/V through a path that bypassed two pieces of the regular write path:

- **Prompt mirrors (T2-07-F2).** `qwen4UpdateAndGatherSelectedBlocks` (both
  the returning and `PagedSelectedBlockBatch` overloads) did not call
  `dropPrefillMirrorsForDecodeCall()`, unlike `updateKVAndAdvanceOffsets`,
  `qwen4UpdateAndGatherSelectedKV` and the dense attention paths. A bound row's
  prompt mirror therefore stayed allocated after a compact selected-block
  decode/verify write until its next chunk or release. The mirror's
  `generation != row.mutationGeneration` guard already prevented serving stale
  values; this is a mirror-lifecycle alignment (early release, matching the
  other write paths), not a stale-read correctness fix.
- **Layer submission boundaries (T2-04-F1).** The same compact write methods
  (`qwen4UpdateAndGatherSelectedKV` and both
  `qwen4UpdateAndGatherSelectedBlocks` overloads) did not emit
  `CBv2LayerSubmission.layerBoundary(layer: layerIndex, [keys, values])` before
  mutating rows, unlike `updateKVAndAdvanceOffsets`. When a layer-submission
  scope was open, that write did not expose its boundary; the boundary is still
  a no-op when no scope is open.

### Change

- Call `CBv2LayerSubmission.layerBoundary(layer: layerIndex, [keys, values])`
  first, before any row mutation or mirror drop, matching
  `updateKVAndAdvanceOffsets`. `CBv2LayerSubmission` deduplicates the first
  tile per layer and returns immediately when no scope is open.
- Call `dropPrefillMirrorsForDecodeCall()` before writing. The helper returns
  immediately when `prefillMirrors` is empty, drops the bound row's mirror,
  and keeps an unbound row's charged mirror across decode calls under the
  existing `DARKBLOOM_QWEN4_PREFILL_MIRROR_KEEP` rule. The mirror generation
  guard already rejected stale reuse; this matches one-token/selected-KV
  mirror lifecycle.
- Update the `DARKBLOOM_QWEN4_PREFILL_MIRROR_KEEP` row in
  `docs/qwen4-kill-switches.md` to name the selected-block methods as well.

### Rollback

- Mirror drop: no new switch; accepted as a parent behavior change listed
  under "Changes without a switch" in `docs/qwen4-kill-switches.md`. It aligns
  selected-block writes with the one-token / selected-KV write lifecycle
  (generation guard already prevented stale reads) and holds memory no longer
  than the other write paths. Existing mirror policies (`DARKBLOOM_QWEN4_PREFILL_MIRROR`,
  `_RELEASE`, `_KEEP`, `_CHARGED`) keep governing whether mirrors exist and who
  drops them.
- Layer boundary: no new switch; also listed under "Changes without a switch".
  Existing `DARKBLOOM_QWEN4_PREFILL_LAYER_SUBMIT=0` disables the Qwen4 model
  opt-in, so the engine opens no layer-submission scope and `layerBoundary`
  returns at its first guard; the parent all-at-once submission runs.
  `DARKBLOOM_CBV2_LAYER_SUBMIT=0` only clears the shared engine stride (the
  Qwen4 opt-in can still supply its own stride), so it is not by itself a
  parent rollback. Evaluation order only; tokens are identical.

## P1.4 - Flash-Next routed + shared MoE folds (opt-in)

### Problem

`Qwen4ExpMoEDecodeFolds` (with `Qwen4ExpAffineQMV.tryMoETail` / `combine`)
folds A3B's decode MoE into the shared-expert front launch and the routed tail
+ combine launch. The folds rejected Flash-Next's geometry:

- Both `tail` overloads and `combine` required `flatIndices.dim(1) == 8`
  (top-8), `moeFront` required `.uint32` indices (and accepted topK generically
  but only fed the top-8 tail), and the A3B combine kernel hardcodes `TOPK = 8`,
  `HIDDEN = 2048`.
- `Qwen4ExpAffineQMV.tryMoETail` required `topK == 8`.
- `tail` passed literal `topK: 8` to `tryMoETail`.

Flash-Next (`qwen4_exp` / `qwen4_exp_text`) is top-10, hidden 2,560,
intermediate 640, 512 experts, quantized affine family 17. It therefore ran
the separate shared-expert gate/up/SwiGLU, routed gate/up/SwiGLU, down
projections and weighted combine launches. Folding the same launches is
expected to save launches per decode / short-verify step (roadmap estimate
0.7-1.9 ms/step on M5 Max / M5 Ultra; unmeasured).

### Change

- `Qwen4ExpMoEDecodeFusions.swift`:
  - Add `DARKBLOOM_QWEN4_MOE_FLASHNEXT_FOLDS` (exact string `1` only; default
    off; read through `Qwen4ExpEnvironment.snapshot`; tests get a TaskLocal
    override). The helper requires the model type prefix `qwen4_exp`,
    Flash-Next geometry (hidden 2,560, routed/shared intermediate 640, 512
    experts, top-10) and `AffineQuantizedVectors.family() == 17`.
  - Add `allowFlashNext: Bool = false` to `moeFront`, both `tail` overloads
    and `combine`; relax the top-8 index check to top-10 only under that gate.
  - Pass `topK: flatIndices.dim(1)` to `tryMoETail` instead of literal `8`,
    and convert int32 indices to uint32 only inside the gated Flash-Next branch.
  - Keep the A3B combine kernel (`qwen4_a3b_combine_shared_bf16_exact`,
    `TOPK = 8; HIDDEN = 2048`) unchanged. Add the literal-constant
    `qwen4_moe_flashnext_combine_shared_bf16_exact` (`TOPK = 10; HIDDEN = 2560`)
    with the BF16 weighted sum in MLX `col_reduce_small`'s lane order for 10
    slots (`reduction_size = 10`, `threadgroup_y = 8`: lane 0 sums `p0 + 0`
    then `p8 + ...`, lane 1 sums `p1 + 0` then `p9 + ...`, lanes 2...7 each
    sum `pj + 0`; lane 0 then folds lane 1 and slots 2...7), dispatched by
    shape. Literal constants avoid new kernel template keys in the variant
    guard table.
  - `combine` is only taken where the parent uses `weightedExpertSum`: the
    caller restricts Flash-Next folds to `flatIndices.size < 64` (rows 1...6).
- `Qwen4ExpAffineQMV.swift`: add `allowFlashNextGeometry: Bool = false` to
  `tryMoETail`; admit `topK == 10 && outputDim == 2_560 && inputDim == 640`
  only under that flag. New Flash-Next top-10 tail sources/kernels
  (`qwen4_moe_tail_flashnext_*`, parallel and rows variants) use the same
  `col_reduce_small` 10-slot lane order; the A3B top-8 tail kernels and their
  sources stay untouched with sequential slot order. Existing templates already
  cover `TOPK`, `K_SIZE=640`, `N_SIZE=2560`, `BITS=4`, `GS=64`, `PPT=1`.
- `Qwen35.swift`: add `qwen4ModelType: String? = nil` to
  `Qwen35SparseMoeBlock.init`, store the Flash-Next qualification (routed and
  shared intermediate 640), and pass `allowFlashNext` (qualified, enabled and
  `flatIndices.size < 64`) to the `moeFront` / `tail` / `combine` fold calls in `forwardBody`,
  including index dtype normalization under the gate (`foldIndices` converts
  int32 to uint32 only when the gate holds). Rows >= 7, the first A3B fold
  path and the parent path are unchanged when the gate is false.
- Feature-ran evidence: `Qwen4ExpMoEDecodeFolds.resetFlashNextInvocations()`,
  `flashNextInvocationCount`, and `flashNextInvocationCounts()` count gated
  Flash-Next front (including the shared-front fallback), tail and combine
  calls for tests and benches to assert that the opted-in path actually ran
  while the default-off arm records none. Parity tests exercise the direct fold
  calls with an explicit gate, the pure qualification predicate, and a
  block-level `Qwen35SparseMoeBlock.forwardBody` wiring test with injected
  qualification at rows 1, 6 and 7 (rows 1/6 fold and count, row 7 stays
  parent; the 16-expert fixture is not a production-qualified 512-expert
  checkpoint, so the real 512-expert family-17 forward remains the M5
  qualification run).
- `Qwen4Exp.swift`: pass `qwen4ModelType: args.modelType` when constructing the
  sparse MoE block.

### Rollback

- `DARKBLOOM_QWEN4_MOE_FLASHNEXT_FOLDS` unset or any value other than the exact
  string `1` (including `true`, `on`, `yes`, `0`, `off`): `allowFlashNext` is
  false before any Flash-Next fold kernel lookup or call (the block stores the
  geometry fields, not the flag, and evaluates `flashNextQualified` per
  forward; with the switch off it returns false before any geometry or
  hardware-family check);
  the parent Flash-Next launches and kernel sources run byte-for-byte.
- Existing per-fold switches still restore their individual parent launches:
  `DARKBLOOM_QWEN4_MOE_DECODE_FOLDS=0`, `DARKBLOOM_QWEN4_MOE_FOLD_TAIL=0`,
  `DARKBLOOM_QWEN4_MOE_FOLD_FRONT=0` (and `_FOLD_COMBINE=0`, `_FOLD_ROUTED=0`).
- No provider source change in the 0.10.27 slice. The provider registry keeps
  its reviewed key count; when the provider adopts this SDK key, add it to the
  never-forwarded list (or register it as `.offWord, onByDefault: false` if it
  is later promoted and forwarded). Setting a `DARKBLOOM_QWEN4_*` variable in a
  provider process may drop reviewed serving profiles as a runtime override.
- No cache or checkpoint format change. Folds only engage for
  `flatIndices.size < 64` (rows 1...6, parent `weightedExpertSum` branch) and
  reproduce MLX same-shape reductions (BF16 product then `col_reduce_small`
  lane order for top-10; sequential slot order for A3B top-8); rows >= 7 stay
  on the parent path. Default remains off until M5 Ultra and M5 Max bitwise
  parity and ABBA evidence exist.

## Flags and rollback summary

| Switch | Default on this branch | Value that restores parent behavior | Reach | Notes |
|---|---|---|---|---|
| `DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD` | **off** (exact `1` opt-in) | unset or any value other than exact `1` | Qwen4 gathered verify / crossover / canonical-column call sites (A3B `qwen4_moe*`) | Off passes `(false, false)` exactly as parent; on forwards the resolved `decodeSelector` / `selectorV2`; compact QSA verify was already forwarded |
| `DARKBLOOM_QWEN4_QSA_DECODE_SELECTOR` | on for `qwen4_moe` (existing) | `0` / `false` / `no` / `off` | A3B selector path | With `0`, both resolved flags are false, so even with forwarding on the call sites pass false, false |
| `DARKBLOOM_QWEN4_QSA_SELECTOR_V2` | on only for A3B on M5 Ultra with decode selector (existing) | `0` / `false` / `no` / `off` | A3B on M5 Ultra | Off restores legacy narrow scoring/top-k; decode selector stays on (not a full parent rollback while forwarding is on) |
| `DARKBLOOM_QWEN4_PREFILL_LAYER_SUBMIT` | on A3B, an `on` word extends to Flash-Next (existing) | `0` / `off` word | Qwen4 prompt steps | With no open scope, `CBv2LayerSubmission.layerBoundary` returns immediately |
| `DARKBLOOM_QWEN4_PREFILL_MIRROR` / `_RELEASE` / `_KEEP` / `_CHARGED` | existing policies | existing off values | A3B / Flash-Next mirrors | Selected-block writes now drop mirrors like selected-KV writes; no new off switch for the drop |
| `DARKBLOOM_QWEN4_MOE_FLASHNEXT_FOLDS` | **off** (exact `1` opt-in) | unset or any value other than exact `1` | Flash-Next (`qwen4_exp*`) only, affine family 17, hidden 2,560 / routed+shared intermediate 640 / 512 experts / top-10, `flatIndices.size < 64` (rows 1...6) | Bit-identical folds in MLX `col_reduce_small` 10-slot lane order (each lane's `+0` init included); rows >= 7, A3B and all other geometries unchanged |

## Verification

Status: the Swift suites below were run by the lead in this worktree on the
M3 Ultra development host (GPU family 15, no NAX tensor units). M5 Ultra / M5
Max token-identity parity, ABBA and synthetic benches remain **UNRUN**; no M5
number is claimed. Because M3 Ultra `AffineQuantizedVectors.family()` is 15,
production family-17 qualification is covered by the pure predicate and the
direct fold tests use an explicit `allowFlashNext` plus TaskLocal family-17
override (override-only, not a production M3 dispatch).

Run in this worktree (one Swift invocation at a time, never concurrently with
another Swift build):

- `bash -n benchmarks/qwen4-phase1-kernels.sh`, `--help`, `--dry-run`, and the
  `--pin` mismatch guard: **RUN** (dry run makes no GPU or provider contact;
  exits 0; pin mismatch exits 1).
- New parity suites + doc/variant guards (default env):

```bash
cd <mlx-swift-lm-worktree>
MLX_ENABLE_TF32=0 DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1 \
  swift test --build-system native --jobs 4 --disable-automatic-resolution \
  --filter 'Qwen4SelectorForwardingParityTests|Qwen4FlashNextFoldParityTests|Qwen4KillSwitchDocTests|Qwen4KernelVariantGuardTests'
```

  **RUN** (exit 0): XCTest executed 22 tests, 0 failures —
  `Qwen4FlashNextFoldParityTests` 8/8 (combine vs `weightedExpertSum` at
  T=1...5, front/tail/combine vs composed parent at T=1...5, qualification
  including the shared-intermediate 512 negative, off/rollback, A3B isolation,
  all five Flash-Next tail kernel variants bitwise equal to the verified path,
  the hardware-family lookup spy proving the lookup is skipped when the opt-in
  is off, and injected-qualification block forward wiring at rows 1, 6, 7
  including the shared-front fallback counter and parent bit-equality at row
  7) and `Qwen4SelectorForwardingParityTests` 14/14 (verify widths 2, 5, 6, 9,
  15, forwarded flag bits, `attendDecode` default `selectorV2` direct-caller
  semantics, dynamic `Qwen4ExpAttention` init resolution, compact-write mirror
  drop/layer boundary). Swift Testing ran 10 tests in 3 suites, all passed
  (`Qwen4KillSwitchDocTests` key coverage and the scanner self-tests;
  `Qwen4KernelVariantGuardTests` incl. kernel scan; only pre-existing
  `MTP_GRAMMAR` documentation warnings).
- Env=1 arms: exact `DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD=1` on
  `Qwen4SelectorForwardingParityTests` **RUN** 14/14 passed; exact
  `DARKBLOOM_QWEN4_MOE_FLASHNEXT_FOLDS=1` on `Qwen4FlashNextFoldParityTests`
  **RUN** 8/8 passed (exit 0 each).
- Existing regression suites:

```bash
MLX_ENABLE_TF32=0 DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1 \
  swift test --build-system native --jobs 4 --disable-automatic-resolution \
  --filter 'Qwen4ExpDecodeSelectorTests|Qwen4ExpQSACrossoverTests|Qwen4ExpQSATests|Qwen4PrefillMirrorTests|Qwen4LayerSubmissionTests|Qwen4DecodeMoEGDNTests|Qwen4MultirowEngineTests.testPrefillLayerSubmitKeepsTokens|Qwen4PerformanceDefaultsTests'
```

  **RUN**: XCTest executed 140 tests, 4 skipped (NAX device tests not opted in
  on family-15 hardware: 3 in `Qwen4DecodeMoEGDNTests`, 1 in
  `Qwen4ExpQSATests`), 1 failure — pre-existing on base `70a1522f` and
  unrelated to this diff: `Qwen4DecodeMoEGDNTests.testQwen4MoENAXSelfTestCasesAndGate`
  expects `Qwen4ExpNAXGateUp.selfTestCases.count == 10` but the base file
  defines 12 cases (neither file is touched by this branch). Swift Testing:
  10 tests in 3 suites passed (`Qwen4ExpDecodeSelectorTests`,
  `Qwen4MultirowEngineTests.testPrefillLayerSubmitKeepsTokens`, and the
  one-test suite).
- Build note: a command-line SwiftPM build compiles no Metal library.
  `mlx.metallib` from a sibling build at the same `mlx-swift` pin
  (`c633d221d627898502046714dcca677d9374a1ab`) was placed next to the test
  binary for these runs (artifacts only, not committed).

Planned M5 / hardware commands (one invocation at a time; the bench script
sets `DARKBLOOM_QWEN4_NAX_DEVICE_TESTS=1` on `m5-*` lanes and now records
skips instead of aborting on non-M5 `--lane any` runs):

```bash
cd <mlx-swift-lm-worktree>
MLX_ENABLE_TF32=0 DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1 \
  taskpolicy -b nice -n 19 swift test --build-system native --jobs 4 \
  --disable-automatic-resolution \
  --filter 'Qwen4SelectorForwardingParityTests|Qwen4FlashNextFoldParityTests|Qwen4ExpDecodeSelectorTests|Qwen4ExpQSACrossoverTests|Qwen4ExpQSATests|Qwen4PrefillMirrorTests|Qwen4LayerSubmissionTests|Qwen4DecodeMoEGDNTests|Qwen4MultirowEngineTests.testPrefillLayerSubmitKeepsTokens'
```

Doc/unit test command (CPU; run before or after the GPU suites, never
concurrently with another Swift build):

```bash
MLX_ENABLE_TF32=0 swift test --build-system native --jobs 4 \
  --disable-automatic-resolution \
  --filter 'Qwen4KillSwitchDocTests|Qwen4KernelVariantGuardTests|Qwen4PerformanceDefaultsTests'
```

Notes:

- `Qwen4KillSwitchDocTests` reads literal keys under `Libraries/`; the new rows
  for `DARKBLOOM_QWEN4_MOE_FLASHNEXT_FOLDS` and
  `DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD` are recognized and passed.
- `Qwen4KernelVariantGuardTests` bounds kernel template variants; the
  Flash-Next combine kernel and the new top-10 tail kernels reuse the existing
  template placeholders with literal constants, so no new per-call variant key
  was added and the scan passed.
- Repo doc gates: this repository has `changelog.d/` fragments (no
  `scripts/changelog-fragments.py` or `scripts/docs-impact-check.py`); the
  doctor checker is `scripts/verify-docs.sh` (DocC, requires Swift). No
  `docs/architecture/*` or `README.md` edit is part of this slice.
- Provider CPU/doc gates (`Qwen4KillSwitchesTests`, `KillSwitchForwardingTests`,
  `docs-impact-check.py`, `changelog-check`) are in `d-inference`; this slice
  changes no provider source and requires none. If the provider later adopts
  the new keys, update its registry/tests/docs there in the same PR.

### Benchmarks (synthetic; UNRUN on hardware)

`benchmarks/qwen4-phase1-kernels.sh` prints or runs the targeted parity and
synthetic benchmark commands:

```bash
# print the plan only (safe on any Mac; no GPU work)
benchmarks/qwen4-phase1-kernels.sh --lane m5-ultra --pin <head-sha>

# run on the assigned M5 Mac after confirming no darkbloom/omlx process
benchmarks/qwen4-phase1-kernels.sh --run --lane m5-ultra --pin <head-sha>
```

The script:

- refuses to run if `pgrep -fl "darkbloom|omlx"` finds anything;
- checks the requested lane's chip at run time and records HEAD, dirty state,
  chip, memory, macOS, Swift and pins;
- always exports `MLX_ENABLE_TF32=0` and
  `DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1` and runs under
  `taskpolicy -b nice -n 19` with `--jobs 4 --disable-automatic-resolution`;
- runs one Swift test invocation at a time, sequentially.

ABBA notes: run two runs per cell in A-B-B-A order (or more repeats) on the
same pinned HEAD, one GPU job at a time, no provider traffic. For P1.1 the
primary same-build arms are unset (parent, off) versus exact
`DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD=1` (forwarded resolved flags); on M5 Ultra
optionally cross-check `DARKBLOOM_QWEN4_QSA_SELECTOR_V2=0` (legacy narrow
scoring/top-k while the narrow decode selector stays on). For P1.4 use unset
(parent, off) versus exact `DARKBLOOM_QWEN4_MOE_FLASHNEXT_FOLDS=1`; the SDK
synthetic benches on the base
exercise A3B geometry, so Flash-Next throughput needs the synthetic parity
suite plus a real-model handoff run on the qualified artifact (not performed
by this script, and never a provider request). Record raw output lines from the
bench logs as measured values; do not infer M5 numbers from another chip.

## Risks and open items

1. **Hardware parity unproven on M5.** The selector forwarding and Flash-Next
   folds passed the bitwise parity suites on the M3 Ultra development host
   (including family-17 override direct fold tests), but they have not run on
   a production-qualified Flash-Next family-17 block or on M5 Ultra/M5 Max for
   token identity and ABBA. M5 hardware parity and throughput remain UNRUN. Do
   not flip a default or forward the new switch to installed services without
   the full roadmap qualification (bitwise parity, tokens across plain/MTP,
   delayed arrivals, restored prefixes, ABBA).
2. **M5 Max and non-Ultra A3B scope.** Selector V2 (`usesV2`) is qualified only
   on M5 Ultra. With the opt-in on, M5 Max and other A3B chips forward the
   resolved `decodeSelector` (true) and `selectorV2` (false) into the gathered
   verify / crossover / canonical-column paths; those chips need their own
   parity and speed measurement before enabling, and M5 Ultra numbers are not
   M5 Max evidence. Non-A3B models (including Flash-Next) resolve both flags
   false and keep their parent selector paths.
3. **Mirror lifecycle.** T2-07-F2 drops bound-row mirrors on compact
   selected-block writes like the one-token/selected-KV paths; the mirror
   generation guard already prevented stale reuse, so this is a memory
   lifecycle alignment (listed under "Changes without a switch"). Verify with
   `Qwen4PrefillMirrorTests` and mixed-step tests; do not hold a bound row's
   mirror longer solely to avoid a rebuild without measurement.
4. **Layer boundary ordering.** `layerBoundary` must stay before any row write
   or mirror drop so inflight inputs are submitted before mutation, matching
   `updateKVAndAdvanceOffsets`. With layer submission off it is a no-op.
5. **Flash-Next geometry guards.** The fold gate requires model type prefix
   `qwen4_exp`, exact geometry (hidden 2,560, routed and shared intermediate
   640, E512, K10), affine family 17 and `flatIndices.size < 64`; a different
   checkpoint geometry or quantization, or rows >= 7, must return nil and take
   the parent path. Int32 -> uint32 index conversion is confined to that
   branch. The A3B kernel sources, top-8 tail order and template guard table
   must remain unchanged.
6. **Provider forwarding.** The new environment keys are SDK-only default-off
   opt-ins in this slice and must not be forwarded by the provider in 0.10.27.
   Adopting either is a `d-inference` follow-up: registry/`neverForwarded` or
   `.offWord, onByDefault: false`, switch-count tests, LaunchAgent allowlist,
   reviewed-profile override behavior and docs; none of that is done here.
7. **Benchmark noise / co-loaded Macs.** Synthetic benches still use the GPU
   and a serialized Swift build; run one at a time, check the process guard,
   and record peak memory and loads. Estimates in this page (~0.2-1.5 ms/round
   selector, 0.7-1.9 ms/step Flash-Next) are roadmap estimates, not
   measurements.
