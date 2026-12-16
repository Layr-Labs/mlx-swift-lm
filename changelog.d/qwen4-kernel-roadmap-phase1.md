### Qwen4 Phase 1: selector flags reach verify/decode, compact paged write mirror/boundary alignment, opt-in Flash-Next MoE folds

- **Selector forwarding (P1.1, T4-06-F1/F2).** `Qwen4ExpGatheredQSA.attendVerify`
  now accepts `decodeSelector` and `selectorV2` and passes both to
  `verifySelectedBlocks`; `attendDecode` forwards `selectorV2` separately from
  `decodeSelector`; `attendCrossover` and `attendCanonicalSparseColumns` thread
  both flags. Behind the default-off exact-`1` opt-in
  `DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD=1`, `Qwen4Exp.swift` passes the
  model's resolved flags at the verify and boundary call sites; with the switch
  off those call sites pass `false, false` exactly as the parent (the
  gathered-decode call passes `decodeSelector: selectorV2, selectorV2:
  selectorV2`, the same forwarded values as its pre-change form). On, A3B
  decode-selector behavior (and selector V2 on M5 Ultra) reaches the gathered
  verify windows and crossover/canonical columns with the same selected blocks
  and bits (`Qwen4SelectorForwardingParityTests`); the compact QSA verify path
  already received the resolved flags before this branch.
  `DARKBLOOM_QWEN4_QSA_DECODE_SELECTOR=0` also resolves both flags false;
  `DARKBLOOM_QWEN4_QSA_SELECTOR_V2=0` turns off V2 scoring/top-k while the
  narrow decode selector stays enabled.
- **Compact paged-layer write housekeeping (P1.1, T2-07-F2, T2-04-F1).**
  `PagedLayerCache.qwen4UpdateAndGatherSelectedKV` and both
  `qwen4UpdateAndGatherSelectedBlocks` overloads now emit
  `CBv2LayerSubmission.layerBoundary(layer: [keys, values])` before mutating
  rows and call `dropPrefillMirrorsForDecodeCall()` like the regular one-token
  and selected-KV writes. This aligns compact selected-block writes with those
  write paths (the mirror generation guard already prevented stale reuse, so
  the mirror drop releases the bound row's mirror earlier) and exposes the
  layer boundary when a layer-submission scope is open; with layer submission
  off the boundary is a no-op. Tokens unchanged; accepted as parent behavior
  changes without a new switch (`docs/qwen4-kill-switches.md` "Changes without
  a switch"; `Qwen4SelectorForwardingParityTests`, `Qwen4PrefillMirrorTests`).
- **Opt-in Flash-Next MoE folds (P1.4, T2-05-F1).**
  `DARKBLOOM_QWEN4_MOE_FLASHNEXT_FOLDS=1` (exact `1`; default off) lets the
  exact decode folds serve Flash-Next (`qwen4_exp*`, hidden 2,560, routed and
  shared intermediate 640, 512 experts, top-10, affine family 17) for
  `flatIndices.size < 64` (rows 1...6, where the parent uses
  `weightedExpertSum`): the shared-expert front, routed gate/up + SwiGLU,
  routed/shared down projections and the BF16 top-10 weighted sum plus shared
  combine run in the folded launches, with new top-10 tail kernels and the
  new literal-constant `qwen4_moe_flashnext_combine_shared_bf16_exact`
  (`TOPK = 10; HIDDEN = 2560`), all reproducing MLX `col_reduce_small`'s
  10-slot lane order (slots 0+8 and 1+9 as pairs, then slots 2...7). Rows >= 7
  stay on the parent path; the A3B top-8 kernels and every other geometry are
  unchanged; unset or any value other than `1` restores the parent Flash-Next
  launches byte-for-byte. Gated front/tail/combine invocation counters expose
  whether the opted-in path ran. Provider forwarding is unchanged in 0.10.27.
