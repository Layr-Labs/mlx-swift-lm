### Inkling 2 Mini: M5 NAX prefill stack, production kill switches, and 24 KB M1–M4 TG cap

- Ports the Inkling 2 Mini prefill kernel stack from the frozen challenge winner
  (`ff3ebdaa`, excluding static cross-request pools `Inkling2PrefillReserve` and
  `CBv2StepperSegmentPool`, and excluding shared `PagedKVPool.lazyStepperSegments`):
  Metal 4 NAX grouped MoE prefill (`Inkling2MoEPrefill` with 0-ULP GPU-verified
  `deqFast` across all 65,536 NVFP4/MXFP8 pairs), fixed-tile dense prefill GEMM
  (`Inkling2PrefillGEMM`), tiled FP32 / certified NAX prefill router
  (`Inkling2ExactFP32`), fused stage/residual/projection kernels
  (`Inkling2StageFusion`, `Inkling2ResidualMix`, `Inkling2ProjectionFusion`),
  factored loop messages, last-visit prompt-tail pruning (`Inkling2PromptTail`)
  scoped to `cbv2RecurrentPrefill`, and periodic prefill early flushes in
  `Inkling2CBv2`.
- Gates all Metal 4 NAX prefill paths strictly on `isNAXAvailable` (Apple Silicon
  M5 / Metal 4) and caps M1–M4 non-NAX fallback kernels (including tile env/test
  overrides) at `<= 24 KB` threadgroup memory (`24,576 B`). Wires production kill
  switches (`DARKBLOOM_INKLING2_NAX_PREFILL=0`, `DARKBLOOM_INKLING2_STAGE_FUSION=0`,
  `DARKBLOOM_INKLING2_EXACT_ROUTER=0`, `DARKBLOOM_INKLING2_MOE_PREFILL_REGNAX=0`,
  `DARKBLOOM_INKLING2_PROMPT_TAIL=0`) and evicts cached router, gate, fused-gate,
  and `RegNax` weight copies on `Inkling2TextModel.invalidateDecodeProjections()` /
  `deinit`.
- **M5 memory note:** On M5 (`isNAXAvailable == true`), `regNaxEnabled` is default-on
  and retains repacked quantized expert banks (~96% NVFP4 / ~98% MXFP8 of original
  expert bank size) alongside decode weights for model lifetime (freed on `deinit` /
  `invalidateDecodeProjections()`). Disable via
  `DARKBLOOM_INKLING2_MOE_PREFILL_REGNAX=0` if memory-constrained.
- Tests: `Inkling2PrefillSwitchesTests`, `Inkling2PrefillProductionParityTests`.
