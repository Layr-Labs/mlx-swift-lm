### Inkling 2 Mini: M5 NAX prefill stack, unified env parser, default-off RegNax, and 24 KB M1–M4 TG cap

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
- Adds a unified `Inkling2Env` parser (`Libraries/MLXLLM/Models/Inkling2/Inkling2Env.swift`)
  for all environment switches in `Models/Inkling2/` (consistent whitespace trimming,
  default-off opt-in and default-on opt-out booleans, numeric/string helpers, and a
  single canonical `DARKBLOOM_INKLING2_PREFILL_CB_OPS` definition), enforced by a
  source-level unit test rejecting raw `ProcessInfo.processInfo.environment` reads
  outside `Inkling2Env.swift`.
- Gates all Metal 4 NAX prefill paths strictly on `isNAXAvailable` (Apple Silicon
  M5 / Metal 4) and caps M1–M4 non-NAX fallback kernels (including tile env/test
  overrides) at `<= 24 KB` threadgroup memory (`24,576 B`), sharing `TileTGLayout`
  constants between `Inkling2ExactFP32.tiledKernel` MSL and `estimatedThreadgroupBytes`.
  Wires production kill switches (`DARKBLOOM_INKLING2_NAX_PREFILL=0`,
  `DARKBLOOM_INKLING2_STAGE_FUSION=0`, `DARKBLOOM_INKLING2_EXACT_ROUTER=0`,
  `DARKBLOOM_INKLING2_PROMPT_TAIL=0`, `DARKBLOOM_INKLING2_EXACT_WEIGHT_CACHE=0`),
  keeps experimental wide-strip prefill modes (`DARKBLOOM_INKLING2_PREFILL_WIDE`,
  `DARKBLOOM_INKLING2_PREFILL_WIDE_MX`) opt-in, leaves wired-memory limits to
  `WiredMemoryManager`, and evicts cached router, gate, fused-gate, sigmoid LUT,
  and `RegNax` weight copies on `Inkling2TextModel.invalidateDecodeProjections()` /
  `deinit`.
- **M5 `RegNax` default OFF (opt-in):** `Inkling2MoEPrefill.regNaxEnabled` now
  defaults **OFF** in the SDK because repacked expert banks retain ~96% NVFP4 /
  ~98% MXFP8 duplicate expert weight memory alongside decode weights for model
  lifetime. Enable explicitly via `DARKBLOOM_INKLING2_MOE_PREFILL_REGNAX=1` once
  `d-inference` budgets it in `SlotSizingSnapshot`. When off, M5 uses TG-staged
  `gemmKernel` with zero duplicate expert weight memory.
- Tests: `Inkling2PrefillSwitchesTests`, `Inkling2PrefillProductionParityTests`,
  `Inkling2MoEPrefillTests` (including M5 `RegNax` `prepare()` parity).
