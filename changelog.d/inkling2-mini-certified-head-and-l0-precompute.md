### Inkling 2 Mini: Certified LM head, strictly-gated stepper top-K, RAM-gated Layer-0 precompute, and capped wired residency

- Ports PR 3 from the frozen challenge winner (`ff3ebdaa`, stacked on `#598` @
  `651ad8df`, excluding PR 4 sibling verify / PromptSAM / DSpark Q4-VQ-shortlist
  / `Inkling2RowSkip` / `pendingMTPPostFinalize`, static pools, and all
  `EngineLoopV2+MTP*.swift` / `Paged/*` / sibling-model files):
  - **Certified branch-and-bound LM head (`Inkling2BytesCertified.swift`)**:
    - Upgrades the certified unembedding to LM16-g32 int4 + non-NAX warp-block +
      int8 + fused Stage 1/1.5/2/3 kernels (`<= 24,576 B` non-NAX threadgroup
      memory across every M1–M4 kernel) and an M5-gated deterministic 4-SG NAX
      `H256 + 4D-SignSym` Stage 1 (`naxSg4TgLutStage1Kernel`, no wall-clock
      startup trials or dead SIMT/signed variants).
    - Boolean kill switches (`0`/`false`/`off`/`no`):
      `DARKBLOOM_INKLING2_CERTIFIED_HEAD=0` (and legacy
      `DARKBLOOM_INKLING2_CERTIFIED=0`), `DARKBLOOM_INKLING2_CERTIFIED_NAX=0`,
      `DARKBLOOM_INKLING2_LM16_WARPBLK=0`, and `DARKBLOOM_CERTIFIED_TOKENS=0`.
      Integer bitmask switches (numeric `"0"` disables):
      `DARKBLOOM_INKLING2_CERT_TAIL_OPT` (default `6`: bit 0 = `compactFastU4`,
      bit 1 = `fusedExactTauCompact`, bit 2 = `PRE_SEED`) and
      `DARKBLOOM_INKLING2_CERT_OPT` (default `2`, range `0...7`: bit 1 selects
      `SLIM_UNR` inside `adaptiveExactSelectKernel`).
    - Full sidecar eviction on `Inkling2Model.invalidateDecodeProjections()` and
      `deinit`.
  - **Strictly-gated `Inkling2StepperTopK` (`Inkling2StepperTopK.swift`,
    `CBv2Contracts.swift`, `EngineLoopV2.swift`)**:
    - Emits `-inf`-masked top-8 logits (`0-ULP` identical to
      `Inkling2Kernels.rowProduct` 8x8 MMA `SK = splitK(K)`) ONLY when
      `CBv2StepperForward.active == true`, `CBv2StepperTopKContext` satisfies
      `topK in 1...8 && !needsProbabilities && !isSampled && !hasConstraints &&
      logitBias == nil && penalties == nil`, and
      `DARKBLOOM_INKLING2_STEPPER_TOPK != 0`.
    - `EngineLoopV2.checkedModelForward` binds `CBv2StepperForward.active =
      false` and `topKContext = nil`, so all serving paths, sampling,
      `topLogprobs`, token/grammar constraints, logit bias, penalties, and
      `topK > 8` unconditionally fall back to full finite vocabulary logits.
  - **RAM-gated Layer-0 vocabulary precompute (`Inkling2Model.swift`,
    `Inkling2CBv2.swift`, `Inkling2KernelsLayer.swift`, `Inkling2DSpark.swift`,
    `Inkling2DSparkCBv2.swift`, `Inkling2DSparkDrafter.swift`)**:
    - `Inkling2TextModel.prepareFirstVisit()` and
      `Inkling2DSparkModel.prepareSeedTable(_:)` auto-enable ONLY on hosts with
      `ProcessInfo.processInfo.physicalMemory >= 96 GiB` (`96 * 1024^3 B`),
      default OFF (`0 B`) on `< 96 GiB` hosts, verify GPU `0-ULP` parity against
      live Layer-0 computation (including `blockHidden`'s Layer-0 row-exact QKV
      projection) before installation, and evict 100% on
      `invalidateDecodeProjections()` / `invalidateSeedTable()` / `deinit`.
    - Kill switches: `DARKBLOOM_INKLING2_L0_PRECOMPUTE=0` (master),
      `DARKBLOOM_INKLING2_FIRST_VISIT_TABLE=0`,
      `DARKBLOOM_INKLING2_DSPARK_SEED_TABLE=0`.
  - **Capped Metal wired weight residency (`EngineV2.swift`,
    `CBv2Contracts.swift`, `SteppableAdapterV2.swift`)**:
    - Opt-in via `CBv2WiredResidencyModel` (zero impact on all sibling models;
      kill switch `DARKBLOOM_INKLING2_WIRED_RESIDENCY=0`). Raises Metal's wired
      limit strictly below `recommendedMaxWorkingSetSize` (`min(64 GiB,
      floor(80% * maxRecommendedWorkingSetSize), activeMemory)`).
- **Resident GPU memory note (follow-up required in `d-inference`):**
  For production Inkling 2 Mini checkpoint geometry (`V = 201,024`, `H = 2,304`,
  Layer-0 shared projection `N = 8,600`, DSpark Layer-0 QKV `5,120`, bf16):
  - **Layer-0 vocabulary precompute (`>= 96 GiB` hosts with DSpark only; `0 B`
    on `< 96 GiB` hosts or with `DARKBLOOM_INKLING2_L0_PRECOMPUTE=0`):**
    - `Inkling2TextModel.prepareFirstVisit()`: `embeddings` `[201024, 2304]`
      bf16 (`926,318,592 B` / `0.863 GiB`) + `projected` `[201024, 8600]` bf16
      (`3,457,612,800 B` / `3.220 GiB`) = **`4,383,931,392 B` (`4.083 GiB`)**.
    - `Inkling2DSparkModel.prepareSeedTable(_:)`: `rows` `[201025, 5120]` bf16 =
      **`2,058,496,000 B` (`1.917 GiB`)**.
    - **Combined Layer-0 precompute total:** **`6,442,427,392 B` (`6.000 GiB` /
      `6.442 GB`)** (earlier challenge docs estimated `~5.5 GiB`; exact
      `V = 201,024` tables total `6.000 GiB`).
  - **Certified LM head sidecar tables (`Inkling2CertifiedHead`; `0 B` with
    `DARKBLOOM_INKLING2_CERTIFIED_HEAD=0`):**
    - Base LM16 int4 + int8 + softcap envelopes: `721,256,448 B` (`687.84 MiB`).
    - On M1–M4 (`DARKBLOOM_INKLING2_LM16_WARPBLK=1`, non-NAX): `+ 238,816,512 B`
      (`227.75 MiB`) warp-block tables -> **`960,072,960 B` (`915.60 MiB` /
      `0.894 GiB`)** total (`+98.7 MiB` vs baseline `816.9 MiB` int6+int8).
    - On M5 (`DARKBLOOM_INKLING2_CERTIFIED_NAX=1`, NAX): `+ 175,704,192 B`
      (`167.56 MiB`) `H256 + 4D-SignSym` tables (warp-block skipped) ->
      **`896,960,640 B` (`855.41 MiB` / `0.835 GiB`)** total (`+38.5 MiB` vs
      baseline `816.9 MiB` int6+int8).
    - `Inkling2StepperTopK`: **`0 B`** additional persistent weight buffers.
  - Follow up in `d-inference` (`SlotSizingSnapshot` /
    `Inkling2MemorySizingTests`) to account for the `6.000 GiB` Layer-0 tables on
    `>= 96 GiB` hosts and certified head sidecar delta (`+38.5–98.7 MiB`), or
    disable via `DARKBLOOM_INKLING2_L0_PRECOMPUTE=0` /
    `DARKBLOOM_INKLING2_CERTIFIED_HEAD=0`.
- Tests: `Inkling2CertifiedHeadAndL0SwitchesTests`,
  `Inkling2CertifiedHeadPR3Tests`.
