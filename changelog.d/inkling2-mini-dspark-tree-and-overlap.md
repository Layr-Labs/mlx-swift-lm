### Inkling 2 Mini: DSpark tree drafting, sibling verification, shortlist/VQ kernels, PromptSAM, and post-verify async overlap

- Ports PR 4 from the frozen challenge winner (`ff3ebdaa`, stacked on `#599` @
  `02a56e6f`, keeping PR 5 prewarm / parity bench cleanly separate and touching
  zero `Package.*`, `mlx-swift`, or sibling-model files):
  - **DSpark shortlist, Q3/2.25-bpw VQ base logits, and 1TPR SWAR folded head
    (`Inkling2DSparkShortlist.swift`, `Inkling2BytesCertified.swift`,
    `Inkling2DSpark.swift`, `Inkling2DSparkCBv2.swift`)**:
    - Ships the 60,274-token (`200,058`-vocab bitmap) `Inkling2DSparkShortlist`
      (`DARKBLOOM_INKLING2_DSPARK_SHORTLIST=0` restores full-vocabulary
      drafting).
    - Adds `packShortlistQ3Kernel` / `dsparkShortlistQ3Kernel` (3-bit LM8-g32-s4
      non-NAX) and `packShortlistVQKernel` / `dsparkShortlistVQKernel` (M5 NAX
      `2.25 bpw` FWHT-256 antipodal 4D-VQ when `naxWBar != nil`), plus
      `packFold1TPRKernel` / `foldArgmax1TPRKernel` (1-thread-per-row SWAR
      SymQ2/SymQ4 folded head) and `<= 24,576 B` non-NAX threadgroup memory
      ceilings across every Metal kernel.
    - Guarded vector alignment for unaligned shortlist widths (`N % 4 != 0`)
      and master rollback switch `DARKBLOOM_INKLING2_DSPARK_VQ=0` (evicting
      caches via `Inkling2CertifiedHead.invalidateShortlistCaches()` /
      `Inkling2Model.invalidateDecodeProjections()` / `deinit`).
  - **Dynamic sibling tree drafting & verification (`Inkling2SiblingVerify.swift`,
    `Inkling2DSpark.swift`, `Inkling2DSparkDrafter.swift`,
    `Inkling2PagedAttentionCore.swift`,
    `PagedAttentionKernel.swift`, `PagedKVPool.swift`, `PagedSequenceKV.swift`,
    `LayerCacheBankV2.swift`, `RecurrentStateV2.swift`, `MTPContractsV2.swift`,
    `SteppableAdapterV2.swift`, `EngineLoopV2+MTP*.swift`)**:
    - Opt-in via `CBv2MTPDynamicTreeVerifying`
      (`supportsDynamicTreeVerify(rows:) -> Bool`, default `false`, forwarded
      through `CBv2SteppableLanguageModelAdapter`, fail-closed when split-K
      paged partitioning is active).
    - Supports `W=3` root-fork (`[carry, d1_top1, d1_top2]`) and `W=4`
      root-fork (`[carry, d1_top1, d2_top1, d1_top2]`) / depth-1 fork
      (`[carry, d1_top1, d2_top1, d2_top2]`) with bit-exact paged KV branch
      promotion (`promoteSiblingBranch`) and conv write-fence synchronization
      (`syncWriteFences`).
    - Rollback switch: `DARKBLOOM_INKLING2_SIBLING_VERIFY=0` (default ON;
      disables both `k3Enabled` and `k3Depth1Enabled`).
  - **Dynamic verification row-skipping (`Inkling2RowSkip.swift`,
    `CBv2MTPVerificationRowLimit.swift`, `Inkling2CBv2.swift`,
    `Inkling2KernelsExperts.swift`, `Inkling2KernelsLayer.swift`,
    `Inkling2Model.swift`, `CBv2CertifiedTokens.swift`, `EngineLoopV2+MTP*.swift`)**:
    - Skips unused verify-window rows when a round's device-resolved row count
      is shorter than the compiled window (`DARKBLOOM_INKLING2_ROW_SKIP=0`
      disables).
  - **Per-request prompt suffix n-gram drafting (`CBv2PromptSAM.swift`,
    `CBv2MTPRoundDriver.swift`, `EngineLoopV2+MTP*.swift`)**:
    - Bounded per-request 4-gram/8-gram suffix index (`maxPromptTokens =
      32,768`, `maxActiveRequests = 32`, strict per-request isolation, evicted
      on completion/cancellation/eviction and driver `reset()`).
    - Rollback switch: `DARKBLOOM_INKLING2_PROMPT_SAM=0` (default ON).
  - **Post-verify device-outcome speculation overlap & prefill CB limits
    (`MTPContractsV2.swift`, `CBv2MTPRoundDriver.swift`,
    `CBv2MTPDepthController.swift`, `CBv2DecodeCommandBuffers.swift`,
    `EngineLoopV2.swift`, `EngineLoopV2+MTP*.swift`, `Inkling2DSparkDrafter.swift`,
    `Inkling2CBv2.swift`)**:
    - Uses `CBv2MTPDeviceOutcomeSpeculating` / `CBv2MTPEarlyProjecting`
      (`mtpSpeculateDeviceOutcomeAfterVerify(_:driver:earlyContext:)`) with zero
      symbol collision against `#580`'s `CBv2MTPPostVerifySpeculating` /
      `mtpSpeculateAfterVerify`.
    - Overlaps single-slot DSpark speculation and `pendingMTPPostFinalize` with
      the target's verify command buffer (`DARKBLOOM_INKLING2_POST_VERIFY_OVERLAP=0`
      disables).
    - Adds `CBv2DecodeCommandBuffers.prefillCommandBufferLimits` (`nil` by
      default for all models, delegating to PR 1's canonical
      `Inkling2PrefillSwitches` for `DARKBLOOM_INKLING2_PREFILL_CB_OPS`: unset
      or `<= 0` keeps MLX defaults, positive `N` sets
      `(operations: N, megabytes: 1 << 20)`).
    - Migrates every `Libraries/MLXLLM/Models/Inkling2/` env switch onto
      `Inkling2Env` (zero raw `ProcessInfo.processInfo.environment` reads
      outside `Inkling2Env.swift`) with a single canonical `DARKBLOOM_*` name
      per switch, and defaults untested M5 NAX DSpark MLP
      (`DARKBLOOM_INKLING2_DSPARK_NAX_MLP`) and direct-KV SDPA
      (`DARKBLOOM_INKLING2_DSPARK_SDPA_DIRECT`) paths OFF (opt-in `=1`).
- **Resident GPU memory note (production Inkling 2 Mini geometry: `V = 200,058`,
  `M = 60,274`, `K = 2,304`, `R = 256`):**
  - Target-only (no DSpark drafter loaded): **`0 B`** additional GPU residency.
  - `Inkling2DSparkShortlist` (`rows`, `tokens`, `foldBias`, Q4 `foldWeight` /
    `foldScales` / `foldBiases`): **`9,282,196 B` (`8.85 MiB`)**.
  - `Inkling2DSparkFoldedHead` `shortlistFoldW` + `shortlistFoldScales` (SymQ2
    default, `blks = 1,884`): **`4,340,736 B` (`4.14 MiB`)**.
  - `Inkling2CertifiedHead.ShortlistQ3` (`blks = 15,069`, `ni = 9`, built lazily
    when `DARKBLOOM_INKLING2_DSPARK_VQ != 0`):
    - Default (non-NAX 3-bit LM8-g32-s4, because PR 3 defaults
      `DARKBLOOM_INKLING2_CERTIFIED_NAX` OFF): **`54,489,504 B`
      (`51.97 MiB`)** -> combined shortlist + 1TPR fold total
      **`68,112,436 B` (`64.96 MiB`)**.
    - Opt-in M5 NAX (`DARKBLOOM_INKLING2_CERTIFIED_NAX=1` on M5, `2.25 bpw`
      VQ225): **`39,299,952 B` (`37.48 MiB`)** -> combined shortlist + 1TPR
      fold total **`52,922,884 B` (`50.47 MiB`)**.
  - `DARKBLOOM_INKLING2_DSPARK_VQ=0` drops `shortlistFold` + `ShortlistQ3` to
    `9,282,196 B` (`8.85 MiB`); `DARKBLOOM_INKLING2_DSPARK_SHORTLIST=0` drops
    all shortlist residency to **`0 B`**.
  - DSpark Layer-0 seed tables (`seedTable` / `rowExactSeedTable`, `~1.92 GiB`)
    remain **`0 B` by default** (gated by PR 3's default-OFF
    `DARKBLOOM_INKLING2_L0_PRECOMPUTE=1` + `>= 96 GiB` host RAM).
  - `CBv2PromptSAM` is CPU-only (`0 B` GPU) and bounded to 32 active requests
    x 32,768 tokens.
- Tests: `Inkling2DSparkTreeAndOverlapSwitchesTests`,
  `Inkling2DSparkTreeAndOverlapPR4Tests`.
