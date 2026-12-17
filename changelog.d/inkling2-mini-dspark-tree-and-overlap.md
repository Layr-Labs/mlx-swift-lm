### Inkling 2 Mini: DSpark tree drafting, sibling verification, shortlist/VQ kernels, PromptSAM, and post-verify async overlap

- Ports PR 4 from the frozen challenge winner (`ff3ebdaa`, rebased cleanly onto
  hardened `#599` @ `4c211883`, keeping PR 5 prewarm / parity bench cleanly
  separate and touching zero `Package.*`, `mlx-swift`, `PagedSegmentTransfers`,
  or sibling-model files):
  - **Default-OFF SDK safety policy (matching PRs 1–3):**
    - Every new PR 4 compute, quantization, unbudgeted memory, speculation,
      overlap, burst-depth (`DARKBLOOM_INKLING2_BURST_STREAK`, default `-1`),
      certified MTP verify (`DARKBLOOM_CBV2_MTP_CERTIFIED_VERIFY`, default `0`),
      and dynamic-tree switch defaults **OFF** in the SDK (`0 B` additional
      default GPU residency; default rectangular MTP verify preserves full
      logits and `policyTopTwo`). Downstream `d-inference` explicitly opts in
      per RAM tier.
    - **Default-ON exact greedy prefill certified offers:** Single-row greedy
      sampling prefill chunks without constraints, `reasoningBudget`, logprobs,
      penalties, bias, or diagnostics offer the mathematically exact certified
      greedy head (`0 B` added residency; reversible via
      `DARKBLOOM_CERTIFIED_TOKENS=0` or `DARKBLOOM_INKLING2_CERTIFIED_HEAD=0`
      / legacy `DARKBLOOM_INKLING2_CERTIFIED=0`).
    - All test overrides use Swift `@TaskLocal` (zero process-global mutable
      override statics; zero hot-path `NSLock` on `PagedAttentionKernel`).
  - **DSpark shortlist, Q3/2.25-bpw VQ base logits, and 1TPR SWAR folded head
    (`Inkling2DSparkShortlist.swift`, `Inkling2BytesCertified.swift`,
    `Inkling2DSpark.swift`, `Inkling2DSparkCBv2.swift`)**:
    - Ships the 60,274-token (`200,058`-vocab bitmap) `Inkling2DSparkShortlist`
      (opt-in `DARKBLOOM_INKLING2_DSPARK_SHORTLIST=1`, default OFF).
    - Adds `packShortlistQ3Kernel` / `dsparkShortlistQ3Kernel` (3-bit LM8-g32-s4
      non-NAX) and `packShortlistVQKernel` / `dsparkShortlistVQKernel` (M5 NAX
      `2.25 bpw` FWHT-256 antipodal 4D-VQ when `naxWBar != nil`), plus
      `packFold1TPRKernel` / `foldArgmax1TPRKernel` (1-thread-per-row SWAR
      SymQ2/SymQ4 folded head) and `<= 24,576 B` non-NAX threadgroup memory
      ceilings audited directly from live registered MSL across every PR 4
      kernel.
    - Guarded vector alignment for unaligned shortlist widths (`N % 4 != 0`),
      Metal `static_assert` invariants (`!(SILU_MUL && SK > 1)`, `NSG == 1`,
      `R == 256`, `HALF / 32 <= 4`, `M <= 8`), templated `VOCAB_LIMIT`,
      ceiling bit-packed strides, and full derived-weight eviction on
      `Inkling2DSparkModel.update(parameters:)` / `invalidateDerivedWeights()`
      / `Inkling2CertifiedHead.invalidateShortlistCaches()` / `deinit`.
    - Opt-in switches (all default OFF / 16-bit):
      `DARKBLOOM_INKLING2_DSPARK_VQ=1`, `DARKBLOOM_INKLING2_CERTIFIED_DSPARK_Q4=1`,
      `DARKBLOOM_INKLING2_DSPARK_BITS`, `DARKBLOOM_INKLING2_DSPARK_FUSED_KERNELS=1`,
      `DARKBLOOM_INKLING2_DSPARK_APPROX_BASE`, `DARKBLOOM_INKLING2_DSPARK_CONTIGUOUS_KV=1`,
      `DARKBLOOM_INKLING2_DSPARK_NAX_MLP=1`, `DARKBLOOM_INKLING2_DSPARK_SDPA_DIRECT=1`.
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
      promotion (`promoteSiblingBranch`, checking `dstPos >= oldestValidPosition`
      on sliding-window ring wrap) and conv write-fence synchronization
      (`syncWriteFences`).
    - Opt-in switches (default OFF): `DARKBLOOM_INKLING2_SIBLING_VERIFY=1`
      (gates both `k3Enabled` and `k3Depth1Enabled`),
      `DARKBLOOM_INKLING2_SIB_PROMOTE_BATCH=1`.
  - **Dynamic verification row-skipping (`Inkling2RowSkip.swift`,
    `CBv2MTPVerificationRowLimit.swift`, `Inkling2CBv2.swift`,
    `Inkling2KernelsExperts.swift`, `Inkling2KernelsLayer.swift`,
    `Inkling2Model.swift`, `CBv2CertifiedTokens.swift`, `EngineLoopV2+MTP*.swift`)**:
    - Skips unused verify-window rows when a round's device-resolved row count
      is shorter than the compiled window (opt-in `DARKBLOOM_INKLING2_ROW_SKIP=1`,
      default OFF).
  - **Per-request prompt suffix n-gram drafting (`CBv2PromptSAM.swift`,
    `CBv2MTPRoundDriver.swift`, `EngineLoopV2+MTP*.swift`)**:
    - Bounded per-request 4-gram/8-gram suffix index (`maxPromptTokens =
      32,768`, `maxActiveRequests = 32`, strict per-request isolation, evicted
      on completion/cancellation/eviction and driver `reset()`).
    - Opt-in switch (default OFF): `DARKBLOOM_INKLING2_PROMPT_SAM=1`.
  - **Post-verify device-outcome speculation overlap & prefill CB limits
    (`MTPContractsV2.swift`, `CBv2MTPRoundDriver.swift`,
    `CBv2MTPDepthController.swift`, `CBv2DecodeCommandBuffers.swift`,
    `EngineLoopV2.swift`, `EngineLoopV2+MTP*.swift`, `Inkling2DSparkDrafter.swift`,
    `Inkling2CBv2.swift`)**:
    - Uses `CBv2MTPDeviceOutcomeSpeculating` / `CBv2MTPEarlyProjecting`
      (`mtpSpeculateDeviceOutcomeAfterVerify(_:driver:earlyContext:)`) with zero
      symbol collision against `#580`'s `CBv2MTPPostVerifySpeculating` /
      `mtpSpeculateAfterVerify`, invalidating `verify.targetTokens` on
      `deferredNonFinite != nil` and guarding early-context speculation on
      greedy / no-constraint / no-stopStrings / remaining-budget headroom.
    - Overlaps single-slot DSpark speculation and `pendingMTPPostFinalize` with
      the target's verify command buffer (opt-in switches, all default OFF:
      `DARKBLOOM_INKLING2_POST_VERIFY_OVERLAP=1`,
      `DARKBLOOM_INKLING2_DSPARK_POST_VERIFY_SPEC=1`,
      `DARKBLOOM_CBV2_MTP_PRELAUNCH=1`,
      `DARKBLOOM_INKLING2_DEFER_RECURRENT_DROP=1`,
      `DARKBLOOM_CBV2_MTP_SKIP_DOUBLE_SUBMIT=1`).
    - Adds `CBv2DecodeCommandBuffers.prefillCommandBufferLimits` (`nil` by
      default; long-prefill preserves baseline `(operations: 0, megabytes: 0)`
      unless opted in via `DARKBLOOM_INKLING2_PREFILL_CB_OPS`), and bounds
      `DARKBLOOM_INKLING2_MTP_CB_MB` default to `1024 MiB` (replacing `1 TiB`).
    - Consolidates all env parsing onto `Inkling2Env` (0 raw
      `ProcessInfo.processInfo.environment` reads outside `Inkling2Env.swift`
      in `Libraries/MLXLLM/Models/Inkling2/`) and `CBv2MTPEnv`.
- **Resident GPU memory note (production Inkling 2 Mini geometry: `V = 200,058`,
  `M = 60,274`, `K = 2,304`, `R = 256`):**
  - Default SDK configuration (all PR 4 opt-in switches OFF): **`0 B`**
    additional GPU residency.
  - When explicitly opted in (`DSPARK_SHORTLIST=1`, `DSPARK_VQ=1`,
    `DSPARK_BITS=4`, `DSPARK_FUSED_KERNELS=1`):
    - `Inkling2DSparkShortlist` (`rows`, `tokens`, `foldBias`, Q4 `foldWeight` /
      `foldScales` / `foldBiases`): **`9,282,196 B` (`8.85 MiB`)**.
    - `Inkling2DSparkFoldedHead` `shortlistFoldW` + `shortlistFoldScales` (SymQ2
      1TPR): **`5,786,304 B` (`5.52 MiB`)** (SymQ4 1TPR: **`9,643,840 B` /
      `9.20 MiB`**).
    - `Inkling2CertifiedHead` shortlist Q3 cache (M1–M4 non-NAX, 3-bit
      LM8-g32-s4): **`65,095,920 B` (`62.08 MiB`)** (M5 NAX `2.25 bpw`
      FWHT-256 4D-VQ: **`43,397,280 B` / `41.39 MiB`**).
    - Evicted on `Inkling2DSparkModel.update(parameters:)` /
      `invalidateDerivedWeights()`,
      `Inkling2CertifiedHead.invalidateShortlistCaches()`,
      `Inkling2Model.invalidateDecodeProjections()`, and `deinit`.
