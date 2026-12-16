### Inkling 2 Mini: Certified LM head and opt-in RAM-gated Layer-0 precompute

- Ports PR 3 from the frozen challenge winner (`ff3ebdaa`, stacked on `#598` @
  `27b90890`, excluding PR 4 sibling verify / PromptSAM / DSpark Q4-VQ-shortlist
  / `Inkling2RowSkip` / `pendingMTPPostFinalize`, static pools, and all
  `EngineLoopV2*.swift` / `EngineV2.swift` / `CBv2Contracts.swift` /
  `Paged/*` / sibling-model files):
  - **Certified branch-and-bound LM head (`Inkling2BytesCertified.swift`)**:
    - Upgrades the certified unembedding to LM16-g32 int4 + non-NAX warp-block +
      int8 + fused Stage 1/1.5/2/3 kernels (`<= 24,576 B` non-NAX threadgroup
      memory across all 23 non-NAX kernels, parsed directly from the live MSL
      `threadgroup` declarations) and an opt-in M5-gated deterministic 4-SG NAX
      `H256 + 4D-SignSym` Stage 1 (`naxSg4TgLutStage1Kernel`, no wall-clock
      startup trials or dead SIMT/signed variants).
    - All `MLXLLM/Models/Inkling2/` environment reads route through PR 1's
      unified `Inkling2Env` parser (whitespace-trimmed `0`/`false`/`off`/`no` vs
      `1`/`true`/`on`/`yes`); `CBv2CertifiedTokens.swift` in `MLXLMCommon` uses
      matching whitespace-trimmed parsing for `DARKBLOOM_CERTIFIED_TOKENS`.
    - Complete switch table (one canonical `DARKBLOOM_*` name per switch):
      - `DARKBLOOM_INKLING2_CERTIFIED_HEAD` (bool, default ON; legacy
        `DARKBLOOM_INKLING2_CERTIFIED` also disables when `0`): disables the
        certified head (`0 B` sidecars).
      - `DARKBLOOM_CERTIFIED_TOKENS` (bool, default ON): disables the CBv2
        certified-token offer seam.
      - `DARKBLOOM_INKLING2_CERTIFIED_NAX` (bool, **default OFF**, opt-in `=1`):
        enables the M5 NAX `H256 + 4D-SignSym` Stage 1 + Stage 3 greedy path
        until M5 silicon runs verify Stage 1, seed prep, and end-to-end
        `greedyNax` parity.
      - `DARKBLOOM_INKLING2_LM16_WARPBLK` (bool, default ON): contiguous
        warp-blocked LM16 int4 layout (`0-ULP`).
      - `DARKBLOOM_INKLING2_CERTIFIED_LM16_P2` (bool, default ON): single-pass
        LM16 FP16 LUT path (`0-ULP`).
      - `DARKBLOOM_INKLING2_LM16_SLC_TOUCH` (bool, default OFF): optional SLC
        pre-touch of warp-blocked LM16 codes (`0-ULP`).
      - `DARKBLOOM_INKLING2_TAU_SPEC_SEARCH` (bool, default ON): simdgroup-
        parallel speculative threshold binary search in
        `fusedExactTauCompactKernel` (`0-ULP`).
      - `DARKBLOOM_INKLING2_CERTIFIED_FORCE_FALLBACK` (bool, default OFF,
        tests only): forces full-vocabulary fallback on temperature-only rows.
      - `DARKBLOOM_INKLING2_CERTIFIED_BM` (int, default `8`, valid `4` or `8`):
        simdgroups per threadgroup in `proxyGemvMultiKernel`.
      - `DARKBLOOM_INKLING2_CERT_TAIL_OPT` (int bitmask, default `6`, `0...7`:
        bit 0 = `compactFastU4`, bit 1 = `fusedExactTauCompact`, bit 2 =
        `PRE_SEED`; `"0"` disables).
      - `DARKBLOOM_INKLING2_CERT_OPT` (int bitmask, default `2`, `0...7`:
        bit 1 selects `SLIM_UNR` in `adaptiveExactSelectKernel`; `"0"`
        disables).
      - `DARKBLOOM_INKLING2_NAX_SLC_TOUCH_MB` (int, default `4`, `0...256`):
        concurrent SLC pre-touch (MB) of `nax4dPack` when NAX is opted in.
      - `DARKBLOOM_INKLING2_CERT_RC1_CAP` (int, default `512`, `0...512`):
        NAX Stage-1 `rowCand1` overflow threshold.
      - `DARKBLOOM_INKLING2_CERTIFIED_ROWS` (int, default `8`, `0...64`) and
        `DARKBLOOM_INKLING2_CERTIFIED_RACE_ROWS` (int, default `8`, `0...64`):
        maximum decode batch sizes for greedy and temperature-only rows.
    - Full sidecar eviction on `Inkling2Model.invalidateDecodeProjections()` and
      `deinit`, and strict `[B, 1, K]` decode-step shape guard in
      `Inkling2Model.certifiedLogits(_:)`.
  - **Opt-in RAM-gated Layer-0 vocabulary precompute (`Inkling2Model.swift`,
    `Inkling2CBv2.swift`, `Inkling2KernelsLayer.swift`, `Inkling2DSpark.swift`,
    `Inkling2DSparkCBv2.swift`, `Inkling2DSparkDrafter.swift`)**:
    - `Inkling2TextModel.prepareFirstVisit()` and
      `Inkling2DSparkModel.prepareSeedTable(_:normedEmbedding:)` are **default
      OFF** (`0 B` allocated) until `d-inference` budgets the `6.000 GiB`
      residency in `SlotSizingSnapshot`.
    - Opt-in via `DARKBLOOM_INKLING2_L0_PRECOMPUTE=1`, still gated by the
      single `Inkling2Layer0Precompute.isActive(...)` check to hosts with
      `ProcessInfo.processInfo.physicalMemory >= 96 GiB` (`96 * 1024^3 B`).
      Per-table sub-switches (active only when master is opted in):
      `DARKBLOOM_INKLING2_FIRST_VISIT_TABLE=0`,
      `DARKBLOOM_INKLING2_DSPARK_SEED_TABLE=0`.
    - Verified bit-exact (`0-ULP`) on GPU before installation — including
      comparing seeded `blockHidden` against live `blockHidden` built from
      `target.dsparkNormedEmbedding` (`Inkling2StageFusion.rmsNormCast` fused
      kernel at `H = 2304`) — and evicted 100% on
      `invalidateDecodeProjections()` / `invalidateSeedTable()` / `deinit`.
- **Resident GPU memory accounting:**
  For production Inkling 2 Mini checkpoint geometry (`V = 201,024`, `H = 2,304`,
  Layer-0 shared projection `N = 8,600`, DSpark Layer-0 QKV `5,120`, bf16):
  - **Default configuration (`DARKBLOOM_INKLING2_L0_PRECOMPUTE` unset,
    `DARKBLOOM_INKLING2_CERTIFIED_NAX` unset):**
    - Layer-0 precompute: **`0 B`** (default OFF).
    - M5 NAX `H256 + 4D-SignSym` sidecars: **`0 B`** (default OFF).
    - Base LM16 int4 + int8 + warp-block + softcap envelopes
      (`Inkling2CertifiedHead`; `0 B` with
      `DARKBLOOM_INKLING2_CERTIFIED_HEAD=0`): `721,256,448 B` (`687.84 MiB`) +
      `238,816,512 B` (`227.75 MiB`) = **`960,072,960 B` (`915.60 MiB` /
      `0.894 GiB`)** (`+98.7 MiB` vs baseline `816.9 MiB` int6+int8).
  - **Opt-in footprints (when explicitly enabled):**
    - `DARKBLOOM_INKLING2_L0_PRECOMPUTE=1` (`>= 96 GiB` hosts with DSpark):
      `prepareFirstVisit()` `4,383,931,392 B` (`4.083 GiB`) +
      `prepareSeedTable` `2,058,496,000 B` (`1.917 GiB`) = **`6,442,427,392 B`
      (`6.000 GiB`)**.
    - `DARKBLOOM_INKLING2_CERTIFIED_NAX=1` (M5 only, warp-block skipped):
      `721,256,448 B` + `175,704,192 B` (`167.56 MiB`) = **`896,960,640 B`
      (`855.41 MiB`)**.
- Tests: `Inkling2CertifiedHeadAndL0SwitchesTests`,
  `Inkling2CertifiedHeadPR3Tests`.
