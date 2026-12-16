### Inkling 2 Mini: 0-ULP decode codecs, 8-SG paged attention, and fused decode layer hardening

- Ports the Inkling 2 Mini decode lossless codec, 8-simdgroup split-phase paged
  attention, and decode layer fusion stack from the frozen challenge winner
  (`ff3ebdaa`, stacked on `#597` @ `0dbfc212`, excluding PR 3 certified
  projections / stepper top-K / layer-0 vocab precompute and PR 4 sibling
  verify / PromptSAM / DSpark Q4-VQ):
  - **Opt-in GPU-verified `0-ULP` lossless codecs (default OFF:
    `DARKBLOOM_INKLING2_LOSSLESS_CODEC=1` to enable)** with automatic raw
    fallback on any mismatch and full eviction on
    `Inkling2Model.invalidateDecodeProjections()` / `deinit`:
    - `Inkling2BytesProjection`: 12-bit BF16 window + outlier escapes for decode
      projections, fused `outputGate` + `oProj` + `postAttnConv`, and `lmHead`
      prefill GEMV (`DARKBLOOM_INKLING2_LOSSLESS_CODEC=1` opt-in; per-feature
      opt-outs `DARKBLOOM_INKLING2_CODED_PROJECTIONS=0`,
      `DARKBLOOM_INKLING2_OPROJ_POSTATTN=0`,
      `DARKBLOOM_INKLING2_PREFILL_UNEMBED=0`).
    - `Inkling2NVFP4Scales5`: `SC5_MODE6` / `SC5_MODE3` NVFP4 scale compression
      and `Inkling2ExpertWeightTiles` (`WTILE`/`BITREV`) expert bank repacking
      (`DARKBLOOM_INKLING2_LOSSLESS_CODEC=1` opt-in; per-feature opt-outs
      `DARKBLOOM_INKLING2_NVFP4_SC5=0`, `DARKBLOOM_INKLING2_SC5_MODE6=0`
      [falls back to mode-1 packed scales], `DARKBLOOM_INKLING2_DEC_BITREV=0`,
      `DARKBLOOM_INKLING2_EXPERT_WTILE_UP=0`,
      `DARKBLOOM_INKLING2_EXPERT_WTILE_DOWN=0`).
    - `Inkling2MXPlane`: MXFP8 `SC3` plane encoding and compressed scale
      decoding (`DARKBLOOM_INKLING2_LOSSLESS_CODEC=1` opt-in; per-feature
      opt-outs `DARKBLOOM_INKLING2_MXFP8_SC3=0`,
      `DARKBLOOM_INKLING2_MX_PLANE=0`).
    - `Inkling2Fused` 65,536-entry BF16 SwiGLU LUT (`512 KiB` per cap pair)
      defaults **OFF** (`DARKBLOOM_INKLING2_LUT_SWIGLU=1` to opt in) and is
      evicted on `invalidateDecodeProjections()` / `deinit`.
  - **8-simdgroup split-phase paged attention** (`fused8Body`, `split8Body`,
    `sequential8Body`, `fused8PrepBody` through `Inkling2KernelAttentionCore`
    plus a lazy-KV `PagedLayerCache.attendWithModelKernel` overload so fused
    prep never builds or submits unfused `attentionPrepKernel` graphs on the
    happy path), gated by `DARKBLOOM_INKLING2_PAGED8=0` and
    `DARKBLOOM_INKLING2_FUSED_ATTN_PREP=0`.
    - `w21RingBias` (`DARKBLOOM_INKLING2_W21_RING_BIAS=0`) is strictly bounded to
      `extent == 1024 && l >= 64 && l <= extent` and falls back cleanly at
      `l = 2048` and `l = 4096`.
    - Fixes two M1–M4 prefill bugs surfaced on M4 Max: (1) non-NAX prefill chunks
      preserve `fusedWriteTokens = 0` so `PagedLayerCache` scatters KV pages
      before multi-TG `.sequential` reads them; (2) fused prefill output-gate
      epilogues keep MLX's default `ensureRowContiguous: true` so unevaluated
      transposed inputs are never misread under stale pre-eval strides.
  - **Unified `Inkling2Env`, tenant isolation & `<= 24 KB` non-NAX TG cap**:
    - Routes every environment switch in `Libraries/MLXLLM/Models/Inkling2/`
      through PR 1's unified `Inkling2Env` (whitespace-trimmed boolean/integer
      parsing; zero raw `ProcessInfo.processInfo.environment` reads outside
      `Inkling2Env.swift`).
    - Moves `lastExpertIds` off shared `PreparedLayer` onto per-step
      `StepContext.PassRoutingHint` and scopes `prevExpertIdsBySlot` by weak
      `CBv2SequenceKV` identity + monotonic `(offset, length)` with automatic
      eviction on release, deallocation, prefix-checkpoint rollback, and
      per-sequence `cbv2RecurrentPrefill` entry (preserving concurrent decode
      slot hints).
    - Enforces `<= 24,576 B` threadgroup memory across every non-NAX Metal kernel
      (`split8Body`, `fused8Body`, `sequential8Body`, `fused8PrepBody`,
      `routerFusedOneRow`, `routerFusedMultiRow`, `transformedGemvKernel`,
      `mixDownKernel`), catching and gating real `> 24 KB` configurations
      (`fused8PrepBody` at `headDim = 256` and `mixDownKernel` FP32 outputs at
      `H = 2304, S = 7, NQ = 3`).
- **Resident GPU memory note (default OFF; opt-in follow-up in `d-inference`):**
  Lossless decode codecs default **OFF** (`0 B` extra residency until
  `DARKBLOOM_INKLING2_LOSSLESS_CODEC=1` is explicitly set). When opted in,
  codec caches retain sidecar buffers alongside raw weights for model lifetime
  (freed on `invalidateDecodeProjections()` / `deinit`).
  For Inkling 2 Mini checkpoint geometry (24 layers: 18 sliding + 6 full, 12
  loop layers, 20 NVFP4 layers `0..19` + 4 MXFP8 layers `20..23`, `H = 2304`,
  `heads = 24`, `kvHeads = 8`, `headDim = 128`, `dRel = 16`, `E = 128`,
  `I = 1152`, `V = 131072`):
  - `Inkling2BytesProjection` retains BOTH `packed` (75% of BF16) AND
    `packedPreTile`/`packedTile` (75% of BF16) = **~150%** of raw BF16 on
    pre-tiled attention input + `oProj` banks (`1,934,917,632 B` / `1.80 GiB`),
    and **~75%** of raw BF16 on non-tiled banks (`lmHead`, routers, loop
    controllers: `471,564,288 B` / `449.72 MiB`) — subtotal `2,406,481,920 B`
    (`2.24 GiB`, plus `< 1%` outlier escape tables).
  - NVFP4 `Inkling2ExpertWeightTiles` (`gateUp` + `down`, 100% of NVFP4 expert
    weights across 20 layers) = `10,192,158,720 B` (`9.49 GiB`), plus
    `Inkling2NVFP4Scales5` (`SC5_MODE6`/`SC5_MODE1` + `SC5_MODE3`, 55.6–66.7%
    of scales) = `754,974,720–849,346,560 B` (`0.70–0.79 GiB`).
  - MXFP8 `Inkling2MXPlane` (`gateUp` + `down`, 100% of MXFP8 expert weights
    across 4 layers) = `4,076,863,488 B` (`3.80 GiB`), plus `SC3` scales
    (44.4% of scales) = `56,623,104 B` (`0.05 GiB`).
  - `Inkling2Kernels.halfCopies` (optional FP32 router/projection half copies)
    `< 20 MiB`.
  - **Grand total extra resident GPU memory when opted in (`=1`):**
    **`~16.3–16.4 GiB` (`~17.5–17.6 GB`)** on top of base checkpoint weights
    (`0 B` by default). Keep `DARKBLOOM_INKLING2_LOSSLESS_CODEC` off by default
    until `d-inference` `SlotSizingSnapshot` / `Inkling2MemorySizingTests`
    budgets these sidecar buffers.
- Tests: `Inkling2PrefillSwitchesTests`, `Inkling2DecodeSwitchesTests`,
  `Inkling2DecodeCodecsAndPaged8Tests`.
