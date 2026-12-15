### Inkling 2 Mini: 0-ULP decode codecs, 8-SG paged attention, and fused decode layer hardening

- Ports the Inkling 2 Mini decode lossless codec, 8-simdgroup split-phase paged
  attention, and decode layer fusion stack from the frozen challenge winner
  (`ff3ebdaa`, stacked on `#597` @ `01c9a417`, excluding PR 3 certified
  projections / stepper top-K / layer-0 vocab precompute, PR 4 sibling verify /
  PromptSAM / DSpark Q4-VQ, and all shared `MLXLMCommon` / static pool edits):
  - **GPU-verified `0-ULP` lossless codecs** with automatic raw fallback on any
    mismatch and full eviction on `Inkling2Model.invalidateDecodeProjections()` /
    `deinit`:
    - `Inkling2BytesProjection`: 12-bit BF16 window + outlier escapes for decode
      projections, fused `outputGate` + `oProj` + `postAttnConv`, and `lmHead`
      prefill GEMV (`DARKBLOOM_INKLING2_LOSSLESS_CODEC=0` /
      `DARKBLOOM_INKLING2_CODED_PROJECTIONS=0` /
      `DARKBLOOM_INKLING2_OPROJ_POSTATTN=0` /
      `DARKBLOOM_INKLING2_PREFILL_UNEMBED=0`).
    - `Inkling2NVFP4Scales5`: `SC5_MODE6` / `SC5_MODE3` NVFP4 scale compression
      and `Inkling2ExpertWeightTiles` (`WTILE`/`BITREV`) expert bank repacking
      (`DARKBLOOM_INKLING2_LOSSLESS_CODEC=0` / `DARKBLOOM_INKLING2_NVFP4_SC5=0` /
      `DARKBLOOM_INKLING2_SC5_MODE6=0` / `DARKBLOOM_INKLING2_DEC_BITREV=0` /
      `DARKBLOOM_INKLING2_EXPERT_WTILE_UP=0`).
    - `Inkling2MXPlane` and `Inkling2MX8Pair6`: MXFP8 `SC3` plane encoding and
      paired scale decoding (`DARKBLOOM_INKLING2_LOSSLESS_CODEC=0` /
      `DARKBLOOM_INKLING2_MXFP8_SC3=0` / `INK2_MX_PLANE=0`).
  - **8-simdgroup split-phase paged attention** (`fused8Body`, `split8Body`,
    `sequential8Body`, `fused8PrepBody` through `Inkling2KernelAttentionCore`
    with zero `MLXLMCommon` changes), gated by `DARKBLOOM_INKLING2_PAGED8=0`
    and `DARKBLOOM_INKLING2_FUSED_ATTN_PREP=0`.
    - `w21RingBias` (`DARKBLOOM_INKLING2_W21_RING_BIAS=0`) is strictly bounded to
      `extent == 1024 && l >= 64 && l <= extent` and falls back cleanly at
      `l = 2048` and `l = 4096`.
    - Fixes two M1–M4 prefill bugs surfaced on M4 Max: (1) non-NAX prefill chunks
      preserve `fusedWriteTokens = 0` so `PagedLayerCache` scatters KV pages
      before multi-TG `.sequential` reads them; (2) fused prefill output-gate
      epilogues keep MLX's default `ensureRowContiguous: true` so unevaluated
      transposed inputs are never misread under stale pre-eval strides.
  - **Tenant isolation & `<= 24 KB` non-NAX TG cap**:
    - Moves `lastExpertIds` off shared `PreparedLayer` onto per-step
      `StepContext.PassRoutingHint` and scopes `prevExpertIdsBySlot` by weak
      `CBv2SequenceKV` identity + monotonic `(offset, length)` with automatic
      eviction on release, deallocation, prefix-checkpoint rollback, and
      `cbv2RecurrentPrefill` entry.
    - Enforces `<= 24,576 B` threadgroup memory across every non-NAX Metal kernel
      (`split8Body`, `fused8Body`, `sequential8Body`, `fused8PrepBody`,
      `routerFusedOneRow`, `routerFusedMultiRow`, `transformedGemvKernel`,
      `mixDownKernel`), catching and gating real `> 24 KB` configurations
      (`fused8PrepBody` at `headDim = 256` and `mixDownKernel` FP32 outputs at
      `H = 2304, S = 7, NQ = 3`).
- **Resident GPU memory note (follow-up required in `d-inference`):**
  Default-on lossless codec caches retain sidecar buffers alongside raw weights
  for model lifetime (freed on `invalidateDecodeProjections()` / `deinit`),
  including BF16 coded dense projection + `lmHead` banks (~75–85% of covered
  BF16 projection bytes), repacked NVFP4 `Inkling2ExpertWeightTiles` (~100% of
  NVFP4 expert weight bytes) + compressed `SC5` scales (~63% of scale bytes),
  and `Inkling2MXPlane` / `Inkling2MX8Pair6` sidecars (~100% of MXFP8 expert
  bytes where enabled). Follow up in `d-inference` to account for these resident
  buffers in `SlotSizingSnapshot` / `Inkling2MemorySizingTests`, or disable via
  `DARKBLOOM_INKLING2_LOSSLESS_CODEC=0` on memory-constrained hosts.
- Tests: `Inkling2DecodeSwitchesTests`, `Inkling2DecodeCodecsAndPaged8Tests`.
