### Qwen 3.5/3.6/3.8 VL vision tower fast path (default off)

- `DARKBLOOM_QWEN35_VISION_FAST_PATH=1` (or `true`, `yes`, `on`) opts the
  Qwen 3.5/3.6/3.8 vision tower (`qwen3_5*`, `qwen3_6*`, `qwen3_8*` vision
  contracts on M3/M4/M5 GPU families) into an exact fast path: the per-patch
  bilinear position corners, rotary coordinate indices and attention segment
  boundaries are built on the host once per forward, and one cos/sin rotary
  table is shared across every vision block instead of recomputed for Q and K
  in each block. The parent computes those tables with MLX graph ops and reads
  the segment tensor back in every block. Outputs and deepstack features keep
  their bits (host table parity, shared-table parity across f32/f16/bf16, and
  tiny-tower off/on parity with a dispatch probe in
  `Qwen35VisionFastPathTests`). Unset or any other value restores the parent
  tower byte for byte; other model types and unknown chip families never
  enable it. A lane-only timing harness is in
  `Tests/MLXLMTests/Qwen35VisionFastPathBenchTests.swift` and
  `benchmarks/qwen35-vision-fast-path/`.
