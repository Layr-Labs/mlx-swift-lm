# Qwen3.5/3.6/3.8 VL vision tower fast path

`DARKBLOOM_QWEN35_VISION_FAST_PATH` (default off) is an exact, opt-in vision
tower path for the Qwen 3.5/3.6/3.8 VLM contracts (`qwen3_5*`, `qwen3_6*`,
`qwen3_8*`). It is scoped to M3/M4/M5 GPU families (15/16/17); every other
vision model type, GPU family or unset/off value runs the parent tower
unchanged.

What the enabled path changes (all values are the parent expressions in the
same order, so outputs are bit-identical):

- Builds one shared `cos`/`sin` rotary table per forward instead of recomputing
  it for Q and K in every vision block.
- Builds the per-patch bilinear corner indices/weights, rotary coordinate
  indices and attention segment boundaries on the host once per forward.
- Passes host segment boundaries to attention instead of an MLX
  cumulative-sequence tensor read back (`asArray`) in every block.

## Analytical receipt (CPU-only, NOT hardware)

```bash
python3 benchmarks/qwen35-vision-fast-path/estimate.py \
  > benchmarks/qwen35-vision-fast-path/estimator-receipt.json
```

`estimator-receipt.json` is an expression-tree cost model for the production
27-layer / 1152-hidden / 16-head / head-dim-72 vision geometry; it is not a
timing measurement.

## Correctness suite

Run on a cleared machine (one suite at a time), with the rollback switch unset
or set to `0`:

```bash
MLX_ENABLE_TF32=0 DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1 \
  taskpolicy -b nice -n 19 \
  swift test --build-system native --jobs 4 --disable-automatic-resolution \
  --filter Qwen35VisionFastPathTests
```

The suite checks parser/scope gates, host tables against the parent MLX
expressions (bitwise), shared rotary-table parity across f32/f16/bf16, and
tiny-tower off/on output plus deepstack parity with a dispatch probe proving
the fast path (not only the parent) ran.

## Lane-only timing bench (T3-HW/GPU lane; UNRUN until assigned)

```bash
MLX_ENABLE_TF32=0 DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1 \
  DARKBLOOM_RUN_QWEN35_VISION_BENCH=1 \
  DARKBLOOM_QWEN35_VISION_BENCH_RECEIPT=$PWD/vision-bench-receipt.json \
  taskpolicy -b nice -n 19 \
  swift test --build-system native --jobs 4 --disable-automatic-resolution \
  --filter Qwen35VisionFastPathBenchTests
```

Defaults: depth 27, 7 interleaved off/on repetitions, one image grid
`THW(1, 80, 64)` (1,280 vision tokens), production `qwen3_5` geometry with
synthetic random weights (no checkpoint download). Overrides:

- `DARKBLOOM_QWEN35_VISION_BENCH_DEPTH` (for example `2` quick check)
- `DARKBLOOM_QWEN35_VISION_BENCH_REPS`
- `DARKBLOOM_QWEN35_VISION_BENCH_GRIDS` (`t,h,w;t,h,w;...`, for example
  `1,80,64;1,80,64` for two images or `4,32,32` for a video grid)
- `DARKBLOOM_QWEN35_VISION_BENCH_MODEL_TYPE` (default `qwen3_5`)

The bench asserts bitwise equality of the off/on outputs and writes a JSON
receipt. Real-model off/on token parity and M5/co-loaded peak memory are
separate qualification items for the M5 lane.
