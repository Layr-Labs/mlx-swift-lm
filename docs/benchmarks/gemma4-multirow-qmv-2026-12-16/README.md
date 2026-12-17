# Gemma 4 multi-row quantized projection (LM head)

Date: 2026-12-16. Status: **default-off candidate; M5 per-geometry probe PASS; M5 ABBA/real-model unrun**.
Base: `feat/qwen4-ms-cache-hits` @ `70a1522f847e706f9e9bb7052df9cfe4f2cb2d48`.

## What changes

`Gemma4BatchDecodeProjection.project` evaluates explicit Gemma 4 decode frames
(`B` = 2…8 rows, one token each) and prefill frames (`L` tokens) a row at a
time: its leading-broadcast `quantizedMM` keeps `M = 1` per row so every row
computes the parent single-row `qmv` bytes. For the tied LM head
(`vocabSize = 262144`) each row therefore reads the whole quantized weight
matrix again; at `B` = 4–8 that is four to eight full reads of the 415 MB
(4-bit group 64), 461 MB (4-bit group 32) or 784 MB (8-bit) head per step.
Batch decode of group-32 (QAT-lattice) weights takes the parent `perRow` loop
for the same reason.

With exact `DARKBLOOM_GEMMA4_MULTIROW_QMV=1`, a new default-off Metal kernel
(`Gemma4MultiRowQMV`) reads each weight block once per threadgroup tile and
applies it to two (4-bit) or four (8-bit) input rows. Each row's arithmetic is
the parent `qmv` arithmetic: the same `load_vector`/`qdot` expressions and
rounding (`quantized.h`), the same 256-value blocks, lane-to-element mapping,
`simd_sum` reduction and FP32 accumulators. The kernel output is byte-identical
to the parent per-row `qmv` bytes for each row; there is no quality proof to
run because the numbers do not change.

```mermaid
flowchart LR
    W[Weight block] --> R1[Row 1 qmv]
    W --> R2[Row 2 qmv]
    W --> Rn[Row n qmv]
```

```mermaid
flowchart LR
    W[Weight block, loaded once] --> R1[Row 1 qmv]
    W --> R2[Row 2 qmv]
    W --> R3[Row 3 qmv]
    W --> R4[Row 4 qmv]
```

## Eligibility, guard and rollback

| Condition | Requirement |
|---|---|
| Switch | `DARKBLOOM_GEMMA4_MULTIROW_QMV=1`, exact `1` only, read once per process. Unset, `0`, `true` and any other value keep the parent route. |
| Outputs | `N >= 65536` and `N % 8 == 0` (the 262144-row LM head; smaller projections stay on the parent route where the weight already serves from cache). |
| Input rows | `M >= 2` (`B` = 2…8 decode frames; prefill rows when projected), shape `[M, 1, K]`. |
| Width | `K >= 256`, `K % 256 == 0`; 4-bit requires `K % 512 != 0` so the parent uses generic `qmv` (not the 16-value `qmv_fast`), 8-bit requires `K % 256 == 0` (`qmv_fast`, same 8-value geometry). Gemma 4 26B-A4B hidden 2816 and 5376 are covered. |
| Quantization | Affine 4 or 8 bits, group size 64 or 32, non-nil biases, `globalScale == nil`, `uint32` packed weight, matching `scales`/`biases` shapes. |
| Types | `bfloat16` or `float16` input, scales and biases. |
| Device / stream | GPU, default GPU stream. CPU, custom streams, other dtypes and shapes return `nil` to the parent. |
| Readiness | First eligible use per `(bits, groupSize, dtype)` runs the kernel on a 2×64×256 probe and compares its bytes with the parent broadcast `quantizedMM` on the current GPU. A Metal compile error or any byte mismatch logs once and keeps the parent route for the process. |

With the switch off, called hooks only test the process boolean: no kernel is
compiled, no probe runs, and the parent `Gemma4BatchDecodeProjection` bytes and
paths are unchanged for every model, chip and dtype.

### Dispatch sites

- `Gemma4BatchDecodeProjection.linear` / `.embedding`: after the explicit-frame
  `applies` check and the exact-class check, group-32 and group-64 quantized
  layers and embeddings try the kernel; if it returns `nil` (switch off,
  guard or readiness failure) the parent `supports`/`perRow` path runs
  unchanged. Custom `QuantizedLinear`/`QuantizedEmbedding` subclasses keep
  their override.
- `Gemma4BatchDecodeProjection.project`: direct callers — `Gemma4PrefillProjection.project`
  (group-64 prefill tokens) and `Gemma4TensorParallel` — pass through the same
  guard.
- Unchanged: `Gemma4PrefillProjection.linear` for group-32 prefill (parent
  batched QMM), default `callAsFunction` outside explicit frames, MTP drafters,
  attention/cache/expert paths, layer scheduling, cache identity and all
  shared defaults.

## Evidence taken (M3 Ultra lab, not M5)

- Parity (Python MLX harness against the parent `qmv`/`qmv_fast` source
  extracted from the pinned `quantized.h`): **252/252 cases bit-exact**:
  4-bit (R=4, MB=2) and 8-bit (R=2, MB=4), groups 64 and 32, `bfloat16` and
  `float16`, the five `(N,K)` pairs in the script (`(4096,2816)`, `(704,2816)`,
  `(512,2560)`, `(512,5376)`, `(64,256)`), skipping 4-bit `K % 512 == 0`
  (tested widths 4-bit `K = 2816, 5376, 256`; 8-bit
  `K = 2816, 2560, 5376, 256`), input rows `M = 1,2,3,4,5,8,13`. Command:

  ```bash
  MLX_ENABLE_TF32=0 python3 scripts/gemma4_multirow_qmv_lab.py --parity \
    --mlx-header <mlx-swift>/Source/Cmlx/mlx/mlx/backend/metal/kernels/quantized.h
  ```

- Microbenchmark (`--bench` on the same harness; M3 Ultra, host load average
  ~100 during the run, median of 10-launch batches, min of 8 ABBA rounds,
  per-launch ms; **lab microbenchmark, not an end-to-end TPS claim**):

  | bits | group | K | weight MB | M=2 parent → new (speedup) | M=4 | M=8 |
  |---|---|---|---|---|---|---|
  | 4 | 64 | 2816 | 415.2 | 1.699 → 1.146 ms (1.48x) | 2.959 → 1.925 (1.54x) | 5.140 → 3.105 (1.66x) |
  | 4 | 64 | 5376 | 792.7 | 2.573 → 1.582 (1.63x) | 4.946 → 2.804 (1.76x) | 9.546 → 5.519 (1.73x) |
  | 4 | 32 | 2816 | 461.4 | 1.863 → 1.765 (1.06x) | 3.440 → 2.122 (1.62x) | 5.934 → 3.360 (1.77x) |
  | 4 | 32 | 5376 | 880.8 | 3.324 → 2.018 (1.65x) | 5.755 → 3.101 (1.86x) | 10.545 → 5.708 (1.85x) |
  | 8 | 64 | 2816 | 784.3 | 2.466 → 1.458 (1.69x) | 5.236 → 1.584 (3.31x) | 9.668 → 3.004 (3.22x) |
  | 8 | 64 | 5376 | 1497.4 | 5.420 → 3.138 (1.73x) | 9.370 → 2.924 (3.20x) | 17.925 → 5.348 (3.35x) |

  `N = 262144` in every row. Outputs are `[M, 1, 262144]`. A `M=2` 4-bit
  group-32 sample was noisy under the loaded host; the 4-bit kernel tiles two
  input rows and the 8-bit kernel tiles four.

## M5 ABBA measurement plan (unrun)

1. **Device parity first.** On the M5 Ultra/Max, run the Swift kernel suite
   with `MLX_ENABLE_TF32=0 DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1` (one GPU job,
   normal QoS, `build-metallib.sh` staged exactly as CI does):
   `xcodebuild test -scheme mlx-swift-lm-Package -destination 'platform=macOS' -skipPackagePluginValidation -only-testing:MLXLMTests.KernelTests/Gemma4MultiRowQMVTests`.
   The suite checks switch parsing, the output-row/shape/width guards,
   byte parity through `Gemma4BatchDecodeProjection.linear`/`.embedding` and
   `Gemma4PrefillProjectionScope` for bits 4/8 × group 64/32 × bf16/fp16 ×
   M 2/3/4/8, and that the readiness probe refuses a kernel that fails to
   compile or writes different bytes. The production readiness probe must be
   green for every geometry before any timing. (The per-geometry probe suite
   above has since passed on M5 both arms; the ABBA steps below remain unrun.)
2. **Kernel ABBA.** Run `scripts/gemma4_multirow_qmv_lab.py --bench` on the
   same host with the pinned `quantized.h`; same weights/host, 8 ABBA rounds,
   report min per arm for bits 4/8 × group 64/32 × K 2816/5376 × M 2/4/8.
   Require ≥1.3x at M=4/8 (and no regression at M=2) on M5 before moving to
   end-to-end.
3. **Model ABBA.** One quiet M5 host, same model weights (26B-A4B 4-bit group
   64 and 8-bit) and binary, fresh process per leg, interleaved ABBA, switch
   unset vs `DARKBLOOM_GEMMA4_MULTIROW_QMV=1` before launch. Workloads: warm
   8K-context decode at B=1, 2, 4 and 8 (≥512 output tokens), greedy and
   fixed-seed sampled, plus the 4K/32K prompt leg. Record exact output token
   hashes, TTFT, per-request and aggregate output tok/s, and LM-head event
   counts. Acceptance: all token hashes identical across arms and legs,
   offline/unsampled LM-head speedup matches step 2, aggregate TPS not slower
   at any B, and a rollback leg (unset) reproduces parent bytes and timing.
4. **Provider forwarding (separate d-inference follow-up).** The switch is
   SDK-only; the provider LaunchAgent allowlist / `SDKFeatureDefaults` does not
   forward it. Do not forward until M5 token parity and ABBA pass.

## Per-geometry probe suite

`Tests/MLXLMTests/Kernel/Models/Gemma4MultiRowQMVProbeTests.swift` expands the
first-use readiness check into a full matrix on the GPU. Every case compares
the new route's output bytes with the parent broadcast `quantizedMM` and
prints a `GEMMA4_QMV_PROBE key=value ...` receipt line:

| Group | Matrix |
|---|---|
| Readiness | Production kernels for `(bits, group, dtype)` = 4/8 × 32/64 × BF16/FP16 (8 geometries), plus a broken-kernel isolation check that marks only its own bits unavailable. |
| Parity matrix | 8 geometries × widths `K = 256, 2816, 5376` × input rows `M = 2, 3, 4, 5, 7, 8, 9, 13` at `N = 64` (192 cases, including both kernels' odd-tile tails). |
| Production shapes | `N = 65,536` (the default minimum output rows) × `K = 2,816` × `M = 5` for all 8 geometries; `N = 262,144` × `K = 256` × `M = 5` for all 8; and the production head geometry `N = 262,144` × `K = 2,816` × `M = 5` for 4-bit and 8-bit group 64 BF16. |
| Dispatch frames | Decode-frame `linear` and `embedding` for 8 geometries × `M = 2, 3, 4, 5, 7, 8`; prefill-frame `linear` for 8 geometries × `M = 2, 3, 5, 8, 13` (group 64 BF16 on the new route, the other geometries on the parent route). |
| Guards | Switch off, `M < 2`, threshold and `N % 8`, width alignment (4-bit `K % 512 != 0`, 8-bit `K % 256 == 0`), unsupported bits/groups, nil biases, weight/scales/biases shape and dtype, input ndim/shape/dtype, CPU device, custom GPU stream, non-nil `globalScale` parity, and a quantized-linear subclass override. |
| Environment arm | The real process environment switch (`=1` versus unset) plus exact parent-byte rollback through the decode frame; the script runs both arms. |

`scripts/gemma4_multirow_qmv_geometry_probe.py` runs the suite in both arms,
verifies every expected receipt line (389 per arm, all `status=pass`), and
writes a JSON/Markdown receipt with host, git head, file hashes and per-case
rows. CPU-only checks need no GPU:

```bash
python3 scripts/gemma4_multirow_qmv_geometry_probe.py --self-test
python3 scripts/gemma4_multirow_qmv_geometry_probe.py --plan
```

Hardware run (one GPU job on an assigned M5/T3-HW lane, package built):

```bash
MLX_ENABLE_TF32=0 python3 scripts/gemma4_multirow_qmv_geometry_probe.py \
  --run --arms both --package-dir . --output gemma4-qmv-probe.json \
  --markdown gemma4-qmv-probe.md
```

The script leaves the switch and weights untouched; the on arm sets
`DARKBLOOM_GEMMA4_MULTIROW_QMV=1`, the off arm removes it. Local checks:
the Swift probe suite typechecks (`swiftc -typecheck` with the Testing macro
plugin) and the script's CPU self-test/plan pass.

M5 hardware (T3-HW IMP-568, M5 Ultra macOS 27.2.1, 2026-12-16T23:44Z): the
patch was applied clean on `e2a0439e`, debug `--build-tests` built RC0, and
the probe script passed both arms — **on 389/389 receipt lines, exit 0,
34.899 s; off 389/389, exit 0, 27.022 s**. The existing
`Gemma4MultiRowQMVTests` regression passed 5 tests / 0 failures (0.680 s).
Receipts are in the Captain artifact `handoffs/W2-11/receipts/m5/`. This is
synthetic-tensor device parity/readiness evidence only; it is not an
ON-enablement, real-model token parity or throughput claim. The docs-only
wording update that records these receipts does not change tests or scripts.

### Known residual (pre-existing SW-26 behavior, not fixed here)

The `packed.globalScale == nil` guard in
`Gemma4BatchDecodeProjection.linear`/`embedding` is skipped when the hook
falls through to `supports` -> `project` -> `Gemma4MultiRowQMV.project`, which
takes no `globalScale`; the parent `project` path ignores `globalScale` too.
The probe's `globalScale_linear`/`globalScale_embedding` cases assert on/off
byte parity only, not that the new route is skipped. Affine weights with a
non-nil `globalScale` are not a serving configuration, and this unit changes
no production code.

## Unrun items

- M3 local full Swift build/link and GPU runs (typecheck + script CPU checks
  only on the loaded M3 host); M5 build and probe/regression runs passed via
  T3-HW above.
- M5 ABBA timing and real-model token parity (not part of the probe suite;
  still required before ON).
- All-model end-to-end throughput, CI shard map registration (T6-INTEG owns
  manifests), provider forwarding and LaunchAgent allowlist.
