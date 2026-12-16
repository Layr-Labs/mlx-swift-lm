# Gemma 4 multi-row quantized projection (LM head)

Date: 2026-12-16. Status: **default-off candidate; M5 unrun**.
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
  `float16`, blocks 4-bit `[512,2560,5376]`/8-bit `[256,2816,5376]`, rows
  `N = 64/704/512/4096`, input rows `M = 1,2,3,4,5,8,13`. Command:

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
   green for every geometry before any timing.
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

## Unrun items

- Swift build/link and `Gemma4MultiRowQMVTests` on device (local typecheck
  only; heavy Swift bundle not built on the loaded M3 host).
- M5 readiness/parity, M5 ABBA and real-model token parity (no M5 or weights
  on this device).
- All-model end-to-end throughput, CI shard map registration (T6-INTEG owns
  manifests), provider forwarding and LaunchAgent allowlist.
