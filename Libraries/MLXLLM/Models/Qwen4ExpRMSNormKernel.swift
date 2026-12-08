// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// `Qwen4ExpRMSNorm` (zero-centred weight, no groups) in ONE launch for rows
/// of 128 to 4096 values (QSA q/k norms, the indexer's layer norms, the MTP
/// head's hidden-width norms) of decode, verify and multirow rows. The
/// uncompiled expression is about ten launches (the casts, the square, the
/// row sum, the mean multiply, `+ eps`, `rsqrt`, two multiplies, `1 + w`).
/// Every value takes that expression's FP32 arithmetic in the same order:
///   - the row sum is MLX's `row_reduce_looped` / `row_reduce_simple` with
///     its threadgroup for the row size (`threadgroup_size_from_row_size`):
///     thread t adds the squares of values [4t, 4t + 4) of every
///     4·TG-wide block in order into a total from zero, each 32 threads
///     `simd_sum`, and with several SIMD groups one more `simd_sum` of
///     their partials (the lanes past them add zero). The launch's one SIMD
///     group plays each virtual SIMD group's 32 threads in turn, so every
///     `simd_sum` sees MLX's values in its lane order;
///   - the mean multiplies by MLX's `1 / D` (exact for these widths);
///   - `metal::precise::rsqrt` (MLX's `Rsqrt`), then `y * r`, `1 + w` and
///     `(y * r) * (1 + w)`, each rounded to FP32, and one cast to the
///     input dtype.
/// Grouped norms (the PLE norms: groups of the hidden width over the four
/// streams) take one row per group with that group's weight slice.
/// x is read through its strides (a split or sliced view is not copied).
/// Diagnostic only: `DARKBLOOM_QWEN4_RMSNORM_KERNEL=0`.
///
/// `simdGroups` (`qwen4_moe` rows of 1,024 values or more): the same values
/// on a threadgroup of MLX's real SIMD groups (`simdGroupsKernel`). SIMD
/// group v computes virtual SIMD group v's totals and `simd_sum`, and lane l
/// of the second `simd_sum` reads group l's partial, so every `simd_sum` sees
/// the same values in the same lanes and every output keeps its bits. One
/// SIMD group playing sixteen in turn is a serial chain on the step's
/// critical path (23-33 us per 4 x 2,048 call on sd2).
enum Qwen4ExpRMSNormKernel {
    static let enabledByEnvironment =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_RMSNORM_KERNEL"] != "0"
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    static let simdGroupsEnvironmentKey = "DARKBLOOM_QWEN4_RMSNORM_SG"

    /// `simdGroupsEnvironmentKey` as this process started with it. On unless
    /// `0/false/no/off`.
    static let simdGroupsEnabledInProcess = simdGroupsEnabled(
        environment: Qwen4ExpEnvironment.snapshot)

    static func simdGroupsEnabled(environment: [String: String]) -> Bool {
        let raw = environment[simdGroupsEnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// Whether a model of `modelType` puts its wide norms on the real SIMD
    /// groups (`qwen4_moe`, the switch on).
    static func simdGroupsApplies(
        modelType: String?, enabled: Bool = simdGroupsEnabledInProcess
    ) -> Bool {
        guard enabled, let modelType else { return false }
        return modelType.hasPrefix("qwen4_moe")
    }

    /// Rows of one call the launch serves: decode, verify windows and
    /// multirow decode (prompt chunks keep the expression).
    static let maxRows = 2_048

    /// MLX's `threadgroup_size_from_row_size` (N_READS = 4).
    static func reduceThreads(rowSize: Int) -> Int {
        if rowSize <= 512 { return 32 }
        if rowSize <= 1024 { return 128 }
        return min(1024, ((rowSize + 3) / 4 + 31) / 32 * 32)
    }

    /// Row widths whose reduction this launch reproduces: powers of two from
    /// 128 to 4096 (whole 4·TG blocks, an exact `1 / D`).
    static func covers(_ dimensions: Int) -> Bool {
        guard dimensions >= 128, dimensions <= 4_096, dimensions & (dimensions - 1) == 0
        else { return false }
        return dimensions % (4 * reduceThreads(rowSize: dimensions)) == 0
    }

    /// `Qwen4ExpRMSNorm(x)` for `weight [D]` (no groups) or `weight [G·D]`
    /// with `groupSize` D (each D-wide group of the last axis normalized with
    /// its own weight slice, as the module's reshape does), or nil where not
    /// covered. `simdGroups`: rows of 1,024 values or more on the real SIMD
    /// groups (`simdGroupsKernel`, the same bits); the caller passes
    /// `simdGroupsApplies(modelType:)`.
    static func apply(
        _ x: MLXArray, weight: MLXArray, eps: Float, groupSize: Int? = nil,
        simdGroups: Bool = false
    ) -> MLXArray? {
        guard isEnabled, Device.defaultDevice().deviceType == .gpu, x.ndim >= 1 else {
            return nil
        }
        let width = x.dim(-1)
        let dimensions = groupSize ?? width
        guard dimensions > 0, width % dimensions == 0, covers(dimensions),
            weight.shape == [width],
            [.bfloat16, .float16, .float32].contains(x.dtype),
            [.bfloat16, .float16, .float32].contains(weight.dtype)
        else { return nil }
        let rows = x.size / dimensions
        guard rows >= 1, rows <= maxRows else { return nil }
        let threads = reduceThreads(rowSize: dimensions)
        // One SIMD group per row where MLX's reduction has one anyway.
        let wide = simdGroups && threads > 32
        let outputs = (wide ? simdGroupsKernel : kernel)(
            [x, weight, MLXArray([eps])],
            template: [
                ("T", x.dtype), ("D", dimensions),
                ("TG", threads), ("G", width / dimensions),
            ],
            grid: (wide ? threads : 32, 1, rows), threadGroup: (wide ? threads : 32, 1, 1),
            outputShapes: [x.shape], outputDTypes: [x.dtype])
        return outputs[0]
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_exp_rms_norm_rows",
        inputNames: ["x", "w", "eps"],
        outputNames: ["y"],
        source: """
            constexpr int N_READS = 4;
            constexpr int NS = TG / 32;
            constexpr int BLOCKS = D / (TG * N_READS);
            constexpr int PER_LANE = NS * BLOCKS * N_READS;
            const uint lane = thread_index_in_simdgroup;
            const uint row = threadgroup_position_in_grid.z;
            const int64_t base = elem_to_loc(int64_t(row) * D, x_shape, x_strides, x_ndim);
            const int64_t step = x_strides[x_ndim - 1];
            float values[PER_LANE];
            float mine = 0.0f;
            float sum = 0.0f;
            for (int v = 0; v < NS; ++v) {
              const int t = v * 32 + int(lane);
              float total = 0.0f;
              {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                for (int blk = 0; blk < BLOCKS; ++blk) {
                  for (int i = 0; i < N_READS; ++i) {
                    const int idx = blk * TG * N_READS + t * N_READS + i;
                    const float xv = static_cast<float>(x[base + idx * step]);
                    values[(v * BLOCKS + blk) * N_READS + i] = xv;
                    const float squared = xv * xv;
                    total = squared + total;
                  }
                }
                // `row_reduce_looped`'s aggregation over its one row.
                total = 0.0f + total;
              }
              const float partial = simd_sum(total);
              if (NS == 1) {
                sum = partial;
              } else if (int(lane) == v) {
                mine = partial;
              }
            }
            if (NS > 1) {
              sum = simd_sum(int(lane) < NS ? mine : 0.0f);
            }
            float inv;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              const float mean = sum * (1.0f / float(D));
              const float shifted = mean + eps[0];
              inv = metal::precise::rsqrt(shifted);
            }
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int v = 0; v < NS; ++v) {
                const int t = v * 32 + int(lane);
                for (int blk = 0; blk < BLOCKS; ++blk) {
                  for (int i = 0; i < N_READS; ++i) {
                    const int idx = blk * TG * N_READS + t * N_READS + i;
                    const float normed = values[(v * BLOCKS + blk) * N_READS + i] * inv;
                    const float scale = 1.0f
                        + static_cast<float>(w[((row % uint(G)) * D + idx) * w_strides[0]]);
                    y[size_t(row) * D + idx] = static_cast<T>(normed * scale);
                  }
                }
              }
            }
            """,
        ensureRowContiguous: false)

    /// `kernel` on TG threads per row (NS = TG / 32 real SIMD groups): thread
    /// t = 32 v + lane computes `kernel`'s virtual thread t, and the second
    /// `simd_sum` reads SIMD group l's partial in lane l, as `kernel`'s lane l
    /// holds virtual group l's. The same values in every `simd_sum` and the
    /// same per-value arithmetic.
    private static let simdGroupsKernel = MLXFast.metalKernel(
        name: "qwen4_exp_rms_norm_rows_sg",
        inputNames: ["x", "w", "eps"],
        outputNames: ["y"],
        source: """
            constexpr int N_READS = 4;
            constexpr int NS = TG / 32;
            constexpr int BLOCKS = D / (TG * N_READS);
            constexpr int PER_THREAD = BLOCKS * N_READS;
            threadgroup float partials[NS];
            const uint lane = thread_index_in_simdgroup;
            const uint v = simdgroup_index_in_threadgroup;
            const uint row = threadgroup_position_in_grid.z;
            const int64_t base = elem_to_loc(int64_t(row) * D, x_shape, x_strides, x_ndim);
            const int64_t step = x_strides[x_ndim - 1];
            const int t = int(v) * 32 + int(lane);
            float values[PER_THREAD];
            float total = 0.0f;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * TG * N_READS + t * N_READS + i;
                  const float xv = static_cast<float>(x[base + idx * step]);
                  values[blk * N_READS + i] = xv;
                  const float squared = xv * xv;
                  total = squared + total;
                }
              }
              // `row_reduce_looped`'s aggregation over its one row.
              total = 0.0f + total;
            }
            const float partial = simd_sum(total);
            if (lane == 0) {
              partials[v] = partial;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Every SIMD group sums the same NS partials in the same lanes.
            const float sum = simd_sum(int(lane) < NS ? partials[lane] : 0.0f);
            float inv;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              const float mean = sum * (1.0f / float(D));
              const float shifted = mean + eps[0];
              inv = metal::precise::rsqrt(shifted);
            }
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * TG * N_READS + t * N_READS + i;
                  const float normed = values[blk * N_READS + i] * inv;
                  const float scale = 1.0f
                      + static_cast<float>(w[((row % uint(G)) * D + idx) * w_strides[0]]);
                  y[size_t(row) * D + idx] = static_cast<T>(normed * scale);
                }
              }
            }
            """,
        ensureRowContiguous: false)
}

/// The QSA indexer's query prework in ONE launch: `q_layernorm`
/// (`Qwen4ExpRMSNorm`, `Qwen4ExpRMSNormKernel`'s arithmetic) and the default
/// M-RoPE of `Qwen35MRoPE.apply` on text positions (`[P, L]`, P = 1 or B,
/// every plane the same), for heads of 128 or 256 values. The rope keeps
/// the op chain's roundings: angle `float(pos) * inv_freq` in FP32,
/// `precise::cos`/`sin` cast to the activation dtype, then `x * cos` and
/// `rotate_half(x) * sin` each rounded to the dtype and their sum rounded;
/// values past the rotary width pass through. About fifteen launches (norm,
/// angles, the plane gather, cos/sin and casts, the half rotation and its
/// concatenations) become one. Writes `[B, L, H, D]` (the window's
/// `queries`). Diagnostic only: `DARKBLOOM_QWEN4_INDEX_QUERY_KERNEL=0`.
enum Qwen4ExpIndexQueryKernel {
    static let enabledByEnvironment =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_INDEX_QUERY_KERNEL"] != "0"
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// `projected [B, L, heads + kv, D]` (the index projection), `positions
    /// [P, L]` integer text positions; nil where not covered.
    static func apply(
        projected: MLXArray, heads: Int, weight: MLXArray, eps: Float,
        positions: MLXArray, invFreq: MLXArray, rotaryDim: Int
    ) -> MLXArray? {
        guard isEnabled, Qwen4ExpRMSNormKernel.isEnabled,
            Device.defaultDevice().deviceType == .gpu, projected.ndim == 4,
            projected.dtype == .bfloat16 || projected.dtype == .float16
        else { return nil }
        let batch = projected.dim(0)
        let length = projected.dim(1)
        let dimensions = projected.dim(3)
        guard [128, 256].contains(dimensions), heads >= 1, heads <= projected.dim(2),
            weight.shape == [dimensions], positions.ndim == 2, positions.dim(1) == length,
            positions.dim(0) == 1 || positions.dim(0) == batch,
            [.int32, .int64, .uint32].contains(positions.dtype),
            invFreq.dtype == .float32, rotaryDim % 2 == 0, rotaryDim >= 2,
            rotaryDim <= dimensions, invFreq.shape == [rotaryDim / 2],
            batch * length * heads <= Qwen4ExpRMSNormKernel.maxRows
        else { return nil }
        let outputs = kernel(
            [projected, weight, MLXArray([eps]), positions, invFreq],
            template: [
                ("T", projected.dtype), ("D", dimensions), ("H", heads),
                ("ROT", rotaryDim),
            ],
            grid: (32, 1, batch * length * heads), threadGroup: (32, 1, 1),
            outputShapes: [[batch, length, heads, dimensions]], outputDTypes: [projected.dtype])
        return outputs[0]
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_index_query_norm_rope",
        inputNames: ["x", "w", "eps", "pos", "inv_freq"],
        outputNames: ["y"],
        source: """
            constexpr int N_READS = 4;
            constexpr int BLOCKS = D / (32 * N_READS);
            constexpr int HALF = ROT / 2;
            const uint lane = thread_index_in_simdgroup;
            // The window length at run time (a template would compile a
            // kernel per distinct length).
            const uint L = uint(x_shape[1]);
            const uint row = threadgroup_position_in_grid.z;
            const uint h = row % uint(H);
            const uint bl = row / uint(H);
            const uint l = bl % uint(L);
            const uint b = bl / uint(L);
            const int64_t base = b * x_strides[0] + l * x_strides[1] + h * x_strides[2];
            const int64_t step = x_strides[3];
            threadgroup T normed[D];
            float values[BLOCKS * N_READS];
            float total = 0.0f;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
                  const float v = static_cast<float>(x[base + idx * step]);
                  values[blk * N_READS + i] = v;
                  const float squared = v * v;
                  total = squared + total;
                }
              }
              total = 0.0f + total;
            }
            total = simd_sum(total);
            float inv;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              const float mean = total * (1.0f / float(D));
              const float shifted = mean + eps[0];
              inv = metal::precise::rsqrt(shifted);
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
                  const float n = values[blk * N_READS + i] * inv;
                  const float scale = 1.0f + static_cast<float>(w[idx * w_strides[0]]);
                  normed[idx] = static_cast<T>(n * scale);
                }
              }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint prow = pos_shape[0] == 1 ? 0 : b;
            const float p = static_cast<float>(pos[prow * pos_strides[0] + l * pos_strides[1]]);
            device T* out = y + size_t(row) * D;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int d = blk * 32 * N_READS + int(lane) * N_READS + i;
                  const T value = normed[d];
                  if (d < ROT) {
                    const int f = d < HALF ? d : d - HALF;
                    const float angle = p * inv_freq[f * inv_freq_strides[0]];
                    const T c = static_cast<T>(metal::precise::cos(angle));
                    const T s = static_cast<T>(metal::precise::sin(angle));
                    const T partner = d < HALF ? static_cast<T>(-normed[d + HALF]) : normed[d - HALF];
                    const T first = value * c;
                    const T second = partner * s;
                    out[d] = first + second;
                  } else {
                    out[d] = value;
                  }
                }
              }
            }
            """,
        ensureRowContiguous: false)
}

/// The QSA attention's query and key prework for text positions in ONE
/// launch: `q_norm` / `k_norm` (`Qwen4ExpRMSNorm`, `Qwen4ExpRMSNormKernel`'s
/// arithmetic, rounded to the activation dtype) and MLX's fast RoPE
/// (`MLXNN.RoPE`, non-traditional, scale 1, array offsets) on the first
/// `ROT` values of every head. The rope keeps `rope_single` / `rope`'s
/// arithmetic: `inv_freq = exp2(-(i / (ROT / 2)) * log2(base))`, angle
/// `float(offset + l) * inv_freq`, `fast::cos` / `fast::sin`, and
/// `x1 * cos - x2 * sin`, `x1 * sin + x2 * cos` in FP32 written as the stock
/// source writes them, each cast once. Values past `ROT`
/// pass through as the stock copy does. Two norms (one launch each), two
/// copies, two ropes and the offset snapshot become one launch. Writes the
/// `[B, H, L, D]` layouts the attention reads. Diagnostic only:
/// `DARKBLOOM_QWEN4_QSA_QK_KERNEL=0`.
enum Qwen4ExpQSAQKKernel {
    static let enabledByEnvironment =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_QK_KERNEL"] != "0"
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }
    /// Tests only: the rotation as the stock source writes it (2, the
    /// default: the compiler contracts it as it does the library), with
    /// explicit `fma` (1) or with contraction off (0).
    @TaskLocal static var contractOverride: Int?

    /// `q [B, L, HQ, D]`, `k [B, L, HK, D]` (projection views), `offsets
    /// [B]` or `[1]` integer rope offsets; nil where not covered.
    static func apply(
        q: MLXArray, k: MLXArray, qWeight: MLXArray, kWeight: MLXArray, eps: Float,
        offsets: MLXArray, rotaryDim: Int, base: Float
    ) -> (queries: MLXArray, keys: MLXArray)? {
        guard isEnabled, Qwen4ExpRMSNormKernel.isEnabled,
            Device.defaultDevice().deviceType == .gpu, q.ndim == 4, k.ndim == 4,
            q.dtype == .bfloat16 || q.dtype == .float16, k.dtype == q.dtype
        else { return nil }
        let batch = q.dim(0)
        let length = q.dim(1)
        let dimensions = q.dim(3)
        let queryHeads = q.dim(2)
        let keyHeads = k.dim(2)
        guard [128, 256].contains(dimensions), k.dim(0) == batch, k.dim(1) == length,
            k.dim(3) == dimensions, qWeight.shape == [dimensions],
            kWeight.shape == [dimensions], offsets.ndim == 1,
            offsets.dim(0) == 1 || offsets.dim(0) == batch,
            [.int32, .int64, .uint32].contains(offsets.dtype),
            rotaryDim % 2 == 0, rotaryDim >= 2, rotaryDim <= dimensions,
            (rotaryDim / 2) & (rotaryDim / 2 - 1) == 0,
            batch * length * (queryHeads + keyHeads) <= Qwen4ExpRMSNormKernel.maxRows
        else { return nil }
        let outputs = kernel(
            [q, k, qWeight, kWeight, MLXArray([eps]), offsets, MLXArray([log2(base)])],
            template: [
                ("T", q.dtype), ("D", dimensions), ("HQ", queryHeads), ("HK", keyHeads),
                ("ROT", rotaryDim), ("CONTRACT", contractOverride ?? 2),
            ],
            grid: (32, 1, batch * length * (queryHeads + keyHeads)), threadGroup: (32, 1, 1),
            outputShapes: [
                [batch, queryHeads, length, dimensions], [batch, keyHeads, length, dimensions],
            ],
            outputDTypes: [q.dtype, q.dtype])
        return (outputs[0], outputs[1])
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_qsa_qk_norm_rope",
        inputNames: ["xq", "xk", "wq", "wk", "eps", "offs", "log_base"],
        outputNames: ["yq", "yk"],
        source: """
            constexpr int N_READS = 4;
            constexpr int BLOCKS = D / (32 * N_READS);
            constexpr int HALF = ROT / 2;
            const uint lane = thread_index_in_simdgroup;
            // The window length at run time (a template would compile a
            // kernel per distinct length).
            const uint L = uint(xq_shape[1]);
            uint row = threadgroup_position_in_grid.z;
            const uint total_q = uint(xq_shape[0]) * uint(HQ) * uint(L);
            const bool is_q = row < total_q;
            if (!is_q) { row -= total_q; }
            const uint heads = is_q ? uint(HQ) : uint(HK);
            const uint l = row % uint(L);
            const uint h = (row / uint(L)) % heads;
            const uint b = row / (uint(L) * heads);
            const int64_t base = is_q
                ? b * xq_strides[0] + l * xq_strides[1] + h * xq_strides[2]
                : b * xk_strides[0] + l * xk_strides[1] + h * xk_strides[2];
            const int64_t step = is_q ? xq_strides[3] : xk_strides[3];
            threadgroup T normed[D];
            float values[BLOCKS * N_READS];
            float total = 0.0f;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
                  const float v = static_cast<float>(is_q ? xq[base + idx * step] : xk[base + idx * step]);
                  values[blk * N_READS + i] = v;
                  const float squared = v * v;
                  total = squared + total;
                }
              }
              total = 0.0f + total;
            }
            total = simd_sum(total);
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              const float mean = total * (1.0f / float(D));
              const float shifted = mean + eps[0];
              const float inv = metal::precise::rsqrt(shifted);
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
                  const float n = values[blk * N_READS + i] * inv;
                  const float wv = static_cast<float>(is_q ? wq[idx * wq_strides[0]] : wk[idx * wk_strides[0]]);
                  const float scale = 1.0f + wv;
                  normed[idx] = static_cast<T>(n * scale);
                }
              }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint orow = b * heads * uint(L) + h * uint(L) + l;
            device T* out = (is_q ? yq : yk) + size_t(orow) * D;
            const int offset = int(offs[(offs_shape[0] == 1 ? 0 : b) * offs_strides[0]]);
            const float pos_l = static_cast<float>(int(l) + offset);
            for (int blk = 0; blk < BLOCKS; ++blk) {
              for (int i = 0; i < N_READS; ++i) {
                const int d = blk * 32 * N_READS + int(lane) * N_READS + i;
                if (d >= ROT) {
                  out[d] = normed[d];
                } else if (d < HALF) {
                  // rope_single_impl / rope_impl, verbatim.
                  float dd = static_cast<float>(d) / static_cast<float>(HALF);
                  float inv_freq = metal::precise::exp2(-dd * log_base[0]);
                  float L_ = 1.0f * pos_l;
                  float theta = L_ * inv_freq;
                  float costheta = metal::fast::cos(theta);
                  float sintheta = metal::fast::sin(theta);
                  float x1 = static_cast<float>(normed[d]);
                  float x2 = static_cast<float>(normed[d + HALF]);
                  float rx1;
                  float rx2;
                  if (CONTRACT == 1) {
                    rx1 = metal::fma(x1, costheta, -(x2 * sintheta));
                    rx2 = metal::fma(x1, sintheta, x2 * costheta);
                  } else if (CONTRACT == 0) {
                    #pragma clang fp contract(off)
                    rx1 = x1 * costheta - x2 * sintheta;
                    rx2 = x1 * sintheta + x2 * costheta;
                  } else {
                    rx1 = x1 * costheta - x2 * sintheta;
                    rx2 = x1 * sintheta + x2 * costheta;
                  }
                  out[d] = static_cast<T>(rx1);
                  out[d + HALF] = static_cast<T>(rx2);
                }
              }
            }
            """,
        ensureRowContiguous: false)
}
