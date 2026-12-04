// Copyright © 2026 Eigen Labs / Darkbloom.
//
// The Qwen4 (`qwen4L2`) Gated DeltaNet's query and key normalization as one
// kernel for decode and verify rows: for every head of q and k (the first
// `2 * keys` channels of the convolution output, read in place)
//
//   q * rsqrt(sum(q^2) + 1e-6) * scale      k * rsqrt(sum(k^2) + 1e-6)
//
// as `Qwen4ExpFusions.l2QK` (and the uncompiled expression) computes it in
// BF16: the square at the activation dtype; MLX's row sum over the 128
// values of a head (one SIMD group, four consecutive values a lane added in
// order into a BF16 total, then `simd_sum` of the lane totals widened to
// float and rounded once: `row_reduce_looped` and `row_reduce_simple` in
// mlx/backend/metal/kernels/reduction/reduce_row.h with `Sum` over
// `bfloat16_t`); then the compiled elementwise tail, each op rounded to BF16.
// Five to six launches (the two squares, two row sums, the tail and the
// output copies) become one; the same values. Byte parity against the
// unfused ops is checked per GPU family (`ResidualRMSNorm.verifiedFamilies`).

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpGDNL2QK {
    static let flag = "DARKBLOOM_QWEN4_GDN_FUSED_QK"

    static func enabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        let raw = environment[flag]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }

    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static let enabledByEnvironment = enabled()
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// `(q, k)` `[B, S, heads, 128]` from BF16 `convOut [B, S, C]` whose
    /// channels `[0, heads*128)` are q and `[heads*128, 2*heads*128)` are k;
    /// nil where not covered (the caller keeps the unfused ops).
    static func apply(convOut: MLXArray, heads: Int, dim: Int, scale: MLXArray) -> (
        q: MLXArray, k: MLXArray
    )? {
        guard isEnabled, Device.defaultDevice().deviceType == .gpu,
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            convOut.ndim == 3, convOut.dtype == .bfloat16, dim == 128, heads >= 1,
            convOut.dim(1) >= 1, convOut.dim(1) <= 16,
            convOut.dim(2) >= 2 * heads * dim,
            scale.dtype == .bfloat16, scale.size == 1
        else { return nil }
        let batch = convOut.dim(0)
        let steps = convOut.dim(1)
        let outputs = kernel(
            [convOut, scale.reshaped([1])],
            template: [("T", convOut.dtype), ("D", dim), ("H", heads)],
            grid: (32, heads, batch * steps * 2), threadGroup: (32, 1, 1),
            outputShapes: [[batch, steps, heads, dim], [batch, steps, heads, dim]],
            outputDTypes: [convOut.dtype, convOut.dtype])
        return (outputs[0], outputs[1])
    }

    /// `apply` plus `Qwen4ExpFusions.gdnGates` in the same launch: extra
    /// threadgroups write `g = exp(-exp(f32(A_log)) * softplus(a + dt_bias))`
    /// and `beta = f32(sigmoid(b))` `[B, S, Hv]` with the compiled chain's
    /// functors (MLX's `LogAddExp`, `Exp`, `Sigmoid`) and dtypes. Nil where
    /// not covered. Diagnostic only: `DARKBLOOM_QWEN4_GDN_FUSED_GATES=0`.
    static let gatesEnabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_FUSED_GATES"] != "0"
    @TaskLocal static var gatesOverride: Bool?

    static func applyWithGates(
        convOut: MLXArray, heads: Int, dim: Int, scale: MLXArray,
        a: MLXArray, b: MLXArray, aLog: MLXArray, dtBias: MLXArray
    ) -> (q: MLXArray, k: MLXArray, g: MLXArray, beta: MLXArray)? {
        guard gatesOverride ?? gatesEnabled, isEnabled, Device.defaultDevice().deviceType == .gpu,
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            convOut.ndim == 3, convOut.dtype == .bfloat16, dim == 128, heads >= 1,
            convOut.dim(1) >= 1, convOut.dim(1) <= 16,
            convOut.dim(2) >= 2 * heads * dim,
            scale.dtype == .bfloat16, scale.size == 1,
            a.ndim == 3, b.shape == a.shape, a.dim(0) == convOut.dim(0),
            a.dim(1) == convOut.dim(1), a.dtype == .bfloat16, b.dtype == .bfloat16,
            aLog.ndim == 1, dtBias.ndim == 1, aLog.dim(0) == a.dim(2),
            dtBias.dim(0) == a.dim(2), aLog.dtype == .bfloat16, dtBias.dtype == .bfloat16,
            a.dim(2) >= 1, a.dim(2) <= 128
        else { return nil }
        let batch = convOut.dim(0)
        let steps = convOut.dim(1)
        let valueHeads = a.dim(2)
        let outputs = gatesKernel(
            [convOut, scale.reshaped([1]), a, b, aLog, dtBias],
            template: [("T", convOut.dtype), ("D", dim), ("H", heads), ("HV", valueHeads)],
            grid: (32, heads, batch * steps * 3), threadGroup: (32, 1, 1),
            outputShapes: [
                [batch, steps, heads, dim], [batch, steps, heads, dim],
                [batch, steps, valueHeads], [batch, steps, valueHeads],
            ],
            outputDTypes: [convOut.dtype, convOut.dtype, .float32, .float32])
        return (outputs[0], outputs[1], outputs[2], outputs[3])
    }

    private static let gatesKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_l2_qk_gates", inputNames: ["conv", "qs", "ga", "gb", "alog", "dtb"],
        outputNames: ["qn", "kn", "g", "beta"],
        source: """
            const uint gz = threadgroup_position_in_grid.z;
            const uint gS = conv_shape[1];
            const uint gB = conv_shape[0];
            if (gz >= gB * gS * 2) {
              // Gates: one threadgroup per (b, s); lanes walk the value heads.
              if (threadgroup_position_in_grid.y != 0) { return; }
              const uint gbs = gz - gB * gS * 2;
              const uint bb = gbs / gS;
              const uint ss = gbs % gS;
              for (uint h = thread_index_in_simdgroup; h < uint(HV); h += 32) {
                const T av = ga[bb * ga_strides[0] + ss * ga_strides[1] + h * ga_strides[2]];
                const T bv = gb[bb * gb_strides[0] + ss * gb_strides[1] + h * gb_strides[2]];
                const T sum = av + dtb[h * dtb_strides[0]];
                const T sp = Qwen4GatesLogAddExp()(sum, static_cast<T>(0));
                const float decay = -metal::precise::exp(static_cast<float>(alog[h * alog_strides[0]]));
                const float scaled = decay * static_cast<float>(sp);
                g[gbs * HV + h] = metal::precise::exp(scaled);
                beta[gbs * HV + h] = static_cast<float>(Qwen4GatesSigmoid()(bv));
              }
              return;
            }
        """ + source,
        header: """
            struct Qwen4GatesSigmoid {
              template <typename U>
              U operator()(U x) thread {
                auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
                return (x < 0) ? y : 1 - y;
              }
            };
            struct Qwen4GatesLogAddExp {
              template <typename U>
              U operator()(U x, U y) thread {
                if (metal::isnan(x) || metal::isnan(y)) {
                  return metal::numeric_limits<U>::quiet_NaN();
                }
                constexpr U inf = metal::numeric_limits<U>::infinity();
                U maxval = metal::max(x, y);
                U minval = metal::min(x, y);
                return (minval == -inf || maxval == inf)
                    ? maxval
                    : (maxval + log1p(metal::exp(minval - maxval)));
              }
            };
            """,
        ensureRowContiguous: false)

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_gdn_l2_qk", inputNames: ["conv", "qs"],
        outputNames: ["qn", "kn"], source: source, ensureRowContiguous: false)

    private static let source = """
        constexpr int N_READS = 4;
        const uint lane = thread_index_in_simdgroup;
        const uint head = threadgroup_position_in_grid.y;
        const uint z = threadgroup_position_in_grid.z;
        const uint which = z % 2;            // 0: q, 1: k
        const uint bs = z / 2;               // b * S + s
        const uint S_ = conv_shape[1];
        const uint b = bs / S_;
        const uint s = bs % S_;
        auto src = conv + b * conv_strides[0] + s * conv_strides[1]
            + (which * H + head) * D * conv_strides[2];
        device T* dst = (which == 0 ? qn : kn) + (size_t(bs) * H + head) * D;
        const uint base = lane * N_READS;
        T x[N_READS];
        // `Square` at T, then `Sum`'s per-lane total: op(value, total).
        T total = static_cast<T>(0);
        for (int i = 0; i < N_READS; i++) {
          x[i] = src[(base + i) * conv_strides[2]];
          const T squared = x[i] * x[i];
          total = squared + total;
        }
        // `Sum::simd_reduce` over bfloat16_t (bf16_math.h): float simd_sum,
        // rounded once; then `row_reduce_looped`'s fold into its zero init.
        total = static_cast<T>(simd_sum(static_cast<float>(total)));
        total = static_cast<T>(0) + total;
        const T shifted = total + static_cast<T>(1e-6f);
        const T inv = static_cast<T>(metal::precise::rsqrt(static_cast<float>(shifted)));
        const T scale = qs[0];
        for (int i = 0; i < N_READS; i++) {
          T y = x[i] * inv;
          if (which == 0) { y = y * scale; }
          dst[base + i] = y;
        }
        """
}

/// The Qwen4 Gated DeltaNet's one-token decode step replays one `compile`
/// trace (`Qwen35GatedDeltaNet.qwen4CompiledDecodeStep`). Diagnostic only:
/// `DARKBLOOM_QWEN4_COMPILED_GDN=0` builds the step node by node (the same
/// values).
enum Qwen4ExpCompiledGDN {
    static let flag = "DARKBLOOM_QWEN4_COMPILED_GDN"

    static func enabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        guard MLXHardwareInfo.isCompiledDecodeSupported else { return false }
        let raw = environment[flag]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }

    static let enabledByEnvironment = enabled()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }
}

/// The Qwen4 Gated DeltaNet's gated output norm for BF16 decode and verify
/// rows in one launch: `MLXFast.rmsNorm(out, weight, eps)` over each
/// 128-value head (MLX's `rms_single_row`: four values a lane, one SIMD
/// sum, `precise::rsqrt(sum / D + eps)`, `w * T(x * inv)`), then
/// `Qwen4ExpFusions.gatedNormFinish` (`sigmoid(float(gate)) * float(normed)`
/// rounded to BF16). Two launches become one, the same values; gated on the
/// verified GPU families. Diagnostic only: `DARKBLOOM_QWEN4_GDN_FUSED_NORM=0`.
enum Qwen4ExpGDNGatedNorm {
    static let flag = "DARKBLOOM_QWEN4_GDN_FUSED_NORM"

    static func enabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        let raw = environment[flag]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }

    static let enabledByEnvironment = enabled()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// `out`, `gate` `[B, S, H, 128]` BF16 and `weight [128]` BF16; nil
    /// where not covered.
    static func apply(out: MLXArray, gate: MLXArray, weight: MLXArray, eps: Float) -> MLXArray? {
        guard isEnabled, Device.defaultDevice().deviceType == .gpu,
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            out.ndim == 4, out.dim(-1) == 128, out.dtype == .bfloat16,
            gate.shape == out.shape, gate.dtype == .bfloat16,
            weight.ndim == 1, weight.dim(0) == 128, weight.dtype == .bfloat16,
            out.dim(1) >= 1, out.dim(1) <= 16
        else { return nil }
        let rows = out.size / 128
        let epsilon = ResidualRMSNorm.Constants.shared.epsilon(eps)
        return kernel(
            [out, gate, weight, epsilon],
            template: [("T", out.dtype)],
            grid: (32, rows, 1), threadGroup: (32, 1, 1),
            outputShapes: [out.shape], outputDTypes: [out.dtype])[0]
    }

    /// The epsilon constant evaluates on first use; create it before any
    /// compile trace reaches `apply`.
    static func prepare(eps: Float) {
        _ = ResidualRMSNorm.Constants.shared.epsilon(eps)
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_gdn_gated_rms_norm", inputNames: ["x", "gate", "w", "eps"],
        outputNames: ["y"], source: source, header: header, ensureRowContiguous: true)

    private static let header = """
        struct Qwen4NormSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        """

    // `rms_single_row` (axis 128, N_READS = 4, one SIMD group; its second
    // SIMD sum adds zeros) with the norm weight, then the sigmoid gate.
    private static let source = """
        constexpr int N_READS = 4;
        constexpr int D = 128;
        const uint lane = thread_index_in_simdgroup;
        const uint row = threadgroup_position_in_grid.y;
        const device T* xr = x + size_t(row) * D + lane * N_READS;
        const device T* gr = gate + size_t(row) * D + lane * N_READS;
        device T* yr = y + size_t(row) * D + lane * N_READS;
        float thread_x[N_READS];
        float acc = 0;
        for (int i = 0; i < N_READS; i++) {
          thread_x[i] = xr[i];
          acc += thread_x[i] * thread_x[i];
        }
        acc = simd_sum(acc);
        acc = simd_sum(lane == 0 ? acc : 0.0f);
        const float inv_mean = metal::precise::rsqrt(acc / D + eps[0]);
        for (int i = 0; i < N_READS; i++) {
          const T normed = w[lane * N_READS + i] * static_cast<T>(thread_x[i] * inv_mean);
          const float g = Qwen4NormSigmoid()(static_cast<float>(gr[i]));
          yr[i] = static_cast<T>(g * static_cast<float>(normed));
        }
        """
}
