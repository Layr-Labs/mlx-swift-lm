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

    static let source = """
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
        return launch(out: out, gate: gate, weight: weight, eps: eps)
    }

    private static func launch(out: MLXArray, gate: MLXArray, weight: MLXArray, eps: Float)
        -> MLXArray
    {
        let rows = out.size / 128
        let epsilon = ResidualRMSNorm.Constants.shared.epsilon(eps)
        return kernel(
            [out, gate, weight, epsilon],
            template: [("T", out.dtype)],
            grid: (32, rows, 1), threadGroup: (32, 1, 1),
            outputShapes: [out.shape], outputDTypes: [out.dtype])[0]
    }

    // MARK: Prompt windows

    /// Qualified prompt windows take the same launch where the
    /// load-time check matched the two launches at prompt widths. MLX picks
    /// `rms_single_row` with one SIMD group for a 128-value axis at any row
    /// count. `DARKBLOOM_QWEN4_GDN_PROMPT_FUSED_NORM=0` keeps two launches.
    static let promptFlag = "DARKBLOOM_QWEN4_GDN_PROMPT_FUSED_NORM"
    /// The switch, read once. A lab process may flip it between requests.
    nonisolated(unsafe) static var promptEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[promptFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    private static let promptLock = NSLock()
    nonisolated(unsafe) private static var promptVerified = false

    /// `DARKBLOOM_QWEN4_GDN_PROMPT_Z_STRIDED=0` copies strided `z` before the
    /// gated norm (legacy `ensureRowContiguous: true`).
    nonisolated(unsafe) static var promptZStridedEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PROMPT_Z_STRIDED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// `gdn.gatedOutputNorm(out, gate:)` for a prompt window of a `qwen4L2`
    /// layer with a sigmoid gate; nil where not covered or not verified.
    static func applyPrompt(out: MLXArray, gate: MLXArray, weight: MLXArray, eps: Float)
        -> MLXArray?
    {
        guard promptEnabled, promptLock.withLock({ promptVerified }), Qwen4ExpFusions.isEnabled,
            Device.defaultDevice().deviceType == .gpu,
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            out.ndim == 4, out.dim(0) == 1, (481 ... 2048).contains(out.dim(1)),
            out.dim(2) == 32, out.dim(-1) == 128, out.dtype == .bfloat16,
            gate.shape == out.shape, gate.dtype == .bfloat16,
            weight.ndim == 1, weight.dim(0) == 128, weight.dtype == .bfloat16
        else { return nil }
        return launchPrompt(out: out, gate: gate, weight: weight, eps: eps)
    }

    static func launchPrompt(out: MLXArray, gate: MLXArray, weight: MLXArray, eps: Float)
        -> MLXArray
    {
        guard promptZStridedEnabled else {
            return launch(out: out, gate: gate, weight: weight, eps: eps)
        }
        let rows = out.size / 128
        let epsilon = ResidualRMSNorm.Constants.shared.epsilon(eps)
        return stridedGateKernel(
            [contiguous(out), gate, contiguous(weight), epsilon],
            template: [("T", out.dtype)],
            grid: (32, rows, 1), threadGroup: (32, 1, 1),
            outputShapes: [out.shape], outputDTypes: [out.dtype])[0]
    }

    /// Load-time check at prompt widths against `MLXFast.rmsNorm` plus
    /// `Qwen4ExpFusions.gatedNormFinish` (the two launches it replaces), on
    /// the layer's norm weight. Inside `withError`: a mismatch or a launch
    /// error keeps the two launches.
    @discardableResult
    static func preCheckPrompt(weight: MLXArray, eps: Float, valueHeads: Int) -> Bool {
        promptLock.withLock { promptVerified = false }
        guard promptEnabled, Qwen4ExpFusions.isEnabled, Device.defaultDevice().deviceType == .gpu,
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            weight.ndim == 1, weight.dim(0) == 128, weight.dtype == .bfloat16, valueHeads == 32
        else { return false }
        prepare(eps: eps)
        var failed = 0
        let widths = [17, 77, 512, 2048]
        let ok: Bool? = try? withError { error -> Bool in
            for (index, width) in widths.enumerated() {
                for (trial, magnitude) in [Float(0.02), 1, 40].enumerated() {
                    let key = MLXRandom.split(
                        key: MLXRandom.key(UInt64(0x4E4F_0000 + index * 8 + trial)), into: 2)
                    let zDim = valueHeads * 128
                    let special = width >= 512 && trial != 0
                    let out = Qwen4ExpPromptProbe.rows(
                        width, columns: zDim, key: key[0], scale: magnitude, special: special
                    ).reshaped(1, width, valueHeads, 128)
                    let z = Qwen4ExpPromptProbe.rows(
                        width, columns: zDim, key: key[1], scale: 3, special: special, atEnd: true)
                    let gate: MLXArray
                    if promptZStridedEnabled, trial % 2 == 1 {
                        // Strided view matching Qwen35 fused in-projection (`stride = 12352`).
                        let fused = concatenated(
                            [
                                MLXArray.zeros([1, width, 8192], dtype: .bfloat16), z,
                                MLXArray.zeros([1, width, 64], dtype: .bfloat16),
                            ], axis: 2)
                        gate = fused[0..., 0..., 8192 ..< (8192 + zDim)]
                            .reshaped(1, width, valueHeads, 128)
                    } else {
                        gate = z.reshaped(1, width, valueHeads, 128)
                    }
                    let got = launchPrompt(out: out, gate: gate, weight: weight, eps: eps)
                    let want = Qwen4ExpFusions.gatedNormFinish(
                        MLXFast.rmsNorm(out, weight: weight, eps: eps), gate
                    ).asType(out.dtype)
                    try error.check()
                    let same =
                        got.shape == want.shape && got.dtype == want.dtype
                        ? all(got.view(dtype: .uint16) .== want.view(dtype: .uint16))
                        : MLXArray(false)
                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                    try checkedEval(same)
                    if !same.item(Bool.self) { failed += 1 }
                }
            }
            try error.check()
            return failed == 0
        }
        let passed = ok == true
        promptLock.withLock { promptVerified = passed }
        FileHandle.standardError.write(
            Data(
                ("[qwen4-gdn-prompt-norm] load-time check: "
                    + (passed
                        ? "\(widths.count * 3) probes matched\n"
                        : (ok == nil ? "launch error" : "\(failed) probes mismatched")
                            + ", two launches kept\n"))
                    .utf8))
        return passed
    }

    /// The epsilon constant evaluates on first use; create it before any
    /// compile trace reaches `apply`.
    static func prepare(eps: Float) {
        _ = ResidualRMSNorm.Constants.shared.epsilon(eps)
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_gdn_gated_rms_norm", inputNames: ["x", "gate", "w", "eps"],
        outputNames: ["y"], source: source, header: header, ensureRowContiguous: true)

    private static let stridedGateKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_gated_rms_norm_strided_gate", inputNames: ["x", "gate", "w", "eps"],
        outputNames: ["y"], source: stridedGateSource, header: header,
        ensureRowContiguous: false)

    static let header = """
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
    static let source = """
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

    // Identical arithmetic to `source`, reading `gate` via its strides so a
    // strided `z` view from the fused in-projection avoids a 4 MiB copy per layer.
    private static let stridedGateSource = """
        constexpr int N_READS = 4;
        constexpr int D = 128;
        const uint lane = thread_index_in_simdgroup;
        const uint row = threadgroup_position_in_grid.y;
        const uint hv = uint(gate_shape[2]);
        const uint s_len = uint(gate_shape[1]);
        const uint b_idx = row / (s_len * hv);
        const uint rem = row % (s_len * hv);
        const uint t_idx = rem / hv;
        const uint h_idx = rem % hv;
        const device T* xr = x + size_t(row) * D + lane * N_READS;
        const size_t g_base = size_t(b_idx) * size_t(gate_strides[0])
            + size_t(t_idx) * size_t(gate_strides[1])
            + size_t(h_idx) * size_t(gate_strides[2]);
        const size_t g_s3 = size_t(gate_strides[3]);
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
          const float g = Qwen4NormSigmoid()(
              static_cast<float>(gate[g_base + size_t(lane * N_READS + i) * g_s3]));
          yr[i] = static_cast<T>(g * static_cast<float>(normed));
        }
        """
}

/// The whole Qwen4 Gated DeltaNet step between the two projections for a
/// window of S = 1...16 positions of one row (decode S = 1, MTP verify
/// S > 1) in ONE launch, one threadgroup (32 SIMD groups) per (row, value
/// head):
///   1. SIMD groups 0/1/2 run the causal conv + SiLU of this head's q, k
///      (key head hv / (HV / HK)) and v channels at every position with
///      `GatedDeltaConvolution`'s arithmetic, then the L2 q/k norm with
///      `Qwen4ExpGDNL2QK`'s; lane s of SIMD group 3 the head's decay and beta
///      at position s with `applyWithGates`'. Results go to threadgroup memory
///      at the types those launches write.
///   2. `gated_delta_step`: every SIMD group runs four value rows over the
///      positions, each with the stock kernel's lane layout (32 lanes x
///      Dk/32 keys), its Kahan `kv_mem` and its two `simd_sum`s, the state
///      kept in registers between positions as the stock kernel does, and
///      writes the FP32 state after every position (the stacked verify
///      kernel's state stack).
///   3. SIMD group s runs `Qwen4ExpGDNGatedNorm` on position s's outputs.
/// It also writes the conv state after every position (`[state; x]` rows
/// s+1 ..< s+4), written once per channel. Every value takes the separate
/// launches' arithmetic in the same order; only where the intermediates
/// live changes. Inputs are read through their strides (the projection
/// views are not copied). Diagnostic only: `DARKBLOOM_QWEN4_GDN_FUSED_STEP=0`
/// (decode and verify), `DARKBLOOM_QWEN4_GDN_FUSED_VERIFY=0` (verify only).
enum Qwen4ExpGDNFusedStep {
    static let enabledByEnvironment =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_FUSED_STEP"] != "0"
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }
    static let verifyEnabledByEnvironment =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_FUSED_VERIFY"] != "0"
    @TaskLocal static var verifyOverride: Bool?
    static var isVerifyEnabled: Bool { verifyOverride ?? verifyEnabledByEnvironment }

    /// Value rows each SIMD group runs (4: 32 SIMD groups a head; 8: 16).
    /// The same values either way. `DARKBLOOM_QWEN4_GDN_STEP_ROWS=8` (tuning).
    static let rowsPerSimdgroupByEnvironment: Int =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_STEP_ROWS"] == "8" ? 8 : 4
    @TaskLocal static var rowsOverride: Int?
    static var rowsPerSimdgroup: Int { rowsOverride ?? rowsPerSimdgroupByEnvironment }

    struct Output {
        /// `[B, S, HV, 128]`: the gated-norm output.
        let normed: MLXArray
        /// `[B, S, K-1, C]`: the conv state after each position.
        let convStack: MLXArray
        /// `[B, S, HV, 128, 128]` FP32: the recurrent state after each position.
        let stateStack: MLXArray
    }

    /// `qkv [B, S, C]`, `z [B, S, HV, 128]`, `a`, `b [B, S, HV]` (views of
    /// the fused input projection), `convState [B, K-1, C]`, `ssm [B, HV,
    /// 128, 128]` FP32; nil where not covered.
    static func apply(
        qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, convWeight: MLXArray, ssm: MLXArray,
        aLog: MLXArray, dtBias: MLXArray, qScale: MLXArray,
        normWeight: MLXArray, eps: Float, keyHeads: Int, valueHeads: Int
    ) -> Output? {
        guard qkv.ndim == 3, convState.ndim == 3, convState.dtype == .bfloat16,
            convState.dim(0) == qkv.dim(0), convState.dim(2) == qkv.dim(2),
            convState.dim(1) == 3,
            ssm.ndim == 4, ssm.dim(0) == qkv.dim(0), ssm.dim(1) == valueHeads,
            ssm.dim(2) == 128, ssm.dim(3) == 128, ssm.dtype == .float32
        else { return nil }
        return launch(
            Qwen4ExpGDNVecState.scope ? vecKernel : kernel, convStates: [convState],
            states: [ssm], qkv: qkv, z: z, a: a, b: b,
            convWeight: convWeight, aLog: aLog, dtBias: dtBias, qScale: qScale,
            normWeight: normWeight, eps: eps, keyHeads: keyHeads, valueHeads: valueHeads)
    }

    /// Several rows (exact multirow decode rows, MTP cohort verify windows)
    /// whose FP32 states are separate arrays: each row's threadgroups read
    /// its own state `[1, HV, 128, 128]` in place instead of a `[B, ...]`
    /// concatenation of copies (about 2 MiB a row a layer); the small conv
    /// states stay one `[B, K-1, C]` input. The arithmetic is the launch's
    /// own, so every value is the concatenated launch's. Two to
    /// `maximumStateRows` rows (the launch's buffer table holds eight state
    /// inputs). `DARKBLOOM_QWEN4_GDN_ROW_STATES=0` keeps the concatenation.
    static func apply(
        qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, convWeight: MLXArray, ssmRows: [MLXArray],
        aLog: MLXArray, dtBias: MLXArray, qScale: MLXArray,
        normWeight: MLXArray, eps: Float, keyHeads: Int, valueHeads: Int
    ) -> Output? {
        guard rowStates, qkv.ndim == 3, (2 ... maximumStateRows).contains(qkv.dim(0)),
            convState.ndim == 3, convState.dtype == .bfloat16,
            convState.dim(0) == qkv.dim(0), convState.dim(2) == qkv.dim(2),
            convState.dim(1) == 3,
            ssmRows.count == qkv.dim(0),
            ssmRows.allSatisfy({
                $0.shape == [1, valueHeads, 128, 128] && $0.dtype == .float32
            })
        else { return nil }
        // Up to `maximumInPlaceStateRows` rows read their states through
        // their strides. A committed row is a view of its cohort's stack, and
        // MLX's `contiguous` copies a view of a larger buffer.
        // Unused slots repeat row 0's state (never read).
        let inPlace = statesInPlace && ssmRows.count <= maximumInPlaceStateRows
        let rows = inPlace ? ssmRows : ssmRows.map { contiguous($0) }
        let pad = (inPlace ? maximumInPlaceStateRows : maximumStateRows) - rows.count
        let vector = Qwen4ExpGDNVecState.scope
        return launch(
            inPlace
                ? (vector ? inPlaceRowsVecKernel : inPlaceRowsKernel)
                : (vector ? rowsVecKernel : rowsKernel),
            convStates: [convState],
            states: rows + Array(repeating: rows[0], count: pad), qkv: qkv, z: z, a: a,
            b: b, convWeight: convWeight, aLog: aLog, dtBias: dtBias, qScale: qScale,
            normWeight: normWeight, eps: eps, keyHeads: keyHeads, valueHeads: valueHeads)
    }

    static let maximumStateRows = 8
    static let rowStatesByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_ROW_STATES"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var rowStatesOverride: Bool?
    static var rowStates: Bool { rowStatesOverride ?? rowStatesByEnvironment }

    /// Two to four rows read their FP32 states through their strides, with no
    /// copy (a copy is about 2 MiB a row a layer). Four state slots and their
    /// strides fill the launch's 31 buffers; more rows keep the copies. The
    /// same values either way. `DARKBLOOM_QWEN4_GDN_STATES_IN_PLACE=0` copies.
    static let maximumInPlaceStateRows = 4
    static func statesInPlace(environment: [String: String]) -> Bool {
        let raw = environment["DARKBLOOM_QWEN4_GDN_STATES_IN_PLACE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }
    static let statesInPlaceByEnvironment = statesInPlace(
        environment: Qwen4ExpEnvironment.snapshot)
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var statesInPlaceOverride: Bool?
    static var statesInPlace: Bool { statesInPlaceOverride ?? statesInPlaceByEnvironment }

    static func eligible(
        qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray, convWeight: MLXArray,
        aLog: MLXArray, dtBias: MLXArray, qScale: MLXArray,
        normWeight: MLXArray, keyHeads: Int, valueHeads: Int
    ) -> Bool {
        guard isEnabled, Qwen4ExpGDNL2QK.isEnabled,
            Qwen4ExpGDNL2QK.gatesOverride ?? Qwen4ExpGDNL2QK.gatesEnabled,
            Qwen4ExpGDNGatedNorm.isEnabled, Qwen4ExpGDNFusedConvolution.enabled(),
            GatedDeltaConvolution.isEnabled,
            Device.defaultDevice().deviceType == .gpu,
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            qkv.ndim == 3, (1 ... 16).contains(qkv.dim(1)), qkv.dtype == .bfloat16,
            convWeight.ndim == 3, convWeight.dim(1) == 4,
            convWeight.dim(2) == 1, convWeight.dim(0) == qkv.dim(2),
            convWeight.dtype == .bfloat16,
            keyHeads >= 1, valueHeads % keyHeads == 0,
            qkv.dim(2) == (2 * keyHeads + valueHeads) * 128,
            z.ndim == 4, z.dim(0) == qkv.dim(0), z.dim(1) == qkv.dim(1),
            z.dim(2) == valueHeads, z.dim(3) == 128, z.dtype == .bfloat16,
            a.ndim == 3, b.ndim == 3, b.shape3 == a.shape3, a.dim(0) == qkv.dim(0),
            a.dim(1) == qkv.dim(1), a.dim(2) == valueHeads, a.dtype == .bfloat16,
            b.dtype == .bfloat16,
            aLog.ndim == 1, aLog.dim(0) == valueHeads,
            dtBias.ndim == 1, dtBias.dim(0) == valueHeads,
            aLog.dtype == .bfloat16, dtBias.dtype == .bfloat16,
            normWeight.ndim == 1, normWeight.dim(0) == 128, normWeight.dtype == .bfloat16,
            qScale.dtype == .bfloat16, qScale.size == 1
        else { return false }
        return true
    }

    private struct LaunchKey: Hashable {
        let kernel: ObjectIdentifier
        let batch: Int
        let steps: Int
        let keyHeads: Int
        let valueHeads: Int
        let channels: Int
        let rowsPerSimdgroup: Int
    }

    private static let launchCacheLimit = 64
    private static let launchCacheLock = NSLock()
    nonisolated(unsafe) private static var launchCache: [LaunchKey: MLXFast.MLXFastKernel.Launch] =
        [:]

    private static func cachedLaunch(
        for key: LaunchKey, build: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        launchCacheLock.withLock {
            if let cached = launchCache[key] { return cached }
            let launch = build()
            if launchCache.count < launchCacheLimit {
                launchCache[key] = launch
            }
            return launch
        }
    }

    private static func launch(
        _ kernel: MLXFast.MLXFastKernel, convStates: [MLXArray], states: [MLXArray],
        qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray, convWeight: MLXArray,
        aLog: MLXArray, dtBias: MLXArray, qScale: MLXArray,
        normWeight: MLXArray, eps: Float, keyHeads: Int, valueHeads: Int
    ) -> Output? {
        guard
            eligible(
                qkv: qkv, z: z, a: a, b: b, convWeight: convWeight, aLog: aLog, dtBias: dtBias,
                qScale: qScale, normWeight: normWeight, keyHeads: keyHeads,
                valueHeads: valueHeads)
        else { return nil }
        let batch = qkv.dim(0)
        let steps = qkv.dim(1)
        let channels = qkv.dim(2)
        let rps = rowsPerSimdgroup
        let epsilon = ResidualRMSNorm.Constants.shared.epsilon(eps)
        let prepared = cachedLaunch(
            for: LaunchKey(
                kernel: ObjectIdentifier(kernel),
                batch: batch,
                steps: steps,
                keyHeads: keyHeads,
                valueHeads: valueHeads,
                channels: channels,
                rowsPerSimdgroup: rps)
        ) {
            kernel.prepare(
                template: [
                    ("T", MLX.DType.bfloat16), ("HK", keyHeads), ("HV", valueHeads),
                    ("C", channels), ("S", steps), ("RPS", rps),
                ],
                grid: (32, 128 / rps, batch * valueHeads),
                threadGroup: (32, 128 / rps, 1),
                outputShapes: [
                    [batch, steps, valueHeads, 128], [batch, steps, 3, channels],
                    [batch, steps, valueHeads, 128, 128],
                ],
                outputDTypes: [.bfloat16, .bfloat16, .float32])
        }
        let inputs: [MLXArray]
        if convStates.count == 1, states.count == 1 {
            inputs = [
                qkv, z, a, b, convStates[0], convWeight, states[0],
                aLog, dtBias, qScale.reshaped([1]), normWeight, epsilon,
            ]
        } else {
            inputs =
                [qkv, z, a, b] + convStates + [convWeight] + states
                + [aLog, dtBias, qScale.reshaped([1]), normWeight, epsilon]
        }
        let outputs = prepared(inputs)
        return Output(normed: outputs[0], convStack: outputs[1], stateStack: outputs[2])
    }

    /// Constants the launch reads; create them before any compile trace.
    static func prepare(eps: Float) {
        _ = ResidualRMSNorm.Constants.shared.epsilon(eps)
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_gdn_window_step",
        inputNames: [
            "qkv", "zg", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs",
            "nw", "eps",
        ],
        outputNames: ["y", "conv_stack", "state_stack"],
        source: source, header: header, ensureRowContiguous: false)

    /// `kernel` with each row's FP32 state read from its own row-contiguous
    /// input (`state_in0...state_in7`, row `bb` from slot `bb`).
    private static let rowsKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_window_step_rows",
        inputNames: ["qkv", "zg", "ga", "gb", "st", "cw"]
            + (0 ..< maximumStateRows).map { "state_in\($0)" }
            + ["alog", "dtb", "qs", "nw", "eps"],
        outputNames: ["y", "conv_stack", "state_stack"],
        source: rowsSource, header: header, ensureRowContiguous: false)

    /// `kernel` / `rowsKernel` with the FP32 state rows moved as `float4`s
    /// (`Qwen4ExpGDNVecState`): the same values, so the same bits.
    private static let vecKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_window_step_vec",
        inputNames: [
            "qkv", "zg", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs",
            "nw", "eps",
        ],
        outputNames: ["y", "conv_stack", "state_stack"],
        source: vecStateSource(source, rows: false), header: header, ensureRowContiguous: false)

    private static let rowsVecKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_window_step_rows_vec",
        inputNames: ["qkv", "zg", "ga", "gb", "st", "cw"]
            + (0 ..< maximumStateRows).map { "state_in\($0)" }
            + ["alog", "dtb", "qs", "nw", "eps"],
        outputNames: ["y", "conv_stack", "state_stack"],
        source: vecStateSource(rowsSource, rows: true), header: header,
        ensureRowContiguous: false)

    /// `rowsKernel` / `rowsVecKernel` for at most `maximumInPlaceStateRows`
    /// rows, each state read through its own strides.
    private static let inPlaceRowsKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_window_step_rows_in_place",
        inputNames: ["qkv", "zg", "ga", "gb", "st", "cw"]
            + (0 ..< maximumInPlaceStateRows).map { "state_in\($0)" }
            + ["alog", "dtb", "qs", "nw", "eps"],
        outputNames: ["y", "conv_stack", "state_stack"],
        source: inPlaceRowsSource(vector: false), header: header, ensureRowContiguous: false)

    private static let inPlaceRowsVecKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_window_step_rows_in_place_vec",
        inputNames: ["qkv", "zg", "ga", "gb", "st", "cw"]
            + (0 ..< maximumInPlaceStateRows).map { "state_in\($0)" }
            + ["alog", "dtb", "qs", "nw", "eps"],
        outputNames: ["y", "conv_stack", "state_stack"],
        source: inPlaceRowsSource(vector: true), header: header, ensureRowContiguous: false)

    /// The state row read (one lane's four keys of value row `dv_row`) of
    /// `source`, and of `rowsSource` (its own row-major state).
    static let stateLoad = """
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * lane + i;
            state_rows[r][i] = static_cast<float>(state_in[
                bb * state_in_strides[0] + hv * state_in_strides[1]
                + dv_row * state_in_strides[2] + s_idx * state_in_strides[3]]);
          }

        """
    static let rowsStateLoad = """
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * lane + i;
            state_rows[r][i] = static_cast<float>(row_state[(size_t(hv) * D + dv_row) * D + s_idx]);
          }

        """
    /// The state stack write (one lane's four keys of value row `dv_idx`).
    static let stateStore = """
              for (int i = 0; i < n_per_t; ++i) {
                auto s_idx = n_per_t * dk_idx + i;
                o_state[s_idx] = static_cast<float>(state[r][i]);
              }

        """

    /// The state row read as one `float4` per lane where the row is
    /// contiguous and 16-byte aligned, today's read otherwise (`source`, then
    /// `rowsSource`).
    static let vecStateLoad = """
          {
            // Qwen4ExpGDNVecState: one float4 per lane where the row is
            // contiguous and 16-byte aligned (the same four values).
            static_assert(n_per_t == 4, "one float4 per lane per row");
            const device float* row_ptr = state_in + (bb * state_in_strides[0] + hv * state_in_strides[1]
                + dv_row * state_in_strides[2] + int64_t(n_per_t * lane) * state_in_strides[3]);
            if (state_in_strides[3] == 1 && (reinterpret_cast<ulong>(row_ptr) & 15ul) == 0) {
              const float4 v4 = *((const device float4*)row_ptr);
              state_rows[r][0] = v4.x;
              state_rows[r][1] = v4.y;
              state_rows[r][2] = v4.z;
              state_rows[r][3] = v4.w;
            } else {
              for (int i = 0; i < n_per_t; ++i) {
                auto s_idx = n_per_t * lane + i;
                state_rows[r][i] = static_cast<float>(state_in[
                    bb * state_in_strides[0] + hv * state_in_strides[1]
                    + dv_row * state_in_strides[2] + s_idx * state_in_strides[3]]);
              }
            }
          }

        """
    static let rowsVecStateLoad = """
          {
            // Qwen4ExpGDNVecState: one float4 per lane where the row is
            // contiguous and 16-byte aligned (the same four values).
            static_assert(n_per_t == 4, "one float4 per lane per row");
            const device float* row_ptr = row_state + (size_t(hv) * D + dv_row) * D + n_per_t * lane;
            if ((reinterpret_cast<ulong>(row_ptr) & 15ul) == 0) {
              const float4 v4 = *((const device float4*)row_ptr);
              state_rows[r][0] = v4.x;
              state_rows[r][1] = v4.y;
              state_rows[r][2] = v4.z;
              state_rows[r][3] = v4.w;
            } else {
              for (int i = 0; i < n_per_t; ++i) {
                auto s_idx = n_per_t * lane + i;
                state_rows[r][i] = static_cast<float>(row_state[(size_t(hv) * D + dv_row) * D + s_idx]);
              }
            }
          }

        """
    /// The state stack write as one `float4` per lane (the stack is a fresh,
    /// row-contiguous output: every lane's four keys start on a 16-byte
    /// boundary).
    static let vecStateStore = """
              // Qwen4ExpGDNVecState: one float4 per lane (the same values).
              *((device float4*)(o_state + n_per_t * dk_idx)) =
                  float4(state[r][0], state[r][1], state[r][2], state[r][3]);

        """

    /// `base` (`source` or `rowsSource`) with the state row read and the
    /// state stack write moved as `float4`s. Each moves the same four FP32
    /// values.
    static func vecStateSource(_ base: String, rows: Bool) -> String {
        var out = base
        for (old, new) in [
            (rows ? rowsStateLoad : stateLoad, rows ? rowsVecStateLoad : vecStateLoad),
            (stateStore, vecStateStore),
        ] {
            precondition(
                out.components(separatedBy: old).count == 2,
                "Qwen4 GDN window step: the state row read / write moved")
            out = out.replacingOccurrences(of: old, with: new)
        }
        return out
    }

    /// `source` (its state read and write moved as `float4`s where `vector`)
    /// with threadgroup row `bb` reading state slot `bb` through that slot's
    /// strides. Only the address of the state read changes.
    static func inPlaceRowsSource(vector: Bool) -> String {
        let select = (1 ..< maximumInPlaceStateRows).map { row in
            "  case \(row): row_state = state_in\(row); row_strides = state_in\(row)_strides; break;"
        }.joined(separator: "\n")
        let prologue = """
            const uint hk = hv / uint(HV / HK);
            // This row's own FP32 state [1, HV, D, D] (slot bb) and its strides.
            const device float* row_state = state_in0;
            const constant int64_t* row_strides = state_in0_strides;
            switch (bb) {
            \(select)
              default: break;
            }
            """
        var rows = vector ? vecStateSource(source, rows: false) : source
        let hk = "const uint hk = hv / uint(HV / HK);"
        precondition(
            rows.components(separatedBy: hk).count == 2,
            "Qwen4 GDN window step source must declare its key head exactly once")
        rows = rows.replacingOccurrences(of: hk, with: prologue)
            .replacingOccurrences(of: "bb * state_in_strides[0] + hv", with: "hv")
            .replacingOccurrences(of: "state_in_strides[", with: "row_strides[")
            .replacingOccurrences(of: "state_in[", with: "row_state[")
            .replacingOccurrences(of: "row_ptr = state_in +", with: "row_ptr = row_state +")
        precondition(
            !rows.contains("state_in[") && !rows.contains("state_in_strides")
                && !rows.contains("state_in +"),
            "Qwen4 GDN window step source still reads one shared state")
        return rows
    }

    static let rowsSource: String = {
        let select = (1 ..< maximumStateRows).map { row in
            "      case \(row): row_state = state_in\(row); break;"
        }.joined(separator: "\n")
        let prologue = """
            const uint hk = hv / uint(HV / HK);
            // This row's own FP32 state (slot bb), row-major [1, HV, D, D].
            const device float* row_state = state_in0;
            switch (bb) {
            \(select)
              default: break;
            }
            """
        var rows = source
        let replacements: [(String, String)] = [
            ("const uint hk = hv / uint(HV / HK);", prologue),
            (
                "state_in[\n        bb * state_in_strides[0] + hv * state_in_strides[1]\n"
                    + "        + dv_row * state_in_strides[2] + s_idx * state_in_strides[3]]",
                "row_state[(size_t(hv) * D + dv_row) * D + s_idx]"
            ),
        ]
        for (old, new) in replacements {
            precondition(
                rows.components(separatedBy: old).count == 2,
                "Qwen4 GDN window step source must read its state exactly once")
            rows = rows.replacingOccurrences(of: old, with: new)
        }
        return rows
    }()

    static let source = """
        constexpr int D = 128;
        constexpr int N_READS = 4;
        constexpr int KEPT = 3;
        constexpr int n_per_t = D / 32;
        constexpr uint NSG = uint(D / RPS);
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint n = threadgroup_position_in_grid.z;
        const uint bb = n / uint(HV);
        const uint hv = n % uint(HV);
        const uint hk = hv / uint(HV / HK);
        alignas(16) threadgroup T tq[S * D];
        alignas(16) threadgroup T tk[S * D];
        alignas(16) threadgroup T tv[S * D];
        alignas(16) threadgroup T ty[S * D];
        alignas(16) threadgroup float tg_g[S];
        alignas(16) threadgroup float tg_beta[S];

        // SIMD group s < S's gated-norm inputs (z gate and norm weight),
        // loaded up front.
        T z_pre[N_READS];
        T w_pre[N_READS];
        if (sg < uint(S)) {
          for (int i = 0; i < N_READS; i++) {
            const uint e = lane * N_READS + uint(i);
            z_pre[i] = zg[bb * zg_strides[0] + sg * zg_strides[1] + hv * zg_strides[2]
                + e * zg_strides[3]];
            w_pre[i] = nw[e * nw_strides[0]];
          }
        }
        // This SIMD group's four value rows of the FP32 state, loaded before
        // the conv prework so their latency overlaps it.
        float state_rows[RPS][n_per_t];
        for (int r = 0; r < RPS; ++r) {
          const uint dv_row = sg + NSG * uint(r);
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * lane + i;
            state_rows[r][i] = static_cast<float>(state_in[
                bb * state_in_strides[0] + hv * state_in_strides[1]
                + dv_row * state_in_strides[2] + s_idx * state_in_strides[3]]);
          }
        }

        // The prework of every (position, q/k/v) pair is its own task, one
        // SIMD group each (a position's q, k and v in SIMD groups 3s,
        // 3s + 1, 3s + 2), so a verify window's positions run in parallel;
        // SIMD group 31 computes the gates.
        for (uint task = sg; task < 3 * uint(S); task += NSG) {
          const int s = int(task / 3);
          const uint which = task % 3;
          const bool is_q = which == 0;
          const bool is_k = which == 1;
          const uint channel_base = is_q ? hk * uint(D)
              : (is_k ? uint(HK) * uint(D) + hk * uint(D)
                      : 2 * uint(HK) * uint(D) + hv * uint(D));
          const bool write_conv = !(is_q || is_k) || (hv % uint(HV / HK)) == 0;
          {
            T x[N_READS];
            for (int i = 0; i < N_READS; i++) {
              const uint c = channel_base + lane * N_READS + uint(i);
              // GatedDeltaConvolution: [state; x] rows read through their
              // strides, float accumulation over the taps, SiLU at T.
              float acc = 0.0;
              for (int tap = 0; tap < KEPT + 1; ++tap) {
                const int r = s + tap;
                const T row_v = r < KEPT
                    ? st[bb * st_strides[0] + r * st_strides[1] + c * st_strides[2]]
                    : qkv[bb * qkv_strides[0] + (r - KEPT) * qkv_strides[1]
                          + c * qkv_strides[2]];
                acc += static_cast<float>(row_v) * cw[c * cw_strides[0] + tap * cw_strides[1]];
              }
              const T conv = static_cast<T>(acc);
              const T sig = Qwen4StepConvSigmoid()(conv);
              x[i] = conv * sig;
              if (write_conv) {
                // The conv state after position s: rows s+1 ..< s+1+KEPT.
                for (int r = 0; r < KEPT; ++r) {
                  const int j = s + 1 + r;
                  conv_stack[((size_t(bb) * S + s) * KEPT + r) * C + c] = j < KEPT
                      ? st[bb * st_strides[0] + j * st_strides[1] + c * st_strides[2]]
                      : qkv[bb * qkv_strides[0] + (j - KEPT) * qkv_strides[1]
                            + c * qkv_strides[2]];
                }
              }
            }
            if (is_q || is_k) {
              // Qwen4ExpGDNL2QK.
              T total = static_cast<T>(0);
              for (int i = 0; i < N_READS; i++) {
                const T squared = x[i] * x[i];
                total = squared + total;
              }
              total = static_cast<T>(simd_sum(static_cast<float>(total)));
              total = static_cast<T>(0) + total;
              const T shifted = total + static_cast<T>(1e-6f);
              const T inv = static_cast<T>(metal::precise::rsqrt(static_cast<float>(shifted)));
              const T scale = qs[0];
              for (int i = 0; i < N_READS; i++) {
                T yv = x[i] * inv;
                if (is_q) {
                  yv = yv * scale;
                  tq[s * D + lane * N_READS + i] = yv;
                } else {
                  tk[s * D + lane * N_READS + i] = yv;
                }
              }
            } else {
              for (int i = 0; i < N_READS; i++) {
                tv[s * D + lane * N_READS + i] = x[i];
              }
            }
          }
        }
        if (sg == NSG - 1 && lane < uint(S)) {
          // Qwen4ExpGDNL2QK.applyWithGates' gate threadgroups, position lane.
          const uint s = lane;
          const T av = ga[bb * ga_strides[0] + s * ga_strides[1] + hv * ga_strides[2]];
          const T bv = gb[bb * gb_strides[0] + s * gb_strides[1] + hv * gb_strides[2]];
          const T sum = av + dtb[hv * dtb_strides[0]];
          const T sp = Qwen4StepLogAddExp()(sum, static_cast<T>(0));
          const float decay = -metal::precise::exp(static_cast<float>(alog[hv * alog_strides[0]]));
          const float scaled = decay * static_cast<float>(sp);
          tg_g[s] = metal::precise::exp(scaled);
          tg_beta[s] = static_cast<float>(Qwen4StepSigmoid()(bv));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // gated_delta_step over the positions, four value rows per SIMD
        // group, the rows interleaved (each row's operations unchanged,
        // so their simd_sums overlap).
        {
          const uint dk_idx = lane;
          float state[RPS][n_per_t];
          for (int r = 0; r < RPS; ++r) {
            for (int i = 0; i < n_per_t; ++i) {
              state[r][i] = state_rows[r][i];
            }
          }
          for (int s = 0; s < S; ++s) {
            const float g_v = tg_g[s];
            const float beta_v = tg_beta[s];
            const threadgroup T* k_ = tk + s * D;
            const threadgroup T* q_ = tq + s * D;
            float kv_mem[RPS];
            for (int r = 0; r < RPS; ++r) {
              kv_mem[r] = 0.0f;
              {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                float kv_compensation = 0.0f;
                for (int i = 0; i < n_per_t; ++i) {
                  auto s_idx = n_per_t * dk_idx + i;
                  state[r][i] = state[r][i] * g_v;
                  auto product = state[r][i] * k_[s_idx];
                  auto corrected = product - kv_compensation;
                  auto next_sum = kv_mem[r] + corrected;
                  kv_compensation = (next_sum - kv_mem[r]) - corrected;
                  kv_mem[r] = next_sum;
                }
              }
            }
            for (int r = 0; r < RPS; ++r) {
              kv_mem[r] = simd_sum(kv_mem[r]);
            }
            float out[RPS];
            for (int r = 0; r < RPS; ++r) {
              const uint dv_idx = sg + NSG * uint(r);
              auto delta = (tv[s * D + dv_idx] - kv_mem[r]) * beta_v;
              out[r] = 0.0f;
              for (int i = 0; i < n_per_t; ++i) {
                auto s_idx = n_per_t * dk_idx + i;
                state[r][i] = state[r][i] + k_[s_idx] * delta;
                out[r] += state[r][i] * q_[s_idx];
              }
            }
            for (int r = 0; r < RPS; ++r) {
              out[r] = simd_sum(out[r]);
            }
            for (int r = 0; r < RPS; ++r) {
              const uint dv_idx = sg + NSG * uint(r);
              if (lane == 0) {
                ty[s * D + dv_idx] = static_cast<T>(out[r]);
              }
              device float* o_state = state_stack
                  + ((size_t(bb) * S + s) * HV + hv) * D * D + size_t(dv_idx) * D;
              for (int i = 0; i < n_per_t; ++i) {
                auto s_idx = n_per_t * dk_idx + i;
                o_state[s_idx] = static_cast<float>(state[r][i]);
              }
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < uint(S)) {
          // Qwen4ExpGDNGatedNorm, position sg.
          const uint s = sg;
          const uint base = lane * N_READS;
          float thread_x[N_READS];
          float acc = 0;
          for (int i = 0; i < N_READS; i++) {
            thread_x[i] = ty[s * D + base + i];
            acc += thread_x[i] * thread_x[i];
          }
          acc = simd_sum(acc);
          acc = simd_sum(lane == 0 ? acc : 0.0f);
          const float inv_mean = metal::precise::rsqrt(acc / D + eps[0]);
          for (int i = 0; i < N_READS; i++) {
            const T normed = w_pre[i] * static_cast<T>(thread_x[i] * inv_mean);
            const T zv = z_pre[i];
            const float g = Qwen4StepSigmoid()(static_cast<float>(zv));
            y[((size_t(bb) * S + s) * HV + hv) * D + base + i] =
                static_cast<T>(g * static_cast<float>(normed));
          }
        }
        threadgroup_clear(sg * 32 + lane, NSG * 32, tq, tk, tv, ty, tg_g, tg_beta);
        """

    static let header = ThreadgroupScratch.metalSource + helpers

    private static let helpers = """
        // MLX's `Sigmoid` functor (`metal::precise::exp`): the conv's
        // SiLU equals the unfused depthwise conv + compiled `silu`.
        struct Qwen4StepConvSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        struct Qwen4StepSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        struct Qwen4StepLogAddExp {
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
        """

}
