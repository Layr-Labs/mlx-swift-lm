// Inkling 2 block-attention residual mix for prefill as one kernel per row.
import Foundation
import MLX

/// `inkling2AttentionResidual` for prefill: per token, RMS-normalize each of
/// the S states, score them against every learned query, softmax over S and
/// mix, all in FP32 in one threadgroup that reads each state once. The plain
/// graph stacks the states into an FP32 copy, normalizes it, then reads it
/// again for the scores and once more per query for the mix.
///
/// Every reduction runs in a fixed order inside the row's threadgroup (lane
/// sums, then `simd_sum`, then simdgroups in index order), so a token's result
/// depends only on its own states: not on chunking, row company or device
/// load. It is not bit-identical to the plain graph (different reduction
/// order; prefill == decode bits are not required by the gates); decode and
/// verify steps keep the plain graph.
enum Inkling2ResidualMix {
    /// `DARKBLOOM_INKLING2_PREFILL_MIX_KERNEL=0` keeps the plain graph in prefill.
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_MIX_KERNEL"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// Test hook: overrides `enabled` for the current task.
    @TaskLocal static var override: Bool? = nil
    static var active: Bool { override ?? enabled }

    /// `DARKBLOOM_INKLING2_PREFILL_POST_ATTN_MIX=0` keeps separate post-attention
    /// convolution and `mlpInput` residual mix kernels in prefill.
    static let postAttentionMixEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment[
            "DARKBLOOM_INKLING2_PREFILL_POST_ATTN_MIX"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// Test hook: overrides `postAttentionMixEnabled` for the current task.
    @TaskLocal static var postAttentionMixOverride: Bool? = nil

    static var postAttentionMixActive: Bool {
        active && Inkling2StageFusion.active
            && (postAttentionMixOverride ?? postAttentionMixEnabled)
    }

    static let threads = 256
    static let maximumStates = 8
    static let maximumQueries = 48

    private final class Kernels: @unchecked Sendable {
        let lock = NSLock()
        var byStates: [Int: MLXFast.MLXFastKernel] = [:]
        func kernel(states: Int) -> MLXFast.MLXFastKernel {
            lock.withLock {
                if let k = byStates[states] { return k }
                let k = Inkling2ResidualMix.make(states: states)
                byStates[states] = k
                return k
            }
        }
    }
    private static let kernels = Kernels()

    private final class PostMixKernels: @unchecked Sendable {
        let lock = NSLock()
        var byStates: [Int: MLXFast.MLXFastKernel] = [:]
        func kernel(states: Int) -> MLXFast.MLXFastKernel {
            lock.withLock {
                if let k = byStates[states] { return k }
                let k = Inkling2ResidualMix.makePostAttentionMix(states: states)
                byStates[states] = k
                return k
            }
        }
    }
    private static let postMixKernels = PostMixKernels()

    /// Fused prefill post-attention convolution + residual add + `mlpInput`
    /// block-attention residual mix (`S = blocks.count + 1` states, single query):
    /// bit-identical to `Inkling2StageFusion.convolution(..., tail: BOUNDARY ? .widened : .added(hidden))`
    /// followed by `Inkling2ResidualMix.mix(queries: query, states: blocks + [residual])`,
    /// without writing and re-reading the `[B, L, H]` FP32 `residual` intermediate.
    private static func makePostAttentionMix(states: Int) -> MLXFast.MLXFastKernel {
        let blockNames = (0 ..< states - 1).map { "s\($0)" }
        let loadBlocks = blockNames.enumerated().map { i, name in
            "x[\(i)][j] = float(\(name)[base + h]);"
        }.joined(separator: "\n                        ")
        return MLXFast.metalKernel(
            name: "inkling2_post_attn_conv_mix_s\(states)",
            inputNames: ["x_in", "prev", "taps", "other"] + blockNames + ["query"],
            outputNames: ["mlpIn", "residual", "next"],
            source: """
                constexpr int S = \(states);
                constexpr int T_TH = \(threads);
                constexpr int PER = (H + T_TH - 1) / T_TH;
                constexpr int SIMDS = T_TH / 32;
                constexpr float EPS = 1e-6f;
                const float SCALE = 1.0f / sqrt(float(H));
                threadgroup float partial[S * SIMDS];
                threadgroup float stat[S * SIMDS];
                threadgroup float weights[S];
                const int L = x_in_shape[1];
                const int row = int(threadgroup_position_in_grid.y);
                const int b = row / L;
                const int t = row - b * L;
                const uint tid = thread_position_in_threadgroup.x;
                const uint lane = thread_index_in_simdgroup;
                const uint simd = simdgroup_index_in_threadgroup;
                const size_t base = size_t(row) * H;
                const size_t xb = size_t(b) * size_t(L) * size_t(H);
                const size_t pb = size_t(b) * size_t(K - 1) * size_t(H);
                float x[S][PER];
                for (int j = 0; j < PER; ++j) {
                    const int h = int(tid) + j * T_TH;
                    if (h < H) {
                        \(loadBlocks)
                        float acc = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            const int r = t + k;
                            const float window = r < K - 1
                                ? float(prev[pb + size_t(r) * H + h])
                                : float(x_in[xb + size_t(r - (K - 1)) * H + h]);
                            const float tap = taps[size_t(h) * K + k];
                            const float term = window * tap;
                            if (k == 0) {
                                acc = term;
                            } else {
                                acc = acc + term;
                            }
                        }
                        const float xv = float(x_in[xb + size_t(t) * H + h]);
                        const float sum = acc + xv;
                        const float conv = sum / as_type<float>(DIV);
                        float val = float(static_cast<T>(conv));
                        if (!BOUNDARY) {
                            val = float(other[base + h]) + val;
                        }
                        residual[base + h] = val;
                        x[S - 1][j] = val;
                        if (t == L - 1) {
                            for (int r = 0; r < K - 1; ++r) {
                                const int q = L + r;
                                const T carried = q < K - 1
                                    ? prev[pb + size_t(q) * H + h]
                                    : x_in[xb + size_t(q - (K - 1)) * H + h];
                                next[(size_t(b) * (K - 1) + r) * H + h] = carried;
                            }
                        }
                    } else {
                        for (int s = 0; s < S; ++s) { x[s][j] = 0.0f; }
                    }
                }
                // RMS statistics per state: identical order to Inkling2ResidualMix.
                for (int s = 0; s < S; ++s) {
                    float acc = 0.0f;
                    for (int j = 0; j < PER; ++j) { acc = fma(x[s][j], x[s][j], acc); }
                    acc = simd_sum(acc);
                    if (lane == 0) { stat[s * SIMDS + simd] = acc; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int s = 0; s < S; ++s) {
                    float total = 0.0f;
                    for (int g = 0; g < SIMDS; ++g) { total += stat[s * SIMDS + g]; }
                    const float inv = rsqrt(total / float(H) + EPS);
                    for (int j = 0; j < PER; ++j) { x[s][j] *= inv; }
                }
                // Scores: single query dot product with each state.
                float qv[PER];
                for (int j = 0; j < PER; ++j) {
                    const int h = int(tid) + j * T_TH;
                    qv[j] = h < H ? query[h] : 0.0f;
                }
                for (int s = 0; s < S; ++s) {
                    float acc = 0.0f;
                    for (int j = 0; j < PER; ++j) { acc = fma(x[s][j], qv[j], acc); }
                    acc = simd_sum(acc);
                    if (lane == 0) { partial[s * SIMDS + simd] = acc; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // Softmax over states (S <= 8, thread 0).
                if (tid == 0) {
                    float score[S];
                    float top = -INFINITY;
                    for (int s = 0; s < S; ++s) {
                        float total = 0.0f;
                        for (int g = 0; g < SIMDS; ++g) { total += partial[s * SIMDS + g]; }
                        score[s] = total * SCALE;
                        top = max(top, score[s]);
                    }
                    float sum = 0.0f;
                    for (int s = 0; s < S; ++s) {
                        score[s] = exp(score[s] - top);
                        sum += score[s];
                    }
                    for (int s = 0; s < S; ++s) { weights[s] = score[s] / sum; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // Mix in ascending state order.
                for (int j = 0; j < PER; ++j) {
                    const int h = int(tid) + j * T_TH;
                    if (h < H) {
                        float acc = 0.0f;
                        for (int s = 0; s < S; ++s) { acc = fma(weights[s], x[s][j], acc); }
                        mlpIn[base + h] = acc;
                    }
                }
                """,
            ensureRowContiguous: true
        )
    }

    static func convolveAndMix(
        _ module: Inkling2ShortConvolution, _ attended: MLXArray, hidden: MLXArray,
        isBlockBoundary: Bool, blocks: [MLXArray], query: MLXArray, slot: Int,
        kind: Inkling2ConvKind, state: Inkling2StepState
    ) -> (residual: MLXArray, mlpIn: MLXArray)? {
        guard postAttentionMixActive, !Inkling2RowExact.active, attended.ndim == 3,
            Inkling2StageFusion.floatTypes.contains(attended.dtype), query.dtype == .float32
        else { return nil }
        let (b, l, h) = (attended.dim(0), attended.dim(1), attended.dim(2))
        let kernel = module.kernel
        let states = blocks.count + 1
        guard b * l > 0, h > 0, states <= maximumStates, kernel >= 2,
            module.weight.size == h * kernel, query.size == h,
            hidden.shape == attended.shape, hidden.dtype == attended.dtype,
            blocks.allSatisfy({
                $0.shape == attended.shape && Inkling2StageFusion.floatTypes.contains($0.dtype)
            })
        else { return nil }
        // Only match when unfused `Inkling2ResidualMix` actually handles `states`
        // (mixed dtypes work in the kernel because every `s_i` is widened with `float(s_i)`).
        let stored = state.convState(slot: slot, kind)
        let previous = stored ?? MLXArray.zeros([b, kernel - 1, h], dtype: attended.dtype)
        guard previous.shape == [b, kernel - 1, h], previous.dtype == attended.dtype else {
            return nil
        }

        let taps = module.weight.reshaped(h, kernel).asType(.float32)
        let divisor = sqrt(Float(kernel + 1))
        let kfn = postMixKernels.kernel(states: states)
        let out = kfn(
            [attended, previous, taps, hidden] + blocks + [query.reshaped(h)],
            template: [
                ("T", attended.dtype), ("H", h), ("K", kernel),
                ("BOUNDARY", isBlockBoundary),
                ("DIV", Inkling2StageFusion.bits(divisor)),
            ],
            grid: (threads, b * l, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[b, l, h], [b, l, h], [b, kernel - 1, h]],
            outputDTypes: [.float32, .float32, attended.dtype])
        state.setConvState(slot: slot, kind, out[2], input: attended)
        return (residual: out[1], mlpIn: out[0])
    }

    private static func make(states: Int) -> MLXFast.MLXFastKernel {
        let names = (0 ..< states).map { "s\($0)" }
        let load = names.enumerated().map { i, name in
            "x[\(i)][j] = float(\(name)[base + h]);"
        }.joined(separator: "\n                    ")
        return MLXFast.metalKernel(
            name: "inkling2_residual_mix_s\(states)",
            inputNames: names + ["queries"],
            outputNames: ["out"],
            source: """
                constexpr int S = \(states);
                constexpr int T = \(threads);
                constexpr int PER = (H + T - 1) / T;
                constexpr int SIMDS = T / 32;
                constexpr float EPS = 1e-6f;
                const float SCALE = 1.0f / sqrt(float(H));
                threadgroup float partial[NQ * S * SIMDS];
                threadgroup float stat[S * SIMDS];
                threadgroup float weights[NQ * S];
                const uint row = threadgroup_position_in_grid.y;
                const uint tid = thread_position_in_threadgroup.x;
                const uint lane = thread_index_in_simdgroup;
                const uint simd = simdgroup_index_in_threadgroup;
                const size_t base = size_t(row) * H;
                float x[S][PER];
                for (int j = 0; j < PER; ++j) {
                    const int h = int(tid) + j * T;
                    if (h < H) {
                    \(load)
                    } else {
                        for (int s = 0; s < S; ++s) { x[s][j] = 0.0f; }
                    }
                }
                // RMS statistics per state: lane sums, simd_sum, simdgroups in order.
                for (int s = 0; s < S; ++s) {
                    float acc = 0.0f;
                    for (int j = 0; j < PER; ++j) { acc = fma(x[s][j], x[s][j], acc); }
                    acc = simd_sum(acc);
                    if (lane == 0) { stat[s * SIMDS + simd] = acc; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float inv[S];
                for (int s = 0; s < S; ++s) {
                    float total = 0.0f;
                    for (int g = 0; g < SIMDS; ++g) { total += stat[s * SIMDS + g]; }
                    inv[s] = rsqrt(total / float(H) + EPS);
                    for (int j = 0; j < PER; ++j) { x[s][j] *= inv[s]; }
                }
                // Scores: every (query, state) dot product.
                for (int q = 0; q < NQ; ++q) {
                    float qv[PER];
                    for (int j = 0; j < PER; ++j) {
                        const int h = int(tid) + j * T;
                        qv[j] = h < H ? queries[q * H + h] : 0.0f;
                    }
                    for (int s = 0; s < S; ++s) {
                        float acc = 0.0f;
                        for (int j = 0; j < PER; ++j) { acc = fma(x[s][j], qv[j], acc); }
                        acc = simd_sum(acc);
                        if (lane == 0) { partial[(q * S + s) * SIMDS + simd] = acc; }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // Softmax over the states, one query per thread.
                for (int q = int(tid); q < NQ; q += T) {
                    float score[S];
                    float top = -INFINITY;
                    for (int s = 0; s < S; ++s) {
                        float total = 0.0f;
                        for (int g = 0; g < SIMDS; ++g) { total += partial[(q * S + s) * SIMDS + g]; }
                        score[s] = total * SCALE;
                        top = max(top, score[s]);
                    }
                    float sum = 0.0f;
                    for (int s = 0; s < S; ++s) {
                        score[s] = exp(score[s] - top);
                        sum += score[s];
                    }
                    for (int s = 0; s < S; ++s) { weights[q * S + s] = score[s] / sum; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // Mix: states in order for every query.
                const size_t outBase = size_t(row) * NQ * H;
                for (int q = 0; q < NQ; ++q) {
                    for (int j = 0; j < PER; ++j) {
                        const int h = int(tid) + j * T;
                        if (h < H) {
                            float acc = 0.0f;
                            for (int s = 0; s < S; ++s) { acc = fma(weights[q * S + s], x[s][j], acc); }
                            out[outBase + size_t(q) * H + h] = acc;
                        }
                    }
                }
                """,
            ensureRowContiguous: true
        )
    }

    /// Whether the kernel covers this mix.
    static func supported(queries: MLXArray, states: [MLXArray]) -> Bool {
        let hidden = queries.dim(-1)
        let count = queries.size / hidden
        return active && !states.isEmpty && states.count <= maximumStates
            && count <= maximumQueries && queries.dtype == .float32
            && states.allSatisfy { $0.dim(-1) == hidden && $0.shape == states[0].shape }
    }

    /// `queries` `[nq, hidden]` or `[..., hidden]` FP32; `states` the S
    /// arrays `[..., hidden]` (BF16 or FP32). Returns `[..., nq, hidden]` FP32.
    static func mix(queries: MLXArray, states: [MLXArray]) -> MLXArray {
        let hidden = queries.dim(-1)
        let count = queries.size / hidden
        var outer = states[0].shape
        outer.removeLast()
        let rows = outer.reduce(1, *)
        let kernel = kernels.kernel(states: states.count)
        return kernel(
            states.map { $0.reshaped(rows, hidden) } + [queries.reshaped(count, hidden)],
            template: [("H", hidden), ("NQ", count)],
            grid: (threads, rows, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[rows, count, hidden]], outputDTypes: [.float32]
        )[0].reshaped(outer + [count, hidden])
    }
}

/// A message gate's input for prefill: `[rms(h), rms(m)]` concatenated and
/// cast to the down projection's dtype, one threadgroup per token reading `h`
/// and `m` once (the plain graph runs two normalizations, a concatenation and
/// a cast through FP32 intermediates). Fixed-order reductions inside the
/// token's threadgroup: a token never depends on chunking or row company.
/// Decode and verify steps keep the plain graph.
enum Inkling2GateInput {
    /// `DARKBLOOM_INKLING2_PREFILL_GATE_KERNEL=0` keeps the plain graph in prefill.
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PREFILL_GATE_KERNEL"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    private static let kernel = MLXFast.metalKernel(
        name: "inkling2_gate_input",
        inputNames: ["h", "m"],
        outputNames: ["out"],
        source: """
            constexpr int T = 256;
            constexpr int PER = (H + T - 1) / T;
            constexpr int SIMDS = T / 32;
            threadgroup float stat[2 * SIMDS];
            const uint row = threadgroup_position_in_grid.y;
            const uint tid = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint simd = simdgroup_index_in_threadgroup;
            const size_t base = size_t(row) * H;
            float xh[PER];
            float xm[PER];
            float sh = 0.0f;
            float sm = 0.0f;
            for (int j = 0; j < PER; ++j) {
                const int i = int(tid) + j * T;
                xh[j] = i < H ? float(h[base + i]) : 0.0f;
                xm[j] = i < H ? float(m[base + i]) : 0.0f;
                sh = fma(xh[j], xh[j], sh);
                sm = fma(xm[j], xm[j], sm);
            }
            sh = simd_sum(sh);
            sm = simd_sum(sm);
            if (lane == 0) {
                stat[simd] = sh;
                stat[SIMDS + simd] = sm;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float th = 0.0f;
            float tm = 0.0f;
            for (int g = 0; g < SIMDS; ++g) {
                th += stat[g];
                tm += stat[SIMDS + g];
            }
            const float ih = rsqrt(th / float(H) + 1e-6f);
            const float im = rsqrt(tm / float(H) + 1e-6f);
            const size_t outBase = size_t(row) * 2 * H;
            for (int j = 0; j < PER; ++j) {
                const int i = int(tid) + j * T;
                if (i < H) {
                    out[outBase + i] = static_cast<OutT>(xh[j] * ih);
                    out[outBase + H + i] = static_cast<OutT>(xm[j] * im);
                }
            }
            """,
        ensureRowContiguous: true
    )

    static func supported(_ h: MLXArray, _ m: MLXArray, dtype: DType) -> Bool {
        enabled && h.shape == m.shape && [DType.bfloat16, .float16].contains(dtype)
    }

    /// `h`, `m` `[..., H]`. Returns `[..., 2H]` in `dtype`.
    static func normalized(_ h: MLXArray, _ m: MLXArray, dtype: DType) -> MLXArray {
        let hidden = h.dim(-1)
        var outer = h.shape
        outer.removeLast()
        let rows = outer.reduce(1, *)
        return kernel(
            [h.reshaped(rows, hidden), m.reshaped(rows, hidden)],
            template: [("H", hidden), ("OutT", dtype)],
            grid: (256, rows, 1), threadGroup: (256, 1, 1),
            outputShapes: [[rows, 2 * hidden]], outputDTypes: [dtype]
        )[0].reshaped(outer + [2 * hidden])
    }
}

/// Fused NAX prefill message gates (`J = 1` or `J = 3`, optional broadcast `h`
/// `[1, S, D]`): `gateNormInvKernel` -> `gateDownNaxSplitKernel` ->
/// `gateMmNaxKernel`. Eliminates the `[J, S, 2 * D]` intermediate and runs both
/// gate projections on `mpp::tensor_ops::matmul2d`.
enum Inkling2GateNAX {
    /// `DARKBLOOM_INKLING2_GATE_NAX=1` enables the NAX BF16 message-gate path
    /// (defaulted off because BF16 intermediate quantization alters exact greedy tokens).
    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_GATE_NAX"]?
            .lowercased()
        return raw.map { ["1", "true", "on", "yes"].contains($0) } ?? false
    }()

    /// Test hook: overrides `enabled` for the current task.
    @TaskLocal static var override: Bool? = nil

    static var active: Bool {
        (override ?? enabled) && Inkling2PagedAttention.neuralAcceleratorsAvailable
            && !Inkling2RowExact.active
    }

    /// Returns `w` in `.bfloat16` if it is already `.bfloat16` or lossless in BF16.
    static func exactBF16(_ w: MLXArray) -> MLXArray? {
        if w.dtype == .bfloat16 { return w }
        guard w.dtype == .float32 else { return nil }
        let half = w.asType(.bfloat16)
        eval(half)
        return arrayEqual(half.asType(.float32), w).item(Bool.self) ? half : nil
    }

    /// Ends with a newline: MLX appends the kernel signature right after it.
    private static let naxHeader = #"""
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

        #define INK2_FOR_HELD(c, i, row, col) \
          for (ushort i = 0, i##_cap = ushort((c).get_capacity()); i < i##_cap; ++i) \
            if ((c).is_valid_element(i)) \
              for (bool i##_go = true; i##_go; i##_go = false) \
                for (const auto i##_ids = (c).get_multidimensional_index(i); i##_go; i##_go = false) \
                  for (const int col = int(i##_ids[0]), row = int(i##_ids[1]); i##_go; i##_go = false)

        """#

    private static let gateNormInvKernel = MLXFast.metalKernel(
        name: "inkling2_gate_norm_inv",
        inputNames: ["h", "m"],
        outputNames: ["a", "b", "inv"],
        source: #"""
            constexpr int T = 256;
            constexpr int VEC_D = D / 4;
            constexpr int VEC_PER = (VEC_D + T - 1) / T;
            constexpr int SIMDS = T / 32;
            threadgroup float stat[2 * SIMDS];
            const uint S = uint(m_shape[1]);
            const uint row = threadgroup_position_in_grid.y;
            const uint j = row / S;
            const uint s = row - j * S;
            const uint aj = (AJ == 1) ? 0u : j;
            const uint tid = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint simd = simdgroup_index_in_threadgroup;
            const size_t hBase = (size_t(aj) * size_t(S) + size_t(s)) * size_t(D);
            const size_t mBase = size_t(row) * size_t(D);
            const bool writeA = (AJ != 1) || (j == 0u);
            float sh = 0.0f;
            float sm = 0.0f;
            for (int p = 0; p < VEC_PER; ++p) {
                const int v = int(tid) + p * T;
                if (v < VEC_D) {
                    const size_t off = size_t(v) * 4u;
                    const float4 hv = float4(*(const device vec<HT, 4>*)(h + hBase + off));
                    const float4 mv = float4(*(const device vec<MT, 4>*)(m + mBase + off));
                    if (writeA) {
                        *(device vec<bfloat, 4>*)(a + hBase + off) = vec<bfloat, 4>(hv);
                    }
                    *(device vec<bfloat, 4>*)(b + mBase + off) = vec<bfloat, 4>(mv);
                    sh = fma(hv.x, hv.x, sh);
                    sh = fma(hv.y, hv.y, sh);
                    sh = fma(hv.z, hv.z, sh);
                    sh = fma(hv.w, hv.w, sh);
                    sm = fma(mv.x, mv.x, sm);
                    sm = fma(mv.y, mv.y, sm);
                    sm = fma(mv.z, mv.z, sm);
                    sm = fma(mv.w, mv.w, sm);
                }
            }
            sh = simd_sum(sh);
            sm = simd_sum(sm);
            if (lane == 0) {
                stat[simd] = sh;
                stat[SIMDS + simd] = sm;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float th = 0.0f;
                float tm = 0.0f;
                for (int g = 0; g < SIMDS; ++g) {
                    th += stat[g];
                    tm += stat[SIMDS + g];
                }
                const size_t invBase = size_t(row) * 2u;
                inv[invBase] = rsqrt(th / float(D) + 1e-6f);
                inv[invBase + 1u] = rsqrt(tm / float(D) + 1e-6f);
            }
            """#,
        ensureRowContiguous: true
    )

    private static let gateDownNaxSplitKernel = MLXFast.metalKernel(
        name: "inkling2_gate_down_nax_split",
        inputNames: ["a", "b", "w", "inv"],
        outputNames: ["y"],
        source: #"""
            using namespace mpp::tensor_ops;

            constexpr int NT = 32 * NSG;
            static_assert(BM > 0 && BN % 16 == 0 && RANK % BN == 0 && (D % 4) == 0,
                          "gate_down_nax_split geometry");

            const uint tid = thread_position_in_threadgroup.x;
            const int S = a_shape[1];
            const int c0 = int(threadgroup_position_in_grid.x) * BN;
            const int r0 = int(threadgroup_position_in_grid.y) * BM;
            const int j = int(threadgroup_position_in_grid.z);
            const int tile_rows = min(BM, S - r0);
            if (tile_rows <= 0) return;

            const int aj = (AJ == 1) ? 0 : j;
            const size_t a_row_off = (size_t(aj) * size_t(S) + size_t(r0)) * size_t(D);
            const size_t b_row_off = (size_t(j) * size_t(S) + size_t(r0)) * size_t(D);
            const size_t w_base = (size_t(j) * size_t(RANK) + size_t(c0)) * size_t(2 * D);

            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
                (device bfloat*)a + a_row_off,
                dextents<int32_t, 2>(D, tile_rows),
                array<int32_t, 2>({1, D}));
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
                (device bfloat*)b + b_row_off,
                dextents<int32_t, 2>(D, tile_rows),
                array<int32_t, 2>({1, D}));
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW0(
                (device bfloat*)w + w_base,
                dextents<int32_t, 2>(D, BN),
                array<int32_t, 2>({1, 2 * D}));
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW1(
                (device bfloat*)w + w_base + size_t(D),
                dextents<int32_t, 2>(D, BN),
                array<int32_t, 2>({1, 2 * D}));

            constexpr auto desc = matmul2d_descriptor(
                BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                matmul2d_descriptor::mode::multiply);
            matmul2d<desc, execution_simdgroups<NSG>> op;
            auto cT0 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW0), float>();
            auto cT1 = op.template get_destination_cooperative_tensor<decltype(tB), decltype(tW1), float>();
            op.run(tA, tW0, cT0);
            op.run(tB, tW1, cT1);

            threadgroup float inv0[BM];
            threadgroup float inv1[BM];
            for (int r = int(tid); r < tile_rows; r += NT) {
                const size_t base = (size_t(j) * size_t(S) + size_t(r0 + r)) * 2u;
                inv0[r] = float(inv[base]);
                inv1[r] = float(inv[base + 1u]);
            }

            threadgroup bfloat stg[BM * (BN + 8)] __attribute__((aligned(16)));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            INK2_FOR_HELD(cT0, i, row_i, col_i) {
                if (row_i < tile_rows) {
                    stg[row_i * (BN + 8) + col_i] =
                        bfloat(cT0[i] * inv0[row_i] + cT1[i] * inv1[row_i]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = int(tid); e < tile_rows * (BN / 4); e += NT) {
                const int lr = e / (BN / 4);
                const int lc = (e % (BN / 4)) * 4;
                *(device vec<bfloat, 4>*)(y + ((size_t(j) * size_t(S) + size_t(r0 + lr))
                                               * size_t(RANK) + size_t(c0 + lc))) =
                    *(const threadgroup vec<bfloat, 4>*)(stg + lr * (BN + 8) + lc);
            }
            """#,
        header: naxHeader,
        ensureRowContiguous: true
    )

    private static let gateMmNaxKernel = MLXFast.metalKernel(
        name: "inkling2_gate_mm_nax",
        inputNames: ["aOrig", "msOrig", "st", "f", "g"],
        outputNames: ["y"],
        source: #"""
            using namespace mpp::tensor_ops;

            constexpr int NT = 32 * NSG;
            constexpr int ER = 16;
            constexpr int STRIDE = BN + 4;
            static_assert(BM % ER == 0 && BN % 16 == 0 && D % BN == 0, "gate_mm_nax geometry");

            const uint tid = thread_position_in_threadgroup.x;
            const int S = st_shape[1];
            const int c0 = int(threadgroup_position_in_grid.x) * BN;
            const int r0 = int(threadgroup_position_in_grid.y) * BM;
            const int j = int(threadgroup_position_in_grid.z);
            const int tile_rows = min(BM, S - r0);
            if (tile_rows <= 0) return;

            const int aj = (AJ == 1) ? 0 : j;

            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tST(
                (device bfloat*)st + (size_t(j) * size_t(S) + size_t(r0)) * size_t(RANK),
                dextents<int32_t, 2>(RANK, tile_rows),
                array<int32_t, 2>({1, RANK}));
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tF(
                (device bfloat*)f + (size_t(j) * size_t(D) + size_t(c0)) * size_t(RANK),
                dextents<int32_t, 2>(RANK, BN),
                array<int32_t, 2>({1, RANK}));
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tG(
                (device bfloat*)g + (size_t(j) * size_t(D) + size_t(c0)) * size_t(RANK),
                dextents<int32_t, 2>(RANK, BN),
                array<int32_t, 2>({1, RANK}));

            constexpr auto desc = matmul2d_descriptor(
                BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                matmul2d_descriptor::mode::multiply);
            matmul2d<desc, execution_simdgroups<NSG>> op;
            auto cF = op.template get_destination_cooperative_tensor<decltype(tST), decltype(tF), float>();
            auto cG = op.template get_destination_cooperative_tensor<decltype(tST), decltype(tG), float>();
            op.run(tST, tF, cF);
            op.run(tST, tG, cG);

            threadgroup float sf[ER * STRIDE] __attribute__((aligned(16)));
            threadgroup float sg[ER * STRIDE] __attribute__((aligned(16)));
            constexpr int VEC_PER_ROW = BN / 4;
            constexpr int EPI_T = ER * VEC_PER_ROW;

            for (int h = 0; h < BM / ER; ++h) {
                if (ER * h >= tile_rows) break;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                INK2_FOR_HELD(cF, i, row_i, col_i) {
                    const int r = row_i - ER * h;
                    if (r >= 0 && r < ER) sf[r * STRIDE + col_i] = float(cF[i]);
                }
                INK2_FOR_HELD(cG, i, row_i, col_i) {
                    const int r = row_i - ER * h;
                    if (r >= 0 && r < ER) sg[r * STRIDE + col_i] = float(cG[i]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int e = int(tid); e < EPI_T; e += NT) {
                    const int lr = e / VEC_PER_ROW;
                    const int lc = (e % VEC_PER_ROW) * 4;
                    const int row = ER * h + lr;
                    if (row < tile_rows) {
                        const size_t a_off =
                            (size_t(aj) * size_t(S) + size_t(r0 + row)) * size_t(D) + size_t(c0 + lc);
                        const size_t m_off =
                            (size_t(j) * size_t(S) + size_t(r0 + row)) * size_t(D) + size_t(c0 + lc);
                        const float4 av = float4(*(const device vec<AT, 4>*)(aOrig + a_off));
                        const float4 mv = float4(*(const device vec<MT, 4>*)(msOrig + m_off));
                        const float4 fv = float4(*(const threadgroup vec<float, 4>*)(sf + lr * STRIDE + lc));
                        const float4 gv = float4(*(const threadgroup vec<float, 4>*)(sg + lr * STRIDE + lc));
                        *(device float4*)(y + m_off) =
                            (float4(1.0f) - metal::precise::tanh(fv)) * av + metal::precise::tanh(gv) * mv;
                    }
                }
            }
            """#,
        header: naxHeader,
        ensureRowContiguous: true
    )

    /// `h`: `[AJ, S, D]` (`AJ == 1 || AJ == J`), `m`: `[J, S, D]`, `down`:
    /// `[J, RANK, 2 * D]` BF16, `forget`/`gain`: `[J, D, RANK]` BF16.
    /// Returns `[J, S, D]` FP32, or `nil` when not covered.
    static func apply(
        h: MLXArray, m: MLXArray, down: MLXArray, forget: MLXArray, gain: MLXArray
    ) -> MLXArray? {
        guard active, h.ndim == 3, m.ndim == 3, down.ndim == 3, forget.ndim == 3, gain.ndim == 3
        else { return nil }
        let (j, s, d) = (m.dim(0), m.dim(1), m.dim(2))
        let aj = h.dim(0)
        guard j >= 1, s >= 1, d >= 64, d % 64 == 0, aj == 1 || aj == j,
            h.dim(1) == s, h.dim(2) == d,
            j * s <= Int(Int32.max),
            h.dtype == .float32 || h.dtype == .bfloat16,
            m.dtype == .float32 || m.dtype == .bfloat16,
            down.dtype == .bfloat16, forget.dtype == .bfloat16, gain.dtype == .bfloat16
        else { return nil }
        let rank = down.dim(1)
        guard rank >= 32, rank % 32 == 0,
            down.shape == [j, rank, 2 * d],
            forget.shape == [j, d, rank],
            gain.shape == [j, d, rank]
        else { return nil }

        let normOut = gateNormInvKernel(
            [h, m],
            template: [("HT", h.dtype), ("MT", m.dtype), ("D", d), ("AJ", aj)],
            grid: (256, j * s, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[aj, s, d], [j, s, d], [j, s, 2]],
            outputDTypes: [.bfloat16, .bfloat16, .float32]
        )
        let (a, b, inv) = (normOut[0], normOut[1], normOut[2])

        let bm = 64
        let nsg = 8
        let nt = 32 * nsg
        let downBN = rank % 64 == 0 ? 64 : 32
        let st = gateDownNaxSplitKernel(
            [a, b, down, inv],
            template: [
                ("D", d), ("RANK", rank), ("AJ", aj), ("BM", bm), ("BN", downBN), ("NSG", nsg),
            ],
            grid: ((rank / downBN) * nt, (s + bm - 1) / bm, j),
            threadGroup: (nt, 1, 1),
            outputShapes: [[j, s, rank]],
            outputDTypes: [.bfloat16]
        )[0]

        let mmBN = d % 128 == 0 ? 128 : 64
        return gateMmNaxKernel(
            [h, m, st, forget, gain],
            template: [
                ("AT", h.dtype), ("MT", m.dtype), ("D", d), ("RANK", rank), ("AJ", aj),
                ("BM", bm), ("BN", mmBN), ("NSG", nsg),
            ],
            grid: ((d / mmBN) * nt, (s + bm - 1) / bm, j),
            threadGroup: (nt, 1, 1),
            outputShapes: [[j, s, d]],
            outputDTypes: [.float32]
        )[0]
    }

    /// Single-gate NAX path (`J = 1`): `h`, `m` `[..., D]`, `down` `[RANK, 2 * D]`,
    /// `forget`/`gain` `[D, RANK]`. Returns `[..., D]` FP32, or `nil`.
    static func applySingle(
        _ h: MLXArray, message m: MLXArray, down: MLXArray, forget: MLXArray, gain: MLXArray
    ) -> MLXArray? {
        guard active, h.ndim >= 1, h.shape == m.shape, down.ndim == 2, forget.ndim == 2,
            gain.ndim == 2
        else { return nil }
        let d = h.dim(-1)
        let rows = h.size / max(d, 1)
        let rank = down.dim(0)
        guard rows > 0, d > 0, down.dim(1) == 2 * d,
            forget.shape == [d, rank], gain.shape == [d, rank]
        else { return nil }
        guard
            let y = apply(
                h: h.reshaped(1, rows, d),
                m: m.reshaped(1, rows, d),
                down: down.reshaped(1, rank, 2 * d),
                forget: forget.reshaped(1, d, rank),
                gain: gain.reshaped(1, d, rank))
        else { return nil }
        return y.reshaped(h.shape)
    }
}
