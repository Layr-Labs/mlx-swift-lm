// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Hyper-connection mixer for decode and short MTP verify windows in two
// launches (three with DARKBLOOM_QWEN4_HC_TWO_LAUNCH=0) instead of the
// compiled trace's ~10 graph nodes. Decode is bound
// by host graph construction, so the node count is the cost.
//
// 1. `qwen4_hc_norm`: the pending injection keep(hyper + branch ⊗ inject)
//    and the grouped RMS norm. The sum of squares repeats MLX's
//    `row_reduce_looped` order: H/4 threads read 4 values each, then
//    simd_sum, threadgroup memory, simd_sum. MLX takes that kernel while
//    the reduction has fewer than 32 rows, so this path serves T ≤ 7.
// 2. `Qwen4ExpHCHybrid`: the low-rank down rows and the inject rows.
// 3. `qwen4_hc_upmix`: the up projection with the canonical per-row QMV
//    arithmetic (`Qwen4ExpAffineQMV`). Each simdgroup computes rows c, c+H,
//    c+2H and c+3H on x = silu(mix / hc) built in bfloat16, then
//    sigmoid × streams and MLX's `col_reduce_small` bfloat16 sum order
//    × 1/hc. One more threadgroup writes the injection 2·σ(raw / hc).
//
// Every rounding step and order is the compiled trace's, so the outputs
// are bit-identical to it (`Qwen4ExpHCFusedTests`).
// Kill: DARKBLOOM_QWEN4_HC_FUSED=0.
//
// Prefill chunks (T > 16) run `qwen4_hc_norm` and `qwen4_hc_tail` around
// the canonical projections (see `prefillPlan`). Kill:
// DARKBLOOM_QWEN4_HC_PREFILL=0.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum Qwen4ExpHCFusedInvocation: Sendable {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0

    nonisolated(unsafe) private static var prefillCalls = 0

    static func record() { lock.withLock { calls += 1 } }
    public static func snapshot() -> Int { lock.withLock { calls } }
    static func recordPrefill() { lock.withLock { prefillCalls += 1 } }
    /// Prefill mixers that took the norm and tail kernels.
    public static func prefillSnapshot() -> Int { lock.withLock { prefillCalls } }
}

enum Qwen4ExpHCFused {
    static let envFlag = "DARKBLOOM_QWEN4_HC_FUSED"
    /// MLX reduces the norm with `row_reduce_looped` below 32 rows (T·hc).
    static let maxTokens = 7

    static func isEnabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        guard let raw = environment[envFlag]?.trimmingCharacters(in: .whitespaces).lowercased()
        else { return true }
        return !["0", "false", "off", "no"].contains(raw)
    }

    /// The banks and shapes these kernels reproduce exactly; nil otherwise.
    /// `foldedRows`: the window holds independent decode rows (exact
    /// multirow), not one request's verify columns. Every kernel here is per
    /// token, so each row equals its own T = 1 launch at any window up to the
    /// hybrid projection's limit; `maxTokens` only bounds where a verify
    /// window still equals the compiled trace.
    static func plan(
        hyper: MLXArray, norm: Qwen4ExpRMSNorm, down: Linear, injection: Linear?, up: Linear,
        hcCount: Int, hiddenSize: Int, foldedRows: Bool = false
    ) -> Plan? {
        let widest = foldedRows ? Qwen4ExpHCHybrid.maxFoldedTokens : maxTokens
        guard isEnabled(), hcCount == 4, let injection,
            hyper.ndim == 3, hyper.dim(0) == 1, (1 ... widest).contains(hyper.dim(1)),
            hyper.dtype == .bfloat16, hyper.dim(2) == hcCount * hiddenSize,
            hiddenSize > 1024, hiddenSize <= 4096, hiddenSize.isMultiple(of: 128),
            norm.groupSize == hiddenSize, norm.dimensions == hcCount * hiddenSize,
            norm.weight.dtype == .bfloat16 || norm.weight.dtype == .float32,
            let bank = Qwen4ExpHCHybrid.compatible(down: down, injection: injection),
            bank.width == hcCount * hiddenSize,
            let upBank = up as? QuantizedLinear,
            ObjectIdentifier(type(of: upBank)) == ObjectIdentifier(QuantizedLinear.self),
            upBank.bias == nil, upBank.mode == .affine, let upBiases = upBank.biases,
            upBank.scales.dtype == .bfloat16, upBiases.dtype == .bfloat16,
            upBank.weight.dtype == .uint32
        else { return nil }
        let rows = bank.rows
        let outputs = hcCount * hiddenSize
        guard
            Qwen4ExpAffineQMV.matchesDecodeGeometry(
                tokens: 1, inputDim: rows, outputDim: outputs, bits: upBank.bits,
                groupSize: upBank.groupSize),
            upBank.weight.shape == [outputs, rows * upBank.bits / 32],
            upBank.scales.shape == [outputs, rows / upBank.groupSize],
            upBiases.shape == upBank.scales.shape
        else { return nil }
        return Plan(
            rows: rows, hidden: hiddenSize, hcCount: hcCount, up: upBank,
            packsPerThread: Qwen4ExpAffineQMV.packsPerThread(
                inputDim: rows, outputDim: outputs, bits: upBank.bits),
            windowLimit: widest)
    }

    struct Plan {
        let rows: Int
        let hidden: Int
        let hcCount: Int
        let up: QuantizedLinear
        let packsPerThread: Int
        /// Widest window this plan launches (folded rows go past `maxTokens`).
        var windowLimit: Int = Qwen4ExpHCFused.maxTokens
    }

    /// Single-precision normalizer as MLX's `NumberOfElements` computes it.
    private static let scalarLock = NSLock()
    nonisolated(unsafe) private static var scalars: [String: MLXArray] = [:]

    private static func scalar(_ value: Float, key: String) -> MLXArray {
        scalarLock.withLock {
            if let cached = scalars[key] { return cached }
            let array = MLXArray([value])
            eval(array)
            scalars[key] = array
            return array
        }
    }

    /// `(hidden, mixed, injection)`. `pending` is the previous branch's
    /// injection; without it `hyper` is the stream itself.
    static func apply(
        _ plan: Plan, hyper: MLXArray, pending: (branch: MLXArray, injection: MLXArray)?,
        norm: Qwen4ExpRMSNorm, down: Linear, injection: Linear, tokenGrouped: Bool? = nil
    ) -> (MLXArray, MLXArray, MLXArray)? {
        let tokens = hyper.dim(1)
        let width = plan.hcCount * plan.hidden
        let inverse = scalar(Float(1.0 / Double(plan.hidden)), key: "inv\(plan.hidden)")
        let eps = scalar(norm.eps, key: "eps\(norm.eps.bitPattern)")
        let residual = pending != nil
        // Norm + down/inject: one launch (`normHybrid`) or two.
        func stageA(_ hyper: MLXArray) -> (MLXArray, MLXArray, MLXArray)? {
            let branch = pending?.branch ?? hyper
            let inject = pending?.injection ?? hyper
            if let folded = normHybrid(
                plan, hyper: hyper, branch: branch, inject: inject, residual: residual,
                norm: norm, eps: eps, inverse: inverse, down: down, injection: injection,
                tokenGrouped: tokenGrouped)
            {
                return folded
            }
            let normOutputs = normKernel(
                [hyper, branch, inject, norm.weight, eps, inverse],
                template: [
                    ("T", hyper.dtype), ("WT", norm.weight.dtype), ("H", plan.hidden),
                    ("RESIDUAL", residual),
                ],
                grid: (plan.hidden / 4, plan.hcCount, tokens),
                threadGroup: (plan.hidden / 4, 1, 1),
                outputShapes: [[1, tokens, width], [1, tokens, width]],
                outputDTypes: [hyper.dtype, hyper.dtype])
            guard
                let projected = Qwen4ExpHCHybrid.apply(
                    normOutputs[1], down: down, injection: injection,
                    maxTokens: max(plan.windowLimit, Qwen4ExpHCHybrid.maxTokens),
                    tokenGrouped: tokenGrouped)
            else { return nil }
            return (residual ? normOutputs[0] : hyper, normOutputs[1], projected)
        }
        let hyperInput = Qwen4ExpStageRepeat.chained("hc.a", hyper) { stageA($0)?.2 ?? $0 }
        guard let stagedA = stageA(hyperInput) else { return nil }
        let (hidden, normed, combinedOut) = stagedA
        guard let upBiases = plan.up.biases else { return nil }
        // `Qwen4ExpHCHybrid.tokenGrouped`: one threadgroup per column tile
        // holds every token's two simdgroups.
        let grouped = Qwen4ExpHCHybrid.groups(tokens: tokens, override: tokenGrouped)
        func upmix(_ combined: MLXArray) -> [MLXArray] {
            (grouped ? groupedUpmixKernel : upmixKernel)(
                [combined, plan.up.weight, plan.up.scales, upBiases, normed],
                template: [
                    ("T", hyper.dtype), ("BITS", plan.up.bits), ("GS", plan.up.groupSize),
                    ("K_SIZE", plan.rows), ("H", plan.hidden),
                    ("PACKS_PER_THREAD", plan.packsPerThread),
                ],
                grid: grouped
                    ? (32, 2 * tokens * (plan.hidden / 2 + 1), 1)
                    : (32, 2 * (plan.hidden / 2 + 1), tokens),
                threadGroup: grouped ? (32, 2 * tokens, 1) : (32, 2, 1),
                outputShapes: [[1, tokens, plan.hidden], [1, tokens, plan.hcCount]],
                outputDTypes: [hyper.dtype, hyper.dtype])
        }
        let combined = Qwen4ExpStageRepeat.chained("hc.b", combinedOut) { upmix($0)[0] }
        let mixed = upmix(combined)
        Qwen4ExpHCFusedInvocation.record()
        return (hidden, mixed[0], mixed[1])
    }

    // MARK: Prefill

    /// Prefill chunks wider than the compiled mixer (T > 16): the norm and
    /// the stream mix run as one kernel each around the canonical
    /// projections, so the f32 norm temporaries and the [T, hc·H] gate and
    /// product never reach memory. MLX reduces the norm with
    /// `row_reduce_simple` from 32 rows on, which has `row_reduce_looped`'s
    /// per-row order (ceil(H/4) threads rounded to 32 for H > 1024, four
    /// reads each, simd_sum, threadgroup memory, simd_sum), and the stream
    /// mean with `col_reduce_small` at every T, so `qwen4_hc_norm` and
    /// `qwen4_hc_tail` keep the canonical bits. Kill:
    /// DARKBLOOM_QWEN4_HC_PREFILL=0.
    static let prefillEnvFlag = "DARKBLOOM_QWEN4_HC_PREFILL"
    static func isPrefillEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard
            let raw = environment[prefillEnvFlag]?.trimmingCharacters(in: .whitespaces)
                .lowercased()
        else { return true }
        return !["0", "false", "off", "no"].contains(raw)
    }

    struct PrefillPlan {
        let hidden: Int
        let hcCount: Int
    }

    static func prefillPlan(
        hyper: MLXArray, norm: Qwen4ExpRMSNorm, hcCount: Int, hiddenSize: Int
    ) -> PrefillPlan? {
        guard isPrefillEnabled(), hcCount == 4,
            hyper.ndim == 3, hyper.dim(0) == 1,
            hyper.dim(1) > Qwen4ExpHyperConnectionCompile.maxCompiledWidth,
            hyper.dtype == .bfloat16, hyper.dim(2) == hcCount * hiddenSize,
            hiddenSize > 1024, hiddenSize <= 4096, hiddenSize.isMultiple(of: 128),
            norm.groupSize == hiddenSize, norm.dimensions == hcCount * hiddenSize,
            norm.weight.dtype == .bfloat16 || norm.weight.dtype == .float32
        else { return nil }
        return PrefillPlan(hidden: hiddenSize, hcCount: hcCount)
    }

    /// `(hidden, normed)`: the pending injection (if any) and the grouped
    /// RMS norm of every token. `hidden` is `hyper` without a pending
    /// injection.
    static func normalize(
        _ plan: PrefillPlan, hyper: MLXArray,
        pending: (branch: MLXArray, injection: MLXArray)?, norm: Qwen4ExpRMSNorm
    ) -> (MLXArray, MLXArray) {
        let tokens = hyper.dim(1)
        let width = plan.hcCount * plan.hidden
        let inverse = scalar(Float(1.0 / Double(plan.hidden)), key: "inv\(plan.hidden)")
        let eps = scalar(norm.eps, key: "eps\(norm.eps.bitPattern)")
        let residual = pending != nil
        let outputs = normKernel(
            [
                hyper, pending?.branch ?? hyper, pending?.injection ?? hyper, norm.weight, eps,
                inverse,
            ],
            template: [
                ("T", hyper.dtype), ("WT", norm.weight.dtype), ("H", plan.hidden),
                ("RESIDUAL", residual),
            ],
            grid: (plan.hidden / 4, plan.hcCount, tokens),
            threadGroup: (plan.hidden / 4, 1, 1),
            outputShapes: [[1, tokens, residual ? width : 1], [1, tokens, width]],
            outputDTypes: [hyper.dtype, hyper.dtype])
        return (residual ? outputs[0] : hyper, outputs[1])
    }

    /// `(mixed, injection)` from the up projection's raw rows: σ(up) times
    /// the normed streams, averaged over the streams, and 2·σ(raw / hc) of
    /// the inject rows (`injectRaw` nil: ones, the final mixer's).
    static func tail(
        _ plan: PrefillPlan, up: MLXArray, normed: MLXArray, injectRaw: MLXArray?
    ) -> (MLXArray, MLXArray) {
        let tokens = normed.dim(1)
        let outputs = tailKernel(
            [up, normed, injectRaw ?? normed],
            template: [("T", normed.dtype), ("H", plan.hidden), ("INJECT", injectRaw != nil)],
            grid: (plan.hidden, tokens, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[1, tokens, plan.hidden], [1, tokens, plan.hcCount]],
            outputDTypes: [normed.dtype, normed.dtype])
        Qwen4ExpHCFusedInvocation.recordPrefill()
        let injection =
            injectRaw == nil
            ? MLXArray.ones([1, tokens, plan.hcCount], dtype: normed.dtype) : outputs[1]
        return (outputs[0], injection)
    }

    private static let tailKernel = MLXFast.metalKernel(
        name: "qwen4_hc_tail",
        inputNames: ["up", "normed", "raw"],
        outputNames: ["mixed", "injection"],
        source: tailSource,
        header: tailHeader,
        ensureRowContiguous: true)

    static let normKernel = MLXFast.metalKernel(
        name: "qwen4_hc_norm",
        inputNames: ["hyper", "branch", "inject", "weight", "eps", "inv"],
        outputNames: ["hidden", "normed"],
        source: normSource,
        header: "",
        ensureRowContiguous: true)

    private static let upmixKernel = MLXFast.metalKernel(
        name: "qwen4_hc_upmix",
        inputNames: ["combined", "w", "scales", "biases", "normed"],
        outputNames: ["mixed", "injection"],
        source: upmixSource,
        header: upmixHeader,
        ensureRowContiguous: true)

    private static let groupedUpmixKernel = MLXFast.metalKernel(
        name: "qwen4_hc_upmix_tg",
        inputNames: ["combined", "w", "scales", "biases", "normed"],
        outputNames: ["mixed", "injection"],
        source: Qwen4ExpHCHybrid.groupedSource(
            upmixSource,
            token: "const uint tok = threadgroup_position_in_grid.z;",
            simdgroup: "const uint sg = simdgroup_index_in_threadgroup;"),
        header: upmixHeader,
        ensureRowContiguous: true)
}

// One threadgroup per (token, stream); thread t owns values [4t, 4t + 4).
private let normSource = """
    const uint lid = thread_position_in_threadgroup.x;
    const uint nthreads = threads_per_threadgroup.x;
    const uint stream = threadgroup_position_in_grid.y;
    const uint tok = threadgroup_position_in_grid.z;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint nsimd = nthreads / 32;
    const size_t base = (size_t(tok) * 4 + stream) * H + lid * 4;
    const size_t branch_base = size_t(tok) * H + lid * 4;
    float xs[4];
    float total = 0.0f;
    for (int i = 0; i < 4; ++i) {
        T h;
        if (RESIDUAL) {
            T b = branch[branch_base + i];
            T g = inject[tok * 4 + stream];
            T weighted = b * g;
            h = hyper[base + i] + weighted;
            hidden[base + i] = h;
        } else {
            h = hyper[base + i];
        }
        float y = static_cast<float>(h);
        xs[i] = y;
        float sq = y * y;
        total = sq + total;
    }
    threadgroup float shared[32];
    threadgroup float row_sum[1];
    float partial = simd_sum(total);
    if (lane == 0) {
        shared[simd_gid] = partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float value = (lid < nsimd) ? shared[lid] : 0.0f;
    float sum = simd_sum(value);
    if (lid == 0) {
        row_sum[0] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = row_sum[0] * inv[0];
    float shifted = mean + eps[0];
    float r = metal::precise::rsqrt(shifted);
    for (int i = 0; i < 4; ++i) {
        float scaled = xs[i] * r;
        float factor = 1.0f + static_cast<float>(weight[stream * H + lid * 4 + i]);
        float out = scaled * factor;
        normed[base + i] = static_cast<T>(out);
    }
    """

// MLX is Copyright © 2023 Apple Inc. and licensed under the MIT License.
// The QMV helpers are `Qwen4ExpAffineQMV`'s, reading x from registers.
private let upmixHeader = """
    using namespace metal;

    template <int bits>
    inline constexpr short hcu_pack_factor() {
        return bits == 5 ? 8 : (bits == 6 ? 4 : 32 / bits);
    }

    template <int bits>
    inline constexpr short hcu_bytes_per_pack() {
        constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
        return power_of_2_bits ? 4 : (bits == 5 ? 5 : 3);
    }

    template <typename T>
    inline T hcu_sigmoid(T x) {
        auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
        return (x < 0) ? y : 1 - y;
    }

    template <typename T, int N, int bits>
    inline float hcu_load_vector(const thread T* x, thread float* xt) {
        float sum = 0.0f;
        if (bits == 4) {
            for (int i = 0; i < N; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 16.0f;
                xt[i + 2] = x[i + 2] / 256.0f;
                xt[i + 3] = x[i + 3] / 4096.0f;
            }
        } else if (bits == 5) {
            for (int i = 0; i < N; i += 8) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3]
                    + x[i + 4] + x[i + 5] + x[i + 6] + x[i + 7];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 32.0f;
                xt[i + 2] = x[i + 2] / 4.0f;
                xt[i + 3] = x[i + 3] / 128.0f;
                xt[i + 4] = x[i + 4] / 16.0f;
                xt[i + 5] = x[i + 5] / 2.0f;
                xt[i + 6] = x[i + 6] / 64.0f;
                xt[i + 7] = x[i + 7] / 8.0f;
            }
        } else if (bits == 6) {
            for (int i = 0; i < N; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 64.0f;
                xt[i + 2] = x[i + 2] / 16.0f;
                xt[i + 3] = x[i + 3] / 4.0f;
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) {
                sum += x[i];
                xt[i] = x[i];
            }
        }
        return sum;
    }

    template <int N, int bits>
    inline float hcu_qdot(
        const device uint8_t* w,
        const thread float* xt,
        float scale,
        float bias,
        float sum) {
        float accum = 0.0f;
        if (bits == 4) {
            const device uint16_t* ws = (const device uint16_t*)w;
            for (int i = 0; i < N / 4; ++i) {
                accum +=
                    (xt[4 * i] * (ws[i] & 0x000f)
                     + xt[4 * i + 1] * (ws[i] & 0x00f0)
                     + xt[4 * i + 2] * (ws[i] & 0x0f00)
                     + xt[4 * i + 3] * (ws[i] & 0xf000));
            }
        } else if (bits == 5) {
            for (int i = 0; i < N / 8; ++i) {
                const thread float* x8 = xt + 8 * i;
                const device uint8_t* wb = w + 5 * i;
                accum += (wb[0] & 0x1f) * x8[0];
                accum += (wb[0] & 0xe0) * x8[1];
                accum += (wb[1] & 0x3) * (x8[1] * 256.0f);
                accum += (wb[1] & 0x7c) * x8[2];
                accum += (wb[1] & 0x80) * x8[3];
                accum += (wb[2] & 0xf) * (x8[3] * 256.0f);
                accum += (wb[2] & 0xf0) * x8[4];
                accum += (wb[3] & 0x1) * (x8[4] * 256.0f);
                accum += (wb[3] & 0x3e) * x8[5];
                accum += (wb[3] & 0xc0) * x8[6];
                accum += (wb[4] & 0x7) * (x8[6] * 256.0f);
                accum += (wb[4] & 0xf8) * x8[7];
            }
        } else if (bits == 6) {
            for (int i = 0; i < N / 4; ++i) {
                const thread float* x4 = xt + 4 * i;
                const device uint8_t* wb = w + 3 * i;
                accum += (wb[0] & 0x3f) * x4[0];
                accum += (wb[0] & 0xc0) * x4[1];
                accum += (wb[1] & 0x0f) * (x4[1] * 256.0f);
                accum += (wb[1] & 0xf0) * x4[2];
                accum += (wb[2] & 0x03) * (x4[2] * 256.0f);
                accum += (wb[2] & 0xfc) * x4[3];
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) accum += xt[i] * w[i];
        }
        return scale * accum + sum * bias;
    }

    /// x = silu(mix / hc) in T, exactly as the trace's elementwise ops.
    template <typename T>
    inline T hcu_input(const device T* mix, int index) {
        T scaled = mix[index] / T(4.0f);
        T gate = hcu_sigmoid(scaled);
        T activated = scaled * gate;
        return activated;
    }
    """

// Simdgroup (tg, sg) owns column c = 2·tg + sg: up rows c + s·H, s < 4.
// Threadgroup H/2 writes the injection tail.
private let upmixSource = """
    constexpr int PF = hcu_pack_factor<BITS>();
    constexpr int BP = hcu_bytes_per_pack<BITS>();
    constexpr int PPT = PACKS_PER_THREAD;
    constexpr int VPT = PF * PPT;
    constexpr int BLOCK = VPT * 32;
    constexpr int SCALE_STEP = GS / VPT;
    constexpr int ROWS_OUT = 4 * H;
    const uint tg = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tok = threadgroup_position_in_grid.z;
    const device T* mix = combined + size_t(tok) * (K_SIZE + 4);

    if (tg == uint(H / 2)) {
        if (sg == 0 && lane < 4) {
            T raw = mix[K_SIZE + lane];
            T scaled = raw / T(4.0f);
            T gate = hcu_sigmoid(scaled);
            T doubled = T(2.0f) * gate;
            injection[tok * 4 + lane] = doubled;
        }
        return;
    }

    const int column = int(tg) * 2 + int(sg);
    // The stream values the mix reads at the end, loaded before the
    // projection so their latency overlaps it.
    T stream_pre[4];
    for (int s = 0; s < 4; ++s) {
        stream_pre[s] = normed[size_t(tok) * ROWS_OUT + column + s * H];
    }
    const int in_vec_size_w = K_SIZE * BP / PF;
    const int in_vec_size_g = K_SIZE / GS;
    const device uint8_t* ws[4];
    const device T* sc[4];
    const device T* bs[4];
    for (int s = 0; s < 4; ++s) {
        const int n = column + s * H;
        ws[s] = (const device uint8_t*)w + n * in_vec_size_w + int(lane) * PPT * BP;
        sc[s] = scales + n * in_vec_size_g + int(lane) / SCALE_STEP;
        bs[s] = biases + n * in_vec_size_g + int(lane) / SCALE_STEP;
    }
    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float xv[VPT];
    T xb[VPT];
    int k = 0;
    for (; k + BLOCK <= K_SIZE; k += BLOCK) {
        const int col = k + int(lane) * VPT;
        for (int i = 0; i < VPT; ++i) {
            xb[i] = hcu_input(mix, col + i);
        }
        float sum = hcu_load_vector<T, VPT, BITS>(xb, xv);
        for (int s = 0; s < 4; ++s) {
            result[s] += hcu_qdot<VPT, BITS>(
                ws[s], xv, float(sc[s][0]), float(bs[s][0]), sum);
            ws[s] += BLOCK * BP / PF;
            sc[s] += BLOCK / GS;
            bs[s] += BLOCK / GS;
        }
    }
    if (k < K_SIZE) {
        const int col = k + int(lane) * VPT;
        if (col < K_SIZE) {
            for (int i = 0; i < VPT; ++i) {
                xb[i] = (col + i < K_SIZE) ? hcu_input(mix, col + i) : T(0);
            }
            float sum = hcu_load_vector<T, VPT, BITS>(xb, xv);
            for (int s = 0; s < 4; ++s) {
                result[s] += hcu_qdot<VPT, BITS>(
                    ws[s], xv, float(sc[s][0]), float(bs[s][0]), sum);
            }
        }
    }
    T up[4];
    for (int s = 0; s < 4; ++s) {
        up[s] = T(simd_sum(result[s]));
    }
    if (lane == 0) {
        T zero = T(0);
        T total = zero;
        for (int s = 0; s < 4; ++s) {
            T gate = hcu_sigmoid(up[s]);
            T product = gate * stream_pre[s];
            T lifted = product + zero;
            total = s == 0 ? lifted : lifted + total;
        }
        T mean = total * T(0.25f);
        mixed[size_t(tok) * H + column] = mean;
    }
    """

// MARK: - Two launches: the norm folded into the hybrid projection

/// `qwen4_hc_norm` and `Qwen4ExpHCHybrid` in ONE launch, with the hybrid's
/// long per-lane block chains split across SIMD groups. One 256-thread
/// threadgroup per (8 down rows, token), plus one for the 4 inject rows:
///   1. The four stream sums of squares in `qwen4_hc_norm`'s exact order:
///      thread t of a stream's H/4-thread row adds the squares of its values
///      [4t, 4t + 4) in order, each 32 threads `simd_sum`, then one
///      `simd_sum` of the H/128 partials (lanes past them add zero). SIMD
///      group j takes half of stream j / 2's virtual SIMD groups, its lanes
///      playing each one's 32 threads in turn, so every `simd_sum` sees the
///      norm launch's values in its lane order.
///   2. The down tiles write the pending injection (`hidden`) and the normed
///      streams, a strided share each.
///   3. The hybrid's down rows (`qmv_fast`: 4 rows a SIMD group, one block of
///      32 lanes x VPT values per step): every block's per-lane `hc_qdot` is
///      the same value wherever it is computed, so the four SIMD groups of a
///      row quad each compute a quarter of the blocks, the first one adding
///      its own in order and the others' from threadgroup memory after
///      them, the lane chain `((0 + q0) + q1) + ...` of the stock traversal.
///      Then `simd_sum`. The inject rows (standalone N = 4 `qmv`) split their
///      block chain over all eight SIMD groups the same way.
///   The normed inputs are rebuilt in registers with the norm launch's
///   arithmetic. The up-mix launch is unchanged, so every output keeps the
///   three-launch bits; a 34-step chain becomes a 9-step one.
/// Windows run one token per grid slice (the token-grouped layout is for
/// the three-launch path). `DARKBLOOM_QWEN4_HC_TWO_LAUNCH=0` keeps three
/// launches.
extension Qwen4ExpHCFused {
    static let twoLaunchEnabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_TWO_LAUNCH"]?
            .trimmingCharacters(in: .whitespaces).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var twoLaunchOverride: Bool?
    static var twoLaunch: Bool { twoLaunchOverride ?? twoLaunchEnabledByEnvironment }

    static func packFactor(_ bits: Int) -> Int { bits == 5 ? 8 : (bits == 6 ? 4 : 32 / bits) }

    /// Row-blocks of per-lane qdot values the split launch stages in
    /// threadgroup memory (the down traversal's chains in quarters, the
    /// inject traversal's in eighths), or nil where the blocks do not split
    /// evenly or would pass 28 KB.
    static func stagedBlocks(hidden: Int, width: Int, downBits: Int, injectBits: Int) -> Int? {
        let downBlock = packFactor(downBits) * 2 * 32
        let injectBlock = packFactor(injectBits) * 32
        guard width.isMultiple(of: downBlock * 4), width.isMultiple(of: injectBlock * 8),
            hidden.isMultiple(of: downBlock), hidden.isMultiple(of: injectBlock)
        else { return nil }
        let downBlocks = width / downBlock
        let injectBlocks = width / injectBlock
        let staged = max(
            2 * 4 * (downBlocks - downBlocks / 4), 4 * (injectBlocks - injectBlocks / 8))
        return staged * 32 * 4 <= 28 * 1024 ? staged : nil
    }

    /// `(hidden, normed, combined)` for the up-mix launch, or nil where the
    /// hybrid projection or this split does not apply.
    static func normHybrid(
        _ plan: Plan, hyper: MLXArray, branch: MLXArray, inject: MLXArray, residual: Bool,
        norm: Qwen4ExpRMSNorm, eps: MLXArray, inverse: MLXArray, down: Linear,
        injection: Linear, tokenGrouped: Bool?
    ) -> (hidden: MLXArray, normed: MLXArray, combined: MLXArray)? {
        let tokens = hyper.dim(1)
        let width = plan.hcCount * plan.hidden
        guard twoLaunch, Qwen4ExpHCHybrid.isEnabled(),
            let bank = Qwen4ExpHCHybrid.compatible(down: down, injection: injection),
            bank.width == width,
            Qwen4ExpHCHybrid.eligible(
                hyper, width: width,
                maxTokens: max(plan.windowLimit, Qwen4ExpHCHybrid.maxTokens)),
            plan.hidden.isMultiple(of: 256), plan.hidden / 128 <= 32,
            let downBiases = bank.down.biases, let injectBiases = bank.injection.biases
        else { return nil }
        // Sixteen-way split (one 4-row quad a threadgroup) where it fits.
        if let staged = wideStagedBlocks(
            hidden: plan.hidden, width: width, downBits: bank.down.bits,
            injectBits: bank.injection.bits), bank.rows % 4 == 0
        {
            let outputs = normHybridWideKernel(rows: bank.rows)(
                [
                    hyper, branch, inject, norm.weight, eps, inverse, bank.down.weight,
                    bank.down.scales, downBiases, bank.injection.weight, bank.injection.scales,
                    injectBiases,
                ],
                template: [
                    ("T", hyper.dtype), ("WT", norm.weight.dtype), ("H", plan.hidden),
                    ("RESIDUAL", residual), ("DOWN_BITS", bank.down.bits),
                    ("INJECT_BITS", bank.injection.bits), ("K", width), ("STAGED", staged),
                ],
                grid: (512, bank.rows / 4 + 1, tokens),
                threadGroup: (512, 1, 1),
                outputShapes: [
                    residual ? [1, tokens, width] : [1], [1, tokens, width],
                    [1, tokens, bank.rows + plan.hcCount],
                ],
                outputDTypes: [hyper.dtype, hyper.dtype, hyper.dtype])
            Qwen4ExpHCHybridInvocation.recordNative()
            return (residual ? outputs[0] : hyper, outputs[1], outputs[2])
        }
        guard
            let staged = stagedBlocks(
                hidden: plan.hidden, width: width, downBits: bank.down.bits,
                injectBits: bank.injection.bits)
        else { return nil }
        let tiles = bank.rows / 8
        let outputs = normHybridKernel(rows: bank.rows)(
            [
                hyper, branch, inject, norm.weight, eps, inverse, bank.down.weight,
                bank.down.scales, downBiases, bank.injection.weight, bank.injection.scales,
                injectBiases,
            ],
            template: [
                ("T", hyper.dtype), ("WT", norm.weight.dtype), ("H", plan.hidden),
                ("RESIDUAL", residual), ("DOWN_BITS", bank.down.bits),
                ("INJECT_BITS", bank.injection.bits), ("K", width), ("STAGED", staged),
            ],
            grid: (256, tiles + 1, tokens),
            threadGroup: (256, 1, 1),
            outputShapes: [
                residual ? [1, tokens, width] : [1], [1, tokens, width],
                [1, tokens, bank.rows + plan.hcCount],
            ],
            outputDTypes: [hyper.dtype, hyper.dtype, hyper.dtype])
        Qwen4ExpHCHybridInvocation.recordNative()
        return (residual ? outputs[0] : hyper, outputs[1], outputs[2])
    }

    /// `DARKBLOOM_QWEN4_HC_WIDE_SPLIT=0` keeps the four-way split (8 rows a
    /// threadgroup).
    static let wideSplitEnabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_WIDE_SPLIT"] != "0"
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var wideSplitOverride: Bool?

    /// Row-blocks of per-lane qdot values the sixteen-way split stages (every
    /// SIMD group's share of the down or inject chains but the first one's),
    /// or nil where the chains do not split sixteen ways or the staged
    /// values would pass 30 KB.
    static func wideStagedBlocks(hidden: Int, width: Int, downBits: Int, injectBits: Int) -> Int? {
        guard wideSplitOverride ?? wideSplitEnabled, hidden.isMultiple(of: 512) else { return nil }
        let downBlock = packFactor(downBits) * 2 * 32
        let injectBlock = packFactor(injectBits) * 32
        guard width.isMultiple(of: downBlock * 16), width.isMultiple(of: injectBlock * 16)
        else { return nil }
        let downBlocks = width / downBlock
        let injectBlocks = width / injectBlock
        let staged = 4 * max(downBlocks - downBlocks / 16, injectBlocks - injectBlocks / 16)
        return staged * 32 * 4 <= 30 * 1024 ? staged : nil
    }

    private static let normHybridWideLock = NSLock()
    nonisolated(unsafe) private static var normHybridWideKernels: [Int: MLXFast.MLXFastKernel] = [:]

    static func normHybridWideKernel(rows: Int) -> MLXFast.MLXFastKernel {
        normHybridWideLock.withLock {
            if let kernel = normHybridWideKernels[rows] { return kernel }
            let kernel = MLXFast.metalKernel(
                name: "qwen4_hc_norm_hybrid_w16_r\(rows)",
                inputNames: [
                    "hyper", "branch", "inject", "weight", "eps", "inv", "down_w", "down_s",
                    "down_b", "inject_w", "inject_s", "inject_b",
                ],
                outputNames: ["hidden", "normed", "combined"],
                source: qwen4HCNormHybridWideSource(rows: rows),
                header: qwen4HCHybridHeader + qwen4HCNormHybridHeader,
                ensureRowContiguous: true)
            normHybridWideKernels[rows] = kernel
            return kernel
        }
    }

    private static let normHybridLock = NSLock()
    nonisolated(unsafe) private static var normHybridKernels: [Int: MLXFast.MLXFastKernel] = [:]

    static func normHybridKernel(rows: Int) -> MLXFast.MLXFastKernel {
        normHybridLock.withLock {
            if let kernel = normHybridKernels[rows] { return kernel }
            let kernel = MLXFast.metalKernel(
                name: "qwen4_hc_norm_hybrid_split_r\(rows)",
                inputNames: [
                    "hyper", "branch", "inject", "weight", "eps", "inv", "down_w", "down_s",
                    "down_b", "inject_w", "inject_s", "inject_b",
                ],
                outputNames: ["hidden", "normed", "combined"],
                source: qwen4HCNormHybridSource(rows: rows),
                header: qwen4HCHybridHeader + qwen4HCNormHybridHeader,
                ensureRowContiguous: true)
            normHybridKernels[rows] = kernel
            return kernel
        }
    }
}

private let qwen4HCNormHybridHeader = """

    template <typename T, int N, int bits>
    inline float hc_load_vector_regs(const thread T* x, thread float* xt) {
        float sum = 0.0f;
        if (bits == 4) {
            for (int i = 0; i < N; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 16.0f;
                xt[i + 2] = x[i + 2] / 256.0f;
                xt[i + 3] = x[i + 3] / 4096.0f;
            }
        } else if (bits == 5) {
            for (int i = 0; i < N; i += 8) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3]
                    + x[i + 4] + x[i + 5] + x[i + 6] + x[i + 7];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 32.0f;
                xt[i + 2] = x[i + 2] / 4.0f;
                xt[i + 3] = x[i + 3] / 128.0f;
                xt[i + 4] = x[i + 4] / 16.0f;
                xt[i + 5] = x[i + 5] / 2.0f;
                xt[i + 6] = x[i + 6] / 64.0f;
                xt[i + 7] = x[i + 7] / 8.0f;
            }
        } else if (bits == 6) {
            for (int i = 0; i < N; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 64.0f;
                xt[i + 2] = x[i + 2] / 16.0f;
                xt[i + 3] = x[i + 3] / 4.0f;
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; i++) {
                sum += x[i];
                xt[i] = x[i];
            }
        }
        return sum;
    }

    /// Stream s, value j of the (pending-injected) hyper row: `qwen4_hc_norm`'s
    /// `hyper + branch * inject` in T.
    template <typename T, bool RES>
    inline T hc_stream_value(
        const device T* hyper_row, const device T* branch_row, const thread T* gates,
        int hidden, int s, int j) {
        if (RES) {
            T b = branch_row[j];
            T g = gates[s];
            T weighted = b * g;
            T h = hyper_row[s * hidden + j] + weighted;
            return h;
        }
        return hyper_row[s * hidden + j];
    }

    /// `hc_qdot` / `hc_qdot_safe` (Fusion's text) reading the packed weight
    /// bytes from registers.
    template <int N, int bits>
    inline float hc_qdot_t(
        const thread uint8_t* w,
        const thread float* xt,
        float scale,
        float bias,
        float sum) {
        float accum = 0.0f;
        if (bits == 4) {
            const thread uint16_t* ws = (const thread uint16_t*)w;
            for (int i = 0; i < N / 4; ++i) {
                accum +=
                    (xt[4 * i] * (ws[i] & 0x000f)
                     + xt[4 * i + 1] * (ws[i] & 0x00f0)
                     + xt[4 * i + 2] * (ws[i] & 0x0f00)
                     + xt[4 * i + 3] * (ws[i] & 0xf000));
            }
        } else if (bits == 5) {
            for (int i = 0; i < N / 8; ++i) {
                xt += 8 * i;
                w += 5 * i;
                accum += (w[0] & 0x1f) * xt[0];
                accum += (w[0] & 0xe0) * xt[1];
                accum += (w[1] & 0x3) * (xt[1] * 256.0f);
                accum += (w[1] & 0x7c) * xt[2];
                accum += (w[1] & 0x80) * xt[3];
                accum += (w[2] & 0xf) * (xt[3] * 256.0f);
                accum += (w[2] & 0xf0) * xt[4];
                accum += (w[3] & 0x1) * (xt[4] * 256.0f);
                accum += (w[3] & 0x3e) * xt[5];
                accum += (w[3] & 0xc0) * xt[6];
                accum += (w[4] & 0x7) * (xt[6] * 256.0f);
                accum += (w[4] & 0xf8) * xt[7];
            }
        } else if (bits == 6) {
            for (int i = 0; i < N / 4; ++i) {
                xt += 4 * i;
                w += 3 * i;
                accum += (w[0] & 0x3f) * xt[0];
                accum += (w[0] & 0xc0) * xt[1];
                accum += (w[1] & 0x0f) * (xt[1] * 256.0f);
                accum += (w[1] & 0xf0) * xt[2];
                accum += (w[2] & 0x03) * (xt[2] * 256.0f);
                accum += (w[2] & 0xfc) * xt[3];
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) accum += xt[i] * w[i];
        }
        return scale * accum + sum * bias;
    }

    template <int N, int bits>
    inline float hc_qdot_safe_t(
        const thread uint8_t* w,
        const thread float* xt,
        float scale,
        float bias,
        float sum) {
        return hc_qdot_t<N, bits>(w, xt, scale, bias, sum);
    }

    /// `hc_normed_value` with the norm weight already loaded.
    template <typename T>
    inline T hc_normed_value_w(T h, float r, float wv) {
        float y = static_cast<float>(h);
        float scaled = y * r;
        float factor = 1.0f + wv;
        float out = scaled * factor;
        return static_cast<T>(out);
    }

    /// `qwen4_hc_norm`'s output value.
    template <typename T, typename WT>
    inline T hc_normed_value(T h, float r, const device WT* weight, int p) {
        float y = static_cast<float>(h);
        float scaled = y * r;
        float factor = 1.0f + static_cast<float>(weight[p]);
        float out = scaled * factor;
        return static_cast<T>(out);
    }
    """

/// The fused norm + hybrid body with sixteen SIMD groups a threadgroup: one
/// 4-row down quad (or the 4 inject rows) per threadgroup, SIMD group j
/// computing the blocks [j·NB/16, (j+1)·NB/16) of the rows' lane chains, j = 0
/// adding the others' staged values after its own in block order. The
/// stream sums of squares: SIMD group j takes a quarter of stream j / 4's
/// virtual SIMD groups (`qwen4_hc_norm`'s lane order).
func qwen4HCNormHybridWideSource(rows: Int) -> String {
    """
    const uint tg = threadgroup_position_in_grid.y;
    const uint tok = threadgroup_position_in_grid.z;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;
    constexpr int NSIMD = H / 128;
    constexpr int QUARTER_NSIMD = NSIMD / 4;
    constexpr int QUADS = \(rows / 4);
    constexpr int GROUPS = K / 64;
    // Down traversal (qmv_fast, two packs a lane) and inject traversal
    // (qmv, one pack a lane): this SIMD group's sixteenth of the blocks.
    constexpr int PF = hc_pack_factor<DOWN_BITS>();
    constexpr int BP = hc_bytes_per_pack<DOWN_BITS>();
    constexpr int ROW_BYTES = K * BP / PF;
    constexpr int PPT = 2;
    constexpr int VPT = PF * PPT;
    constexpr int BLOCK = VPT * 32;
    constexpr int SCALE_STEP = 64 / VPT;
    constexpr int NB = K / BLOCK;
    constexpr int NQ = NB / 16;
    constexpr int DW = PPT * BP;
    constexpr int IPF = hc_pack_factor<INJECT_BITS>();
    constexpr int IBP = hc_bytes_per_pack<INJECT_BITS>();
    constexpr int IROW_BYTES = K * IBP / IPF;
    constexpr int IVPT = IPF;
    constexpr int IBLOCK = IVPT * 32;
    constexpr int ISCALE_STEP = 64 / IVPT;
    constexpr int INB = K / IBLOCK;
    constexpr int NE = INB / 16;
    constexpr int IW = IBP;
    constexpr int NBLK = NQ > NE ? NQ : NE;
    constexpr int XN = (NQ * VPT > NE * IVPT) ? NQ * VPT : NE * IVPT;
    constexpr int WBYTES = (NQ * DW > NE * IW) ? NQ * DW : NE * IW;
    constexpr int WWORDS = (WBYTES + 3) / 4;
    const bool down_tg = tg < uint(QUADS);
    const int out_row = int(tg) * 4;
    const int nblk = down_tg ? NQ : NE;
    const int vpt = down_tg ? VPT : IVPT;
    const int blk = down_tg ? BLOCK : IBLOCK;
    const device T* hyper_row = hyper + size_t(tok) * K;
    const device T* branch_row = branch + size_t(tok) * H;
    T inject_row[4];
    for (int s = 0; s < 4; ++s) {
        inject_row[s] = RESIDUAL ? T(inject[size_t(tok) * 4 + s]) : T(0);
    }
    threadgroup float hc_part[4 * NSIMD];
    threadgroup float staged_q[STAGED * 32];
    threadgroup float lead_q[4 * 32];

    // Prefetch, independent of the norm: this SIMD group's weight bytes,
    // scales and biases, its stream values (with the pending injection) and
    // norm weights, so their latency overlaps the sums of squares.
    uint32_t wreg[4][WWORDS];
    T sreg[NBLK][4];
    T breg[NBLK][4];
    T hreg[XN];
    float wnreg[XN];
    for (int bi = 0; bi < nblk; ++bi) {
        const int b = int(sg) * nblk + bi;
        for (int row = 0; row < 4; ++row) {
            thread uint8_t* wb = (thread uint8_t*)wreg[row];
            if (down_tg) {
                const int k = b * BLOCK;
                const device uint8_t* wp = (const device uint8_t*)down_w
                    + (out_row + row) * ROW_BYTES + int(lane) * PPT * BP + k * BP / PF;
                for (int j = 0; j < DW; ++j) wb[bi * DW + j] = wp[j];
                sreg[bi][row] = down_s[(out_row + row) * GROUPS + int(lane) / SCALE_STEP + k / 64];
                breg[bi][row] = down_b[(out_row + row) * GROUPS + int(lane) / SCALE_STEP + k / 64];
            } else {
                const int k = b * IBLOCK;
                const device uint8_t* wp = (const device uint8_t*)inject_w
                    + row * IROW_BYTES + int(lane) * IBP + k * IBP / IPF;
                for (int j = 0; j < IW; ++j) wb[bi * IW + j] = wp[j];
                sreg[bi][row] = inject_s[row * GROUPS + int(lane) / ISCALE_STEP + k / 64];
                breg[bi][row] = inject_b[row * GROUPS + int(lane) / ISCALE_STEP + k / 64];
            }
        }
        for (int i = 0; i < vpt; ++i) {
            const int p = b * blk + int(lane) * vpt + i;
            const int s = p / H;
            hreg[bi * vpt + i] = hc_stream_value<T, RESIDUAL>(
                hyper_row, branch_row, inject_row, H, s, p - s * H);
            wnreg[bi * vpt + i] = static_cast<float>(weight[p]);
        }
    }

    {
        const int s = int(sg) / 4;
        for (int vv = 0; vv < QUARTER_NSIMD; ++vv) {
            const int v = (int(sg) % 4) * QUARTER_NSIMD + vv;
            const int t = v * 32 + int(lane);
            float total = 0.0f;
            for (int i = 0; i < 4; ++i) {
                T h = hc_stream_value<T, RESIDUAL>(
                    hyper_row, branch_row, inject_row, H, s, t * 4 + i);
                float y = static_cast<float>(h);
                float sq = y * y;
                total = sq + total;
            }
            float partial = simd_sum(total);
            if (lane == 0) {
                hc_part[s * NSIMD + v] = partial;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r[4];
    for (int s = 0; s < 4; ++s) {
        float value = (lane < uint(NSIMD)) ? hc_part[s * NSIMD + int(lane)] : 0.0f;
        float sum = simd_sum(value);
        float mean = sum * inv[0];
        float shifted = mean + eps[0];
        r[s] = metal::precise::rsqrt(shifted);
    }

    if (down_tg) {
        for (int p = int(tg) * 512 + int(tid); p < K; p += QUADS * 512) {
            const int s = p / H;
            const int j = p - s * H;
            T h = hc_stream_value<T, RESIDUAL>(hyper_row, branch_row, inject_row, H, s, j);
            if (RESIDUAL) {
                hidden[size_t(tok) * K + p] = h;
            }
            normed[size_t(tok) * K + p] = hc_normed_value<T, WT>(h, r[s], weight, p);
        }
    }

    // This SIMD group's blocks: the qdot of each block and row, from the
    // prefetched values; SIMD group 0 keeps its running lane chain.
    float result[4] = {0.0f};
    for (int bi = 0; bi < nblk; ++bi) {
        const int b = int(sg) * nblk + bi;
        float xv[XN > VPT ? XN : VPT];
        T xb[XN > VPT ? XN : VPT];
        for (int i = 0; i < vpt; ++i) {
            const int p = b * blk + int(lane) * vpt + i;
            const int s = p / H;
            xb[i] = hc_normed_value_w<T>(hreg[bi * vpt + i], r[s], wnreg[bi * vpt + i]);
        }
        float sum;
        if (down_tg) {
            sum = hc_load_vector_regs<T, VPT, DOWN_BITS>(xb, xv);
        } else {
            sum = hc_load_vector_regs<T, IVPT, INJECT_BITS>(xb, xv);
        }
        for (int row = 0; row < 4; ++row) {
            const thread uint8_t* wb = (const thread uint8_t*)wreg[row];
            float q;
            if (down_tg) {
                q = hc_qdot_t<VPT, DOWN_BITS>(
                    wb + bi * DW, xv, float(sreg[bi][row]), float(breg[bi][row]), sum);
            } else if (b < INB - 1) {
                q = hc_qdot_t<IVPT, INJECT_BITS>(
                    wb + bi * IW, xv, float(sreg[bi][row]), float(breg[bi][row]), sum);
            } else {
                q = hc_qdot_safe_t<IVPT, INJECT_BITS>(
                    wb + bi * IW, xv, float(sreg[bi][row]), float(breg[bi][row]), sum);
            }
            if (sg == 0) {
                result[row] += q;
            } else {
                const int nstage = (down_tg ? NB : INB) - nblk;
                staged_q[(row * nstage + (b - nblk)) * 32 + int(lane)] = q;
            }
        }
    }
    if (sg == 0) {
        for (int row = 0; row < 4; ++row) {
            lead_q[row * 32 + int(lane)] = result[row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // SIMD group `row` finishes that row's lane chain in block order.
    if (sg >= 4) return;
    const int row = int(sg);
    const int total_blocks = down_tg ? NB : INB;
    const int nstage = total_blocks - nblk;
    float acc = lead_q[row * 32 + int(lane)];
    for (int b = nblk; b < total_blocks; ++b) {
        acc += staged_q[(row * nstage + (b - nblk)) * 32 + int(lane)];
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        combined[size_t(tok) * \(rows + 4) + (down_tg ? out_row + row : \(rows) + row)] = T(acc);
    }
    """
}

/// The fused norm + split hybrid body for a `rows`-row down bank.
func qwen4HCNormHybridSource(rows: Int) -> String {
    """
    const uint tg = threadgroup_position_in_grid.y;
    const uint tok = threadgroup_position_in_grid.z;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;
    constexpr int NSIMD = H / 128;
    constexpr int HALF_NSIMD = NSIMD / 2;
    constexpr int TILES = \(rows / 8);
    const device T* hyper_row = hyper + size_t(tok) * K;
    const device T* branch_row = branch + size_t(tok) * H;
    // The four injection gates (a small input MLX may bind in constant
    // memory), read once as the norm launch reads them.
    T inject_row[4];
    for (int s = 0; s < 4; ++s) {
        inject_row[s] = RESIDUAL ? T(inject[size_t(tok) * 4 + s]) : T(0);
    }
    threadgroup float hc_part[4 * NSIMD];
    threadgroup float staged_q[STAGED * 32];

    // 1. qwen4_hc_norm's sums of squares: SIMD group sg takes stream sg / 2,
    //    virtual SIMD groups [(sg % 2) * NSIMD / 2, ...); lane l plays thread
    //    32v + l of virtual SIMD group v.
    {
        const int s = int(sg) / 2;
        for (int vv = 0; vv < HALF_NSIMD; ++vv) {
            const int v = (int(sg) % 2) * HALF_NSIMD + vv;
            const int t = v * 32 + int(lane);
            float total = 0.0f;
            for (int i = 0; i < 4; ++i) {
                T h = hc_stream_value<T, RESIDUAL>(
                    hyper_row, branch_row, inject_row, H, s, t * 4 + i);
                float y = static_cast<float>(h);
                float sq = y * y;
                total = sq + total;
            }
            float partial = simd_sum(total);
            if (lane == 0) {
                hc_part[s * NSIMD + v] = partial;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r[4];
    for (int s = 0; s < 4; ++s) {
        float value = (lane < uint(NSIMD)) ? hc_part[s * NSIMD + int(lane)] : 0.0f;
        float sum = simd_sum(value);
        float mean = sum * inv[0];
        float shifted = mean + eps[0];
        r[s] = metal::precise::rsqrt(shifted);
    }

    constexpr int GROUPS = K / 64;

    if (tg < uint(TILES)) {
        // 2. This tile's share of the hidden and normed streams.
        for (int p = int(tg) * 256 + int(tid); p < K; p += TILES * 256) {
            const int s = p / H;
            const int j = p - s * H;
            T h = hc_stream_value<T, RESIDUAL>(hyper_row, branch_row, inject_row, H, s, j);
            if (RESIDUAL) {
                hidden[size_t(tok) * K + p] = h;
            }
            normed[size_t(tok) * K + p] = hc_normed_value<T, WT>(h, r[s], weight, p);
        }

        // 3. Down rows: quad rq (4 rows) of this tile; SIMD group sg takes
        //    the blocks [kq * NQ, (kq + 1) * NQ) of the quad's lane chains.
        constexpr int PF = hc_pack_factor<DOWN_BITS>();
        constexpr int BP = hc_bytes_per_pack<DOWN_BITS>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int PPT = 2;
        constexpr int VPT = PF * PPT;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = 64 / VPT;
        constexpr int NB = K / BLOCK;
        constexpr int NQ = NB / 4;
        const int rq = int(sg) / 4;
        const int kq = int(sg) % 4;
        const int out_row = int(tg) * 8 + rq * 4;
        float result[4] = {0.0f};
        float xv[VPT];
        T xb[VPT];
        for (int b = kq * NQ; b < (kq + 1) * NQ; ++b) {
            const int k = b * BLOCK;
            const device uint8_t* wp = (const device uint8_t*)down_w
                + out_row * ROW_BYTES + int(lane) * PPT * BP + k * BP / PF;
            const device T* sp = down_s + out_row * GROUPS + int(lane) / SCALE_STEP + k / 64;
            const device T* bp = down_b + out_row * GROUPS + int(lane) / SCALE_STEP + k / 64;
            for (int i = 0; i < VPT; ++i) {
                const int p = k + int(lane) * VPT + i;
                const int s = p / H;
                T h = hc_stream_value<T, RESIDUAL>(
                    hyper_row, branch_row, inject_row, H, s, p - s * H);
                xb[i] = hc_normed_value<T, WT>(h, r[s], weight, p);
            }
            float sum = hc_load_vector_regs<T, VPT, DOWN_BITS>(xb, xv);
            for (int row = 0; row < 4; ++row) {
                if (kq == 0) {
                    result[row] += hc_qdot<VPT, DOWN_BITS>(
                        wp + row * ROW_BYTES,
                        xv,
                        float(sp[row * GROUPS]),
                        float(bp[row * GROUPS]),
                        sum);
                } else {
                    staged_q[((rq * 4 + row) * (NB - NQ) + (b - NQ)) * 32 + int(lane)] =
                        hc_qdot<VPT, DOWN_BITS>(
                            wp + row * ROW_BYTES,
                            xv,
                            float(sp[row * GROUPS]),
                            float(bp[row * GROUPS]),
                            sum);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kq != 0) return;
        for (int row = 0; row < 4; ++row) {
            for (int b = NQ; b < NB; ++b) {
                result[row] += staged_q[((rq * 4 + row) * (NB - NQ) + (b - NQ)) * 32 + int(lane)];
            }
            result[row] = simd_sum(result[row]);
            if (lane == 0) combined[size_t(tok) * \(rows + 4) + out_row + row] = T(result[row]);
        }
        return;
    }

    // 4. Inject rows (standalone N = 4 qmv): SIMD group sg takes the blocks
    //    [sg * NE, (sg + 1) * NE) of the 4 rows' lane chains.
    constexpr int IPF = hc_pack_factor<INJECT_BITS>();
    constexpr int IBP = hc_bytes_per_pack<INJECT_BITS>();
    constexpr int IROW_BYTES = K * IBP / IPF;
    constexpr int VPT = IPF;
    constexpr int BLOCK = VPT * 32;
    constexpr int SCALE_STEP = 64 / VPT;
    constexpr int NB = K / BLOCK;
    constexpr int NE = NB / 8;
    float result[4] = {0.0f};
    float xv[VPT];
    T xb[VPT];
    for (int b = int(sg) * NE; b < (int(sg) + 1) * NE; ++b) {
        const int k = b * BLOCK;
        const device uint8_t* wp = (const device uint8_t*)inject_w
            + int(lane) * IBP + k * IBP / IPF;
        const device T* sp = inject_s + int(lane) / SCALE_STEP + k / 64;
        const device T* bp = inject_b + int(lane) / SCALE_STEP + k / 64;
        for (int i = 0; i < VPT; ++i) {
            const int p = k + int(lane) * VPT + i;
            const int s = p / H;
            T h = hc_stream_value<T, RESIDUAL>(
                hyper_row, branch_row, inject_row, H, s, p - s * H);
            xb[i] = hc_normed_value<T, WT>(h, r[s], weight, p);
        }
        float sum = hc_load_vector_regs<T, VPT, INJECT_BITS>(xb, xv);
        for (int row = 0; row < 4; ++row) {
            float q;
            if (b < NB - 1) {
                q = hc_qdot<VPT, INJECT_BITS>(
                    wp + row * IROW_BYTES,
                    xv,
                    float(sp[row * GROUPS]),
                    float(bp[row * GROUPS]),
                    sum);
            } else {
                q = hc_qdot_safe<VPT, INJECT_BITS>(
                    wp + row * IROW_BYTES,
                    xv,
                    float(sp[row * GROUPS]),
                    float(bp[row * GROUPS]),
                    sum);
            }
            if (sg == 0) {
                result[row] += q;
            } else {
                staged_q[(row * (NB - NE) + (b - NE)) * 32 + int(lane)] = q;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    for (int row = 0; row < 4; ++row) {
        for (int b = NE; b < NB; ++b) {
            result[row] += staged_q[(row * (NB - NE) + (b - NE)) * 32 + int(lane)];
        }
        result[row] = simd_sum(result[row]);
        if (lane == 0) combined[size_t(tok) * \(rows + 4) + \(rows) + row] = T(result[row]);
    }
    """
}

private let tailHeader = """
    template <typename T>
    inline T hct_sigmoid(T x) {
        auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
        return (x < 0) ? y : 1 - y;
    }
    """

// Thread (c, tok): mixed[tok, c] from up and normed rows c + s·H, s < 4, in
// `qwen4_hc_upmix`'s epilogue order; threads c < 4 also write injection c.
private let tailSource = """
    const uint column = thread_position_in_grid.x;
    const uint tok = thread_position_in_grid.y;
    const device T* gates = up + size_t(tok) * 4 * H;
    const device T* streams = normed + size_t(tok) * 4 * H;
    T zero = T(0);
    T total = zero;
    for (int s = 0; s < 4; ++s) {
        T gate = hct_sigmoid(gates[column + s * H]);
        T product = gate * streams[column + s * H];
        T lifted = product + zero;
        total = s == 0 ? lifted : lifted + total;
    }
    T mean = total * T(0.25f);
    mixed[size_t(tok) * H + column] = mean;
    if (INJECT && column < 4) {
        T value = raw[size_t(tok) * 4 + column];
        T scaled = value / T(4.0f);
        T gate = hct_sigmoid(scaled);
        T doubled = T(2.0f) * gate;
        injection[size_t(tok) * 4 + column] = doubled;
    }
    """
