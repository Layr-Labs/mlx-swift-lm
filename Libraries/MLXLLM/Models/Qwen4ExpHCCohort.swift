// Copyright © 2026 Eigen Labs.
//
// The mixer of six, eight, nine or twelve token rows of several requests in three
// launches that read its weights once: norm, down + inject, up. The folded
// launches they replace give every row its own threadgroup, so each row reads
// the banks again.
//
// The projection is `qwen4_hc_window_projection_pair8` with the number of rows
// as a parameter and one input: every K block of a weight row is multiplied
// with all rows, in four passes, so the staged terms stay within 512 bytes a
// row and SIMD group. The up-mix is `qwen4_hc_upmix_act_quad_pair8_reuse` in
// chunks of three or four rows. Each row's terms are added in the order of its
// own one-request launch, so its bits don't depend on the rows beside it.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// `DARKBLOOM_QWEN4_COHORT_MIXER_ROWS=1`: off unless it is exactly `1`.
enum Qwen4ExpHCCohort {
    static let environmentKey = "DARKBLOOM_QWEN4_COHORT_MIXER_ROWS"
    static let enabledInProcess = Qwen4ExpEnvironment.processSnapshot[environmentKey] == "1"
    /// Tests only (nil: the process's setting).
    @TaskLocal static var override: Bool?
    static var enabled: Bool { override ?? enabledInProcess }

    /// Mixers that served requests with these launches, by joint rows. A load's checks don't count.
    static var servedByRows: [Int: Int] { CBv2WayCounts.bySize(.mixers).mapValues { Int($0) } }

    /// Three requests with one to three drafts each, and two or four with
    /// three or one.
    static let widths = [6, 8, 9, 12]
    /// The row counts a load checks: with `COHORT_WINDOW_ROWS` none wider than its windows.
    static func checked(largerWindows: [Int] = Qwen4ExpMultirow.largerWindows) -> [Int] {
        guard let widest = largerWindows.max() else { return widths }
        return widths.filter { $0 <= widest }
    }
    /// Rows the up-mix takes in one pass over a column's weights.
    static func chunk(_ rows: Int) -> Int { rows.isMultiple(of: 4) ? 4 : 3 }

    struct Launches: Sendable {
        let rows: Int
        let weightType: DType
        let norm: MLXFast.MLXFastKernel.Launch
        let project: MLXFast.MLXFastKernel.Launch
        let up: MLXFast.MLXFastKernel.Launch

        /// `(hidden, mixed, injection)` of `[1, rows, ...]` inputs, as
        /// `Qwen4ExpHCFused.apply` returns them.
        func callAsFunction(
            hyper: MLXArray, branch: MLXArray, inject: MLXArray, norm weight: MLXArray,
            eps: MLXArray, inverse: MLXArray, down: QuantizedLinear, injection: QuantizedLinear,
            up bank: QuantizedLinear
        ) -> (MLXArray, MLXArray, MLXArray)? {
            guard let downBiases = down.biases, let injectBiases = injection.biases,
                let upBiases = bank.biases
            else { return nil }
            let n = norm([hyper, branch, inject, weight, eps, inverse])
            guard n.count == 2 else { return nil }
            let p = project([
                n[1], down.weight, down.scales, downBiases, injection.weight, injection.scales,
                injectBiases,
            ])
            guard p.count == 2 else { return nil }
            let u = up([p[0], bank.weight, bank.scales, upBiases, n[1], p[1]])
            guard u.count == 2 else { return nil }
            return (n[0], u[0], u[1])
        }
    }

    static func prepare(rows: Int, weightType: DType) -> Launches {
        let wide = [1, rows, 8192]
        return Launches(
            rows: rows, weightType: weightType,
            norm: Qwen4ExpHCFused.normKernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("WT", weightType), ("H", 2048), ("RESIDUAL", true),
                ],
                grid: (512, 4, rows), threadGroup: (512, 1, 1),
                outputShapes: [wide, wide], outputDTypes: [.bfloat16, .bfloat16]),
            project: projectKernel.prepare(
                template: [("T", DType.bfloat16), ("ROWS", rows)],
                grid: (256, 132, 1), threadGroup: (256, 1, 1),
                outputShapes: [[1, rows, 260], [1, rows, 256]],
                outputDTypes: [.bfloat16, .bfloat16]),
            up: upKernel.prepare(
                template: [("T", DType.bfloat16), ("ROWS", rows), ("CHUNK", chunk(rows))],
                grid: (128, 513, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, rows, 2048], [1, rows, 4]],
                outputDTypes: [.bfloat16, .bfloat16]))
    }

    /// The one bank shape these launches read: the mixers of Qwen4-35B-A3B.
    private static func bank(_ layer: Linear?, outputs: Int, inputs: Int) -> QuantizedLinear? {
        guard let layer, type(of: layer) == QuantizedLinear.self,
            let q = layer as? QuantizedLinear, q.bits == 8, q.groupSize == 64,
            q.globalScale == nil, q.bias == nil, q.weight.dtype == .uint32,
            q.weight.shape == [outputs, inputs / 4], q.scales.dtype == .bfloat16,
            q.scales.shape == [outputs, inputs / 64], let biases = q.biases,
            biases.dtype == .bfloat16, biases.shape == [outputs, inputs / 64]
        else { return nil }
        return q
    }

    /// One mixer's banks, looked at once at load, and the launches that passed.
    final class Mixer {
        let launches: [Int: Launches]
        private let down: QuantizedLinear
        private let injection: QuantizedLinear
        private let up: QuantizedLinear
        private let eps: MLXArray
        private let inverse: MLXArray

        init?(_ mixer: Qwen4ExpGatedResidual, launches: [Int: Launches]) {
            let norm = mixer.hcNorm
            guard mixer.exactMultirow, mixer.hcCount == 4, mixer.hiddenSize == 2048,
                norm.groupSize == 2048, norm.dimensions == 8192,
                let down = bank(mixer.inputMixWeightDown, outputs: 256, inputs: 8192),
                let injection = bank(mixer.blockInjectWeight, outputs: 4, inputs: 8192),
                let up = bank(mixer.inputMixWeightUp, outputs: 8192, inputs: 256)
            else { return nil }
            self.launches = launches
            self.down = down
            self.injection = injection
            self.up = up
            eps = Qwen4ExpHCFused.scalar(norm.eps, key: "eps\(norm.eps.bitPattern)")
            inverse = Qwen4ExpHCFused.scalar(Float(1.0 / 2048.0), key: "inv2048")
        }

        /// `injectThenProject` of `[B, T, ...]` rows with two or more tokens a
        /// request, or nil: the folded launches.
        func apply(
            _ mixer: Qwen4ExpGatedResidual, hyper: MLXArray, branch: MLXArray, inject: MLXArray
        ) -> (MLXArray, MLXArray, MLXArray)? {
            let (batch, width) = (hyper.dim(0), hyper.dim(1))
            let rows = batch * width
            guard batch > 1, width > 1, let launch = launches[rows], enabled,
                mixer.inputMixWeightDown === down, mixer.blockInjectWeight === injection,
                mixer.inputMixWeightUp === up, mixer.hcNorm.weight.dtype == launch.weightType,
                hyper.dtype == .bfloat16, branch.dtype == .bfloat16, inject.dtype == .bfloat16,
                Qwen4ExpHyperConnectionCompile.isEnabled(), Qwen4ExpHCFused.isEnabled(),
                Qwen4ExpStageRepeat.spec == nil
            else { return nil }
            guard
                let out = launch(
                    hyper: hyper.reshaped(1, rows, -1), branch: branch.reshaped(1, rows, -1),
                    inject: inject.reshaped(1, rows, -1), norm: mixer.hcNorm.weight, eps: eps,
                    inverse: inverse, down: down, injection: injection, up: up)
            else { return nil }
            CBv2WayCounts.took(.mixers, rows)
            return (
                out.0.reshaped(batch, width, -1), out.1.reshaped(batch, width, -1),
                out.2.reshaped(batch, width, -1)
            )
        }

        fileprivate func raw(
            _ launch: Launches, _ mixer: Qwen4ExpGatedResidual, _ hyper: MLXArray,
            _ branch: MLXArray, _ inject: MLXArray
        ) -> (MLXArray, MLXArray, MLXArray)? {
            launch(
                hyper: hyper, branch: branch, inject: inject, norm: mixer.hcNorm.weight, eps: eps,
                inverse: inverse, down: down, injection: injection, up: up)
        }
    }

    /// At load: each row count is kept only if every row of it has the bits of
    /// that row alone, one token of one request, on six real mixers. No time
    /// trial: `Qwen4ExpKernelTable` doesn't time what it doesn't list.
    static func prepare(_ mixers: [Qwen4ExpGatedResidual]) {
        for mixer in mixers { mixer.cohort = nil }
        guard enabled, Device.defaultDevice().deviceType == .gpu, mixers.count >= 6 else { return }
        var passed = [Int: Launches]()
        for rows in checked() {
            let start = DispatchTime.now().uptimeNanoseconds
            let launch = prepare(rows: rows, weightType: mixers[0].hcNorm.weight.dtype)
            let same =
                (try? withError { error in
                    try mixers.prefix(6).enumerated().allSatisfy {
                        try agrees(
                            launch, $0.element, seed: UInt64(83_000 + rows * 64 + $0.offset * 4),
                            error)
                    }
                }) ?? false
            if same { passed[rows] = launch }
            let ms = (DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
            FileHandle.standardError.write(
                Data(
                    "[qwen4-hc-cohort] rows=\(rows) \(same ? "on" : "off, bits differ"), \(ms) ms\n"
                        .utf8))
        }
        guard !passed.isEmpty else { return }
        for mixer in mixers { mixer.cohort = Mixer(mixer, launches: passed) }
    }

    static func agrees(
        _ launch: Launches, _ mixer: Qwen4ExpGatedResidual, seed: UInt64, _ error: ErrorBox
    ) throws -> Bool {
        guard let own = Mixer(mixer, launches: [launch.rows: launch]),
            let injection = mixer.blockInjectWeight
        else { return false }
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        func sample(_ size: Int, _ offset: UInt64) -> MLXArray {
            MLXRandom.normal([1, launch.rows, size], key: MLXRandom.key(seed + offset))
                .asType(.bfloat16)
        }
        let hyper = sample(8192, 0)
        let branch = sample(2048, 1)
        let inject = (sigmoid(sample(4, 2)) * 2).asType(.bfloat16)
        guard let got = own.raw(launch, mixer, hyper, branch, inject) else { return false }
        var alone = [[MLXArray]](repeating: [], count: 3)
        for row in 0 ..< launch.rows {
            let r = row ..< row + 1
            guard let plan = mixer.fusedPlan(hyper[0..., r]),
                let one = Qwen4ExpHCFused.apply(
                    plan, hyper: hyper[0..., r], pending: (branch[0..., r], inject[0..., r]),
                    norm: mixer.hcNorm, down: mixer.inputMixWeightDown, injection: injection)
            else { return false }
            alone[0].append(one.0)
            alone[1].append(one.1)
            alone[2].append(one.2)
        }
        try error.check()
        for (rows, whole) in zip(alone, [got.0, got.1, got.2]) {
            let want = concatenated(rows, axis: 1)
            guard want.shape == whole.shape, want.dtype == .bfloat16, whole.dtype == .bfloat16
            else { return false }
            let same = arrayEqual(want.view(dtype: .uint16), whole.view(dtype: .uint16))
            try error.check()
            try checkedEval(same)
            guard same.item(Bool.self) else { return false }
        }
        return true
    }

    private static let projectKernel = MLXFast.metalKernel(
        name: "qwen4_hc_cohort_projection",
        inputNames: ["x", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"],
        outputNames: ["combined", "act"], source: projectionSource,
        header: qwen4HCActHeader + projectionHeader, ensureRowContiguous: true)

    private static let upKernel = MLXFast.metalKernel(
        name: "qwen4_hc_cohort_upmix",
        inputNames: ["combined", "w", "scales", "biases", "normed", "act"],
        outputNames: ["mixed", "injection"], source: upSource,
        header: upmixHeader + Qwen4ExpLaneSums.header, ensureRowContiguous: true)
}

private let projectionHeader = """

    using namespace metal;
    // N weight bytes a lane and block: 8 for the down rows (32 blocks), 4 for the
    // inject rows (64). R weight rows and W token rows a threadgroup of 8 SIMD groups.
    template <typename T, int W, int N, int R>
    inline void hc_cohort_project(
        const device T* x, const device uint* w, const device T* scales,
        const device T* biases, device T* combined, device T* act,
        threadgroup float* partial, uint row0, uint sg, uint lane) {
        constexpr int PASSES = 4;
        constexpr int PBLOCKS = 8192 / (32 * N) / PASSES;
        constexpr int STEP = PBLOCKS / 8;
        constexpr int OUTS = W * R;
        constexpr int OWN = (OUTS + 7) / 8;
        static_assert(STEP >= 1 && OUTS * PBLOCKS == W * 16, "HC cohort staging");
        static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                      "packed loads need only scalar alignment");
        float acc[OWN] = {};
        #pragma clang loop unroll(disable)
        for (int p = 0; p < PASSES; ++p) {
            if (p > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            uchar4 q[STEP][R][N / 4];
            float s[STEP][R], bias[STEP][R];
            _Pragma("clang loop unroll(full)")
            for (int u = 0; u < STEP; ++u) {
                const uint b = uint(p * PBLOCKS) + sg * uint(STEP) + uint(u);
                const uint col = (b * 32u + lane) * uint(N);
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < R; ++r) {
                    const uint pos = (row0 + uint(r)) * 8192u + col;
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < N / 4; ++j) q[u][r][j] = as_type<uchar4>(w[pos / 4u + uint(j)]);
                    s[u][r] = float(scales[pos / 64u]);
                    bias[u][r] = float(biases[pos / 64u]);
                }
            }
            _Pragma("clang loop unroll(full)")
            for (int u = 0; u < STEP; ++u) {
                const uint local_b = sg * uint(STEP) + uint(u);
                const uint col = ((uint(p * PBLOCKS) + local_b) * 32u + lane) * uint(N);
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < W; ++t) {
                    const device packed_ushort4* a =
                        (const device packed_ushort4*)(x + uint(t) * 8192u + col);
                    float4 xv[N / 4];
                    float sum = 0.0f;
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < N / 4; ++j) {
                        xv[j] = float4(as_type<vec<T, 4>>(ushort4(a[j])));
                        for (int k = 0; k < 4; ++k) sum += xv[j][k];
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < R; ++r) {
                        float dot = 0.0f;
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < N / 4; ++j) {
                            for (int k = 0; k < 4; ++k) dot += xv[j][k] * q[u][r][j][k];
                        }
                        partial[(uint(t * R + r) * uint(PBLOCKS) + local_b) * 32u + lane] =
                            s[u][r] * dot + sum * bias[u][r];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Blocks in increasing K order, as the one-request launch adds them.
            _Pragma("clang loop unroll(full)")
            for (int o = 0; o < OWN; ++o) {
                const uint out = uint(o * 8) + sg;
                if (out < uint(OUTS)) {
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < PBLOCKS; ++i) {
                        acc[o] += partial[(out * uint(PBLOCKS) + uint(i)) * 32u + lane];
                    }
                }
            }
        }
        _Pragma("clang loop unroll(full)")
        for (int o = 0; o < OWN; ++o) {
            const float reduced = simd_sum(acc[o]);
            const uint out = uint(o * 8) + sg;
            if (lane == 0u && out < uint(OUTS)) {
                const uint token = out / uint(R);
                const uint row = row0 + out % uint(R);
                const T value = T(reduced);
                combined[token * 260u + (N == 8 ? 0u : 256u) + row] = value;
                if (N == 8) act[token * 256u + row] = hca_activate(value);
            }
        }
    }
    """

private let projectionSource = """
    const uint tg = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    alignas(16) threadgroup float partial[ROWS * 16 * 32];
    if (tg < 4u) {
        hc_cohort_project<T, ROWS, 4, 1>(x, inject_w, inject_s, inject_b,
            combined, act, partial, tg, sg, lane);
    } else {
        hc_cohort_project<T, ROWS, 8, 2>(x, down_w, down_s, down_b,
            combined, act, partial, 2u * (tg - 4u), sg, lane);
    }
    \(KernelScratch.clear("partial"))
    """

private let upSource = """
    const uint tg = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (tg == 512u) {
        const uint l = sg * 32u + lane;
        if (l < uint(ROWS * 4)) {
            T raw = combined[(l / 4u) * 260u + 256u + (l % 4u)];
            T scaled = raw / T(4.0f);
            T gate = hcu_sigmoid(scaled);
            injection[l] = T(2.0f) * gate;
        }
        return;
    }
    static_assert(ROWS % CHUNK == 0 && CHUNK <= 4, "HC cohort up-mix chunks");
    const uint column = tg * 4u + sg;
    const uint lt = lane / 4u;
    const uint ls = lane % 4u;
    const bool mine = lane < uint(CHUNK * 4);
    uchar4 lo[4], hi[4];
    float scale[4], bias[4];
    _Pragma("clang loop unroll(full)")
    for (int s = 0; s < 4; ++s) {
        const uint row = column + uint(s) * 2048u;
        const uint2 words = uint2(*(const device packed_uint2*)(w + row * 64u + lane * 2u));
        lo[s] = as_type<uchar4>(words.x);
        hi[s] = as_type<uchar4>(words.y);
        scale[s] = float(scales[row * 4u + lane / 8u]);
        bias[s] = float(biases[row * 4u + lane / 8u]);
    }
    #pragma clang loop unroll(disable)
    for (int c = 0; c < ROWS; c += CHUNK) {
        const T stream_v = mine ? normed[(uint(c) + lt) * 8192u + column + ls * 2048u] : T(0);
        float v[16] = {};
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < CHUNK; ++t) {
            const device packed_ushort4* a =
                (const device packed_ushort4*)(act + uint(c + t) * 256u + lane * 8u);
            const vec<T, 4> a0 = as_type<vec<T, 4>>(ushort4(a[0]));
            const vec<T, 4> a1 = as_type<vec<T, 4>>(ushort4(a[1]));
            float xv[8];
            float sum = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 4; ++i) { sum += a0[i]; xv[i] = a0[i]; }
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 4; ++i) { sum += a1[i]; xv[4 + i] = a1[i]; }
            _Pragma("clang loop unroll(full)")
            for (int s = 0; s < 4; ++s) {
                float accum = 0.0f;
                for (int i = 0; i < 4; ++i) accum += xv[i] * lo[s][i];
                for (int i = 0; i < 4; ++i) accum += xv[4 + i] * hi[s][i];
                v[t * 4 + s] = scale[s] * accum + sum * bias[s];
            }
        }
        const T up = T(qwen4_lane_sum<16>(v, lane));
        const T gate = hcu_sigmoid(up);
        const T product = gate * stream_v;
        const T lifted = product + T(0);
        const float l1 = quad_broadcast(float(lifted), ushort(1));
        const float l2 = quad_broadcast(float(lifted), ushort(2));
        const float l3 = quad_broadcast(float(lifted), ushort(3));
        if (ls == 0u && mine) {
            T total = lifted;
            total = T(l1) + total;
            total = T(l2) + total;
            total = T(l3) + total;
            mixed[(uint(c) + lt) * 2048u + column] = total * T(0.25f);
        }
    }
    """
