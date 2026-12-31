// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Qwen4 QSA prompt blocks (head_dim 256, 9 to 1023 queries, `.causal`) take
// MLX's composed SDPA fallback: scale, GEMM, two `arange`s, `greater_equal`,
// `where`, precise softmax, GEMM. This runs the same ops with the four mask
// launches and the softmax in one launch: each row's scores are read with the
// fallback's mask value (the lowest finite score) in place, then MLX's
// `softmax_single_row` (float accumulation, the same threadgroup size) runs
// unchanged. The GEMMs are MLX's own calls on the same arrays.
// A load-time check compares it with `MLXFast.scaledDotProductAttention`;
// any mismatch or launch error keeps MLX's call.
// Kill: DARKBLOOM_QWEN4_QSA_MASKED_SOFTMAX=0.
//
// MLX is Copyright © 2023 Apple Inc. and licensed under the MIT License; the
// softmax body is mlx/backend/metal/kernels/softmax.h.

import Foundation
import MLX

public enum CBv2Qwen4CausalSoftmax {
    static let envFlag = "DARKBLOOM_QWEN4_QSA_MASKED_SOFTMAX"

    /// The switch, read once. A lab process may flip it between requests.
    nonisolated(unsafe) public static var enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// Strict parser for an explicit `DARKBLOOM_QWEN4_QSA_MASKED_SOFTMAX` opt-in
    /// (`1/true/on/yes/auto/race/force`); unset keeps the combined tree's
    /// dormant masked-softmax path out of the default load.
    static func parseMaskedSoftmaxExplicit(_ raw: String?) -> Bool {
        let r = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return ["1", "true", "on", "yes", "race", "auto", "force"].contains(r)
    }
    static let maskedSoftmaxExplicit = parseMaskedSoftmaxExplicit(
        Qwen4ExpEnvironment.snapshot[envFlag])

    /// Multiply all prompt query rows by `scale` once before the block loop
    /// instead of once per 128-row block. Off: with the strided gate it made the
    /// prompt pass 0.3 % slower on our box (`DARKBLOOM_QWEN4_PROMPT_Q_SCALE_ONCE=1`).
    public static let prescaleEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PROMPT_Q_SCALE_ONCE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "on", "yes"].contains(raw ?? "")
    }()

    private static let lock = NSLock()
    /// Set by `preCheck` when every probe matched MLX's call bit for bit.
    nonisolated(unsafe) private static var verified = false
    public static var isVerified: Bool { enabled && lock.withLock { verified } }
    nonisolated(unsafe) private static var fusedGatedVerified = false
    public static var isFusedGatedVerified: Bool {
        fusedGatedMode != "off" && lock.withLock { fusedGatedVerified }
    }
    /// Strict parser: off unless race/1/true/on/yes/auto or force.
    public static func parseFusedGatedMode(_ raw: String?) -> String {
        let r = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if r == "force" { return "force" }
        if ["1", "true", "on", "yes", "race", "auto"].contains(r) { return "race" }
        return "off"
    }
    /// `DARKBLOOM_QWEN4_QSA_FUSED_GATED=0|race|force` (default 0/off).
    static let fusedGatedMode = parseFusedGatedMode(
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_FUSED_GATED"])
    public static let fusedGatedEnabled = fusedGatedMode != "off"

    /// Whether the load-time check should run. `QSA_FUSED_GATED` runs its own
    /// precheck even with `QSA_MASKED_SOFTMAX=0`; the base masked-softmax check
    /// runs only when its key is explicitly set to an on word, preserving the
    /// combined tree's default behavior (no precheck when unset).
    static func shouldPrecheck(enabled: Bool, fusedGated: Bool, maskedExplicit: Bool) -> Bool {
        fusedGated || (enabled && maskedExplicit)
    }
    public static var precheckRequested: Bool {
        shouldPrecheck(
            enabled: enabled, fusedGated: fusedGatedEnabled, maskedExplicit: maskedSoftmaxExplicit)
    }
    private static let naxAvailable: Bool = {
        #if os(macOS) || os(iOS) || os(tvOS) || os(visionOS)
        return GPU.gemma4ExpertQMMDiagnostics().naxAvailable
        #else
        return false
        #endif
    }()

    public static let headDim = 256
    public static let maxKeys = 4096

    /// MLX's call for these arrays takes the composed fallback (see
    /// `ScaledDotProductAttention::use_fallback`): head_dim 256, more than 8
    /// and fewer than 1024 queries, no array mask, no sinks.
    static func covers(queries: MLXArray, keys: MLXArray, values: MLXArray) -> Bool {
        guard queries.ndim == 4, keys.ndim == 4, values.ndim == 4,
            queries.dtype == .bfloat16, keys.dtype == .bfloat16, values.dtype == .bfloat16,
            queries.dim(0) == 1, keys.dim(0) == 1, values.dim(0) == 1,
            queries.dim(3) == headDim, keys.dim(3) == headDim, values.dim(3) == headDim,
            keys.dim(1) == values.dim(1), keys.dim(2) == values.dim(2),
            keys.dim(1) > 0, queries.dim(1) % keys.dim(1) == 0
        else { return false }
        let qL = queries.dim(2)
        let kL = keys.dim(2)
        return qL > 8 && qL < 1024 && kL >= qL && kL <= maxKeys
    }

    /// `MLXFast.scaledDotProductAttention(queries:keys:values:scale:mask: .causal)`
    /// for a covered call; nil otherwise (the caller then makes that call).
    /// When `prescaled == true`, `queries` has already been multiplied by
    /// `MLXArray(scale, dtype: queries.dtype)` across the full chunk.
    public static func attend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        prescaled: Bool = false
    ) -> MLXArray? {
        guard enabled, lock.withLock({ verified }),
            covers(queries: queries, keys: keys, values: values)
        else { return nil }
        return composed(
            queries: queries, keys: keys, values: values, scale: scale, prescaled: prescaled)
    }

    public static func canAttendPrefillGated(
        queries: MLXArray, keys: MLXArray, values: MLXArray, gate: MLXArray,
        historyCount: Int, blockSize: Int
    ) -> Bool {
        guard fusedGatedMode != "off", lock.withLock({ fusedGatedVerified }),
            blockSize == 128, queries.ndim == 4, keys.ndim == 4, values.ndim == 4,
            gate.ndim == 4, queries.dtype == .bfloat16, keys.dtype == .bfloat16,
            values.dtype == .bfloat16, gate.dtype == .bfloat16, queries.dim(0) == 1,
            keys.dim(0) == 1, values.dim(0) == 1, gate.dim(0) == 1, queries.dim(1) == 16,
            keys.dim(1) == 2, values.dim(1) == 2, gate.dim(2) == 16,
            queries.dim(3) == headDim, keys.dim(3) == headDim, values.dim(3) == headDim,
            gate.dim(3) == headDim
        else { return false }
        let qL = queries.dim(2)
        let kL = historyCount + keys.dim(2)
        return qL > 0 && qL <= 512 && qL % blockSize == 0 && kL >= qL && kL <= 512
            && kL % blockSize == 0 && values.dim(2) == keys.dim(2) && gate.dim(1) == qL
    }

    public static func attendPrefillGated(
        queries: MLXArray, keys: MLXArray, values: MLXArray, gate: MLXArray, scale: Float,
        blockSize: Int
    ) -> MLXArray? {
        guard
            canAttendPrefillGated(
                queries: queries, keys: keys, values: values, gate: gate, historyCount: 0,
                blockSize: blockSize)
        else { return nil }
        return runFusedGated(
            queries: queries, keys: keys, values: values, gate: gate, scale: scale,
            blockSize: blockSize)
    }

    private static func runFusedGated(
        queries: MLXArray, keys: MLXArray, values: MLXArray, gate: MLXArray, scale: Float,
        blockSize: Int
    ) -> MLXArray? {
        let qL = queries.dim(2)
        return fusedGatedKernel(
            [contiguous(queries), contiguous(keys), contiguous(values), gate, MLXArray([scale])],
            template: [("T", DType.bfloat16), ("H", 16), ("REPEATS", 8), ("BLOCK", blockSize)],
            grid: (16 * 128, qL / 16, 1), threadGroup: (128, 1, 1),
            outputShapes: [[1, qL, 16 * headDim]], outputDTypes: [.bfloat16]
        ).first
    }

    /// The fallback's ops (mlx/fast.cpp) with the mask and softmax fused.
    static func composed(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        prescaled: Bool = false
    ) -> MLXArray {
        let heads = queries.dim(1)
        let kvHeads = keys.dim(1)
        let repeats = heads / kvHeads
        let qL = queries.dim(2)
        let kL = keys.dim(2)
        var q = prescaled ? queries : multiply(MLXArray(scale, dtype: queries.dtype), queries)
        var k = keys
        var v = values
        if repeats > 1 {
            q = q.reshaped(1, kvHeads, repeats, qL, headDim)
            k = k.expandedDimensions(axis: 2)
            v = v.expandedDimensions(axis: 2)
        }
        let scores = matmul(q, k.swappedAxes(-1, -2))
        let rows = scores.size / kL
        let simds = ((kL + 3) / 4 + 31) / 32
        let probabilities = kernel(
            [scores],
            template: [("T", DType.bfloat16), ("QL", qL), ("KL", kL)],
            grid: (rows * 32 * simds, 1, 1),
            threadGroup: (32 * simds, 1, 1),
            outputShapes: [scores.shape],
            outputDTypes: [.bfloat16])[0]
        var out = matmul(probabilities, v)
        if repeats > 1 {
            out = out.reshaped(1, heads, qL, headDim)
        }
        return out
    }

    /// Load-time check against MLX's own call on random blocks: whole and
    /// partial query blocks, key counts that are and are not multiples of 4
    /// and 128. Inside `withError`; any mismatch or error keeps MLX's call.
    @discardableResult
    public static func preCheck(heads: Int = 16, kvHeads: Int = 2) -> Bool {
        lock.withLock { verified = false }
        let checkBase = enabled && maskedSoftmaxExplicit
        guard precheckRequested, Device.defaultDevice().deviceType == .gpu,
            heads % kvHeads == 0
        else {
            return false
        }
        let shapes = [
            (128, 128), (128, 256), (128, 384), (128, 512), (77, 333), (9, 9), (128, 1025),
        ]
        let start = DispatchTime.now().uptimeNanoseconds
        var failed = 0
        let ok: Bool? =
            checkBase
            ? (try? withError { error -> Bool in
                for (index, (qL, kL)) in shapes.enumerated() {
                    for (trial, magnitude) in [Float(1), 6].enumerated() {
                        let key = MLXRandom.split(
                            key: MLXRandom.key(UInt64(0x51A5_0000 + index * 16 + trial)), into: 3)
                        let q =
                            (MLXRandom.normal([1, heads, qL, headDim], key: key[0]) * magnitude)
                            .asType(.bfloat16)
                        let k =
                            (MLXRandom.normal([1, kvHeads, kL, headDim], key: key[1]) * magnitude)
                            .asType(.bfloat16)
                        let v = MLXRandom.normal([1, kvHeads, kL, headDim], key: key[2])
                            .asType(.bfloat16)
                        guard covers(queries: q, keys: k, values: v) else { continue }
                        let scale = 1 / Float(headDim).squareRoot()
                        let want = MLXFast.scaledDotProductAttention(
                            queries: q, keys: k, values: v, scale: scale, mask: .causal)
                        let got = composed(queries: q, keys: k, values: v, scale: scale)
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
                return failed == 0
            })
            : nil
        let passed = checkBase && ok == true
        lock.withLock { verified = passed }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let fgNote = fusedGatedEnabled ? preCheckFusedGated(heads: heads, kvHeads: kvHeads) : ""
        let baseNote =
            !checkBase
            ? "off (set \(envFlag)=1 to check)"
            : (passed
                ? "\(shapes.count * 2) probes matched"
                : (ok == nil ? "launch error" : "\(failed) probes mismatched")
                    + ", MLX's call kept")
        FileHandle.standardError.write(
            Data(
                ("[qwen4-qsa-masked-softmax] load-time check: " + baseNote + fgNote
                    + String(format: ", %.0f ms\n", ms)).utf8))
        return passed
    }

    private static func preCheckFusedGated(heads: Int, kvHeads: Int) -> String {
        lock.withLock { fusedGatedVerified = false }
        guard naxAvailable, fusedGatedMode != "off", heads == 16, kvHeads == 2 else { return "" }
        let sc = 1 / Float(headDim).squareRoot()
        func ref(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, _ g: MLXArray) -> MLXArray {
            let qL = q.dim(2)
            let h = k.dim(2) - qL
            let outs = stride(from: 0, to: qL, by: 128).map { o in
                composed(
                    queries: q[0..., 0..., o ..< (o + 128), 0...],
                    keys: k[0..., 0..., 0 ..< (h + o + 128), 0...],
                    values: v[0..., 0..., 0 ..< (h + o + 128), 0...], scale: sc)
            }
            let att = outs.count == 1 ? outs[0] : concatenated(outs, axis: 2)
            return (att.transposed(0, 2, 1, 3) * sigmoid(g)).reshaped(1, qL, 16 * headDim)
        }
        let ok =
            (try? withError { e -> Bool in
                for (i, (qL, kL)) in [(512, 512), (256, 256), (128, 128), (128, 512)].enumerated() {
                    for (tr, m) in [Float(1), 6].enumerated() {
                        let ks = MLXRandom.split(
                            key: MLXRandom.key(UInt64(0x52A0_0000 + i * 16 + tr)), into: 4)
                        let q = (MLXRandom.normal([1, 16, qL, headDim], key: ks[0]) * m)
                            .asType(.bfloat16)
                        let k = (MLXRandom.normal([1, 2, kL, headDim], key: ks[1]) * m)
                            .asType(.bfloat16)
                        let v = MLXRandom.normal([1, 2, kL, headDim], key: ks[2]).asType(.bfloat16)
                        let g =
                            (MLXRandom.normal([1, qL, 16, 2 * headDim], key: ks[3]) * m)
                            .asType(.bfloat16).split(parts: 2, axis: -1)[1]
                        guard
                            let got = runFusedGated(
                                queries: q, keys: k, values: v, gate: g, scale: sc, blockSize: 128)
                        else { return false }
                        let want = ref(q, k, v, g)
                        try e.check()
                        let same =
                            got.shape == want.shape && got.dtype == want.dtype
                            ? all(got.view(dtype: .uint16) .== want.view(dtype: .uint16))
                            : MLXArray(false)
                        CBv2DeferredHostFill.resolveBeforeEvaluation()
                        try checkedEval(same)
                        guard same.item(Bool.self) else { return false }
                    }
                }
                return true
            }) ?? false
        guard ok else { return "; fused-gated=DIFFERENT" }
        if fusedGatedMode == "force" {
            lock.withLock { fusedGatedVerified = true }
            return "; fused-gated=forced"
        }
        if let settled = Qwen4ExpKernelTable.settled("qsa prompt gated attention") {
            lock.withLock { fusedGatedVerified = settled }
            return "; fused-gated=\(settled ? "on" : "off")(table)"
        }
        let res = try? withError { e -> (Bool, Double) in
            let probes = try (0 ..< 10).map { idx -> (MLXArray, MLXArray, MLXArray, MLXArray) in
                let ks = MLXRandom.split(key: MLXRandom.key(UInt64(0x52B0_0000 + idx)), into: 4)
                let q = MLXRandom.normal([1, 16, 512, headDim], key: ks[0]).asType(.bfloat16)
                let k = MLXRandom.normal([1, 2, 512, headDim], key: ks[1]).asType(.bfloat16)
                let v = MLXRandom.normal([1, 2, 512, headDim], key: ks[2]).asType(.bfloat16)
                let qg = MLXRandom.normal([1, 512, 16, 2 * headDim], key: ks[3]).asType(.bfloat16)
                try checkedEval(q, k, v, qg)
                return (q, k, v, qg.split(parts: 2, axis: -1)[1])
            }
            func run(_ alt: Bool) throws -> [MLXArray] {
                let o = probes.map {
                    alt
                        ? runFusedGated(
                            queries: $0.0, keys: $0.1, values: $0.2, gate: $0.3, scale: sc,
                            blockSize: 128)!
                        : ref($0.0, $0.1, $0.2, $0.3)
                }
                try e.check()
                return o
            }
            for _ in 0 ..< 2 {
                try checkedEval(try run(false))
                try checkedEval(try run(true))
            }
            var rn = [UInt64]()
            var an = [UInt64]()
            for p in 0 ..< 10 {
                for alt in ((p & 1) == 0 ? [false, true] : [true, false]) {
                    let t0 = Qwen4ExpKernelTrialClock.now()
                    try checkedEval(try run(alt))
                    let dt = Qwen4ExpKernelTrialClock.now() &- t0
                    if alt { an.append(dt) } else { rn.append(dt) }
                }
            }
            rn.sort()
            an.sort()
            let r = rn[5] > 0 ? Double(an[5]) / Double(rn[5]) : 1.0
            try e.check()
            return (r <= 0.985, r)
        }
        let won = res?.0 ?? false
        lock.withLock { fusedGatedVerified = won }
        return res.map {
            String(format: "; fused-gated=%@(10 cold, %.4f)", won ? "on" : "off", $0.1)
        } ?? "; fused-gated=off"
    }

    private static let fusedGatedKernel = MLXFast.metalKernel(
        name: "cbv2_qwen4_qsa_prefill_gated_nax",
        inputNames: ["q", "k", "v", "gate", "scale_buf"], outputNames: ["out"],
        source: """
            constexpr int D = 256, SK = 512, BM = 16;
            alignas(16) threadgroup T S[BM * SK];
            const int q_head = int(threadgroup_position_in_grid.x), q_row0 = int(threadgroup_position_in_grid.y) * BM;
            const int kv_head = q_head / REPEATS;
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const short2 sc = BaseNAXFrag::get_coord();
            const int q_total = int(q_shape[2]), k_total = int(k_shape[2]), history = k_total - q_total;
            const int kL = history + min(q_total, ((q_row0 / BLOCK) + 1) * BLOCK);
            const int simds_ref = ((kL + 3) / 4 + 31) / 32;
            const T scale_t = T(scale_buf[0]), masked_t = as_type<T>(ushort(0xFF7F));
            using frag_t = typename BaseNAXFrag::template dtype_frag_t<T>;
            const device T* qb = q + (size_t(q_head) * size_t(q_total) + q_row0) * D;
            const device T* kb = k + (size_t(kv_head) * size_t(k_total)) * D;
            const int r0 = int(sc.y), r1 = r0 + 8, qp0 = history + q_row0 + r0, qp1 = history + q_row0 + r1;
            _Pragma("clang loop unroll(disable)")
            for (int kc = int(sg) * 32; kc < kL; kc += 128) {
              typename BaseNAXFrag::template dtype_frag_t<float> d0(0.0f), d1(0.0f);
              const device T* kp = kb + size_t(kc + r0) * D + sc.x;
              _Pragma("clang loop unroll(disable)")
              for (int kk = 0; kk < D; kk += 16) {
                frag_t a, b0, b1;
                const vec<T, 4> u0 = *(const device vec<T, 4>*)(qb + r0 * D + kk + sc.x), u1 = *(const device vec<T, 4>*)(qb + r1 * D + kk + sc.x);
                const vec<T, 4> v0 = *(const device vec<T, 4>*)(kp + kk), v1 = *(const device vec<T, 4>*)(kp + 8 * D + kk);
                const vec<T, 4> v2 = *(const device vec<T, 4>*)(kp + 16 * D + kk), v3 = *(const device vec<T, 4>*)(kp + 24 * D + kk);
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; c++) { a[c] = scale_t * u0[c]; a[4 + c] = scale_t * u1[c]; b0[c] = v0[c]; b0[4 + c] = v1[c]; b1[c] = v2[c]; b1[4 + c] = v3[c]; }
                BaseNAXFrag::mma(d0, d1, a, metal::bool_constant<false>{}, b0, b1, metal::bool_constant<true>{});
              }
              _Pragma("clang loop unroll(full)")
              for (short j = 0; j < 2; j++) {
                const int col0 = kc + j * 16 + int(sc.x);
                const thread auto& f = (j == 0) ? d0 : d1;
                vec<T, 4> o0, o1;
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; c++) { o0[c] = (qp0 >= col0 + c) ? static_cast<T>(f[c]) : masked_t; o1[c] = (qp1 >= col0 + c) ? static_cast<T>(f[4 + c]) : masked_t; }
                *(threadgroup vec<T, 4>*)(S + r0 * SK + col0) = o0;
                *(threadgroup vec<T, 4>*)(S + r1 * SK + col0) = o1;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(disable)")
            for (int rr = 0; rr < 4; rr++) {
              threadgroup T* sr = S + (int(sg) * 4 + rr) * SK;
              float maxval = Limits<float>::finite_min;
              for (int s = 0; s < simds_ref; s++) {
                const int j0 = (s * 32 + int(lane)) * 4;
                if (j0 < kL) {
                  const vec<T, 4> sv = *(const threadgroup vec<T, 4>*)(sr + j0);
                  float mx = Limits<float>::finite_min;
                  _Pragma("clang loop unroll(full)") for (short i = 0; i < 4; i++) { float x = float(sv[i]); mx = (mx < x) ? x : mx; }
                  mx = simd_max(mx); maxval = (maxval < mx) ? mx : maxval;
                }
              }
              float norm_lanes = 0.0f;
              for (int s = 0; s < simds_ref; s++) {
                const int j0 = (s * 32 + int(lane)) * 4; float sm = 0.0f;
                if (j0 < kL) {
                  const vec<T, 4> sv = *(const threadgroup vec<T, 4>*)(sr + j0);
                  _Pragma("clang loop unroll(full)") for (short i = 0; i < 4; i++) sm += fast::exp(float(sv[i]) - maxval);
                }
                sm = simd_sum(sm); if (int(lane) == s) norm_lanes = sm;
              }
              const float inv_norm = 1.0f / simd_sum(norm_lanes);
              for (int s = 0; s < simds_ref; s++) {
                const int j0 = (s * 32 + int(lane)) * 4;
                if (j0 < kL) {
                  const vec<T, 4> sv = *(const threadgroup vec<T, 4>*)(sr + j0); vec<T, 4> pv;
                  _Pragma("clang loop unroll(full)") for (short i = 0; i < 4; i++) pv[i] = static_cast<T>(fast::exp(float(sv[i]) - maxval) * inv_norm);
                  *(threadgroup vec<T, 4>*)(sr + j0) = pv;
                }
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int col0 = int(sg) * 64;
            NAXTile<float, 1, 4> Dt; Dt.clear();
            const device T* vb = v + (size_t(kv_head) * size_t(k_total)) * D + col0;
            _Pragma("clang loop unroll(disable)")
            for (int kk = 0; kk < kL; kk += 16) {
              frag_t a;
              const vec<T, 4> p0 = *(const threadgroup vec<T, 4>*)(S + r0 * SK + kk + sc.x), p1 = *(const threadgroup vec<T, 4>*)(S + r1 * SK + kk + sc.x);
              _Pragma("clang loop unroll(full)") for (short c = 0; c < 4; c++) { a[c] = p0[c]; a[4 + c] = p1[c]; }
              NAXTile<T, 1, 4> Bt; Bt.load(vb + size_t(kk) * D, D);
              BaseNAXFrag::mma(Dt.frag_at(0, 0), Dt.frag_at(0, 1), a, metal::bool_constant<false>{}, Bt.frag_at(0, 0), Bt.frag_at(0, 1), metal::bool_constant<false>{});
              BaseNAXFrag::mma(Dt.frag_at(0, 2), Dt.frag_at(0, 3), a, metal::bool_constant<false>{}, Bt.frag_at(0, 2), Bt.frag_at(0, 3), metal::bool_constant<false>{});
            }
            const int rr0 = q_row0 + r0, rr1 = q_row0 + r1;
            const int64_t gs1 = gate_strides[1], gs2 = gate_strides[2], gs3 = gate_strides[3];
            const device T* gb = gate + int64_t(q_head) * gs2 + int64_t(col0 + sc.x) * gs3;
            const bool gvec = (gs3 == 1 && ((gs1 | gs2) & 3) == 0 && ((reinterpret_cast<ulong>(gb) & 7ul) == 0));
            device T* ob = out + size_t(q_head) * D + col0 + sc.x;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 4; j++) {
              const thread auto& f = Dt.frag_at(0, j);
              vec<T, 4> gv0, gv1, y0, y1;
              if (gvec) {
                gv0 = *(const device vec<T, 4>*)(gb + int64_t(rr0) * gs1 + j * 16);
                gv1 = *(const device vec<T, 4>*)(gb + int64_t(rr1) * gs1 + j * 16);
              } else {
                _Pragma("clang loop unroll(full)")
                for (short c = 0; c < 4; c++) {
                  gv0[c] = gb[int64_t(rr0) * gs1 + int64_t(j * 16 + c) * gs3];
                  gv1[c] = gb[int64_t(rr1) * gs1 + int64_t(j * 16 + c) * gs3];
                }
              }
              _Pragma("clang loop unroll(full)")
              for (short c = 0; c < 4; c++) {
                T g0 = gv0[c], g1 = gv1[c];
                auto e0 = 1 / (1 + metal::precise::exp(metal::abs(g0))); y0[c] = static_cast<T>(f[c]) * ((g0 < 0) ? e0 : 1 - e0);
                auto e1 = 1 / (1 + metal::precise::exp(metal::abs(g1))); y1[c] = static_cast<T>(f[4 + c]) * ((g1 < 0) ? e1 : 1 - e1);
              }
              *(device vec<T, 4>*)(ob + size_t(rr0) * (H * D) + j * 16) = y0;
              *(device vec<T, 4>*)(ob + size_t(rr1) * (H * D) + j * 16) = y1;
            }
            \(KernelScratch.clear("S"))
            """,
        header: MiMoV26NAXMetalSources.mlxHeader
            + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
        ensureRowContiguous: false)

    // `softmax_single_row<T, float, 4>` with each score read through the
    // causal mask: key j of query row r (r = gid % QL) is visible when
    // r + KL - QL >= j, else it reads the fallback's `finfo(T).min`.
    private static let kernel = MLXFast.metalKernel(
        name: "cbv2_qwen4_causal_softmax_precise",
        inputNames: ["inp"],
        outputNames: ["out"],
        source: """
            constexpr int N_READS = 4;
            constexpr int SIMD_SIZE = 32;
            const int axis_size = KL;
            const uint gid = threadgroup_position_in_grid.x;
            const int lid = int(thread_position_in_threadgroup.x);
            const uint simd_lane_id = thread_index_in_simdgroup;
            const uint simd_group_id = simdgroup_index_in_threadgroup;
            const int q_pos = int(gid % uint(QL)) + (KL - QL);
            const T masked = as_type<T>(ushort(0xFF7F));

            alignas(16) threadgroup float local_max[SIMD_SIZE];
            alignas(16) threadgroup float local_normalizer[SIMD_SIZE];

            float ld[N_READS];

            const device T* in = inp + gid * size_t(axis_size) + lid * N_READS;
            if (lid * N_READS + N_READS <= axis_size) {
              for (int i = 0; i < N_READS; i++) {
                const int j = lid * N_READS + i;
                ld[i] = float(q_pos >= j ? in[i] : masked);
              }
            } else {
              for (int i = 0; i < N_READS; i++) {
                const int j = lid * N_READS + i;
                ld[i] = (j < axis_size) ? float(q_pos >= j ? in[i] : masked)
                                        : Limits<float>::min;
              }
            }
            if (simd_group_id == 0) {
              local_max[simd_lane_id] = Limits<float>::min;
              local_normalizer[simd_lane_id] = 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float maxval = Limits<float>::finite_min;
            for (int i = 0; i < N_READS; i++) {
              maxval = (maxval < ld[i]) ? ld[i] : maxval;
            }
            maxval = simd_max(maxval);
            if (simd_lane_id == 0) {
              local_max[simd_group_id] = maxval;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_group_id == 0) {
              maxval = simd_max(local_max[simd_lane_id]);
              if (simd_lane_id == 0) {
                local_max[0] = maxval;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            maxval = local_max[0];

            float normalizer = 0;
            for (int i = 0; i < N_READS; i++) {
              float exp_x = fast::exp(ld[i] - maxval);
              ld[i] = exp_x;
              normalizer += exp_x;
            }
            normalizer = simd_sum(normalizer);
            if (simd_lane_id == 0) {
              local_normalizer[simd_group_id] = normalizer;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_group_id == 0) {
              normalizer = simd_sum(local_normalizer[simd_lane_id]);
              if (simd_lane_id == 0) {
                local_normalizer[0] = normalizer;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            normalizer = 1 / local_normalizer[0];

            device T* o = out + gid * size_t(axis_size) + lid * N_READS;
            if (lid * N_READS + N_READS <= axis_size) {
              for (int i = 0; i < N_READS; i++) {
                o[i] = T(ld[i] * normalizer);
              }
            } else {
              for (int i = 0; i < N_READS; i++) {
                if ((lid * N_READS + i) < axis_size) {
                  o[i] = T(ld[i] * normalizer);
                }
              }
            }
            \(KernelScratch.clear("local_max local_normalizer"))
            """,
        ensureRowContiguous: true)
}
