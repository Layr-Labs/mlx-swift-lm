// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon
import os

/// Opt-in sliding-window variant of the Qwen4 GDN prompt-window prework:
/// `DARKBLOOM_QWEN4_GDN_PREWORK_SLIDING=1`.
///
/// The parent kernel launches one simdgroup per (row, head), reloads the four
/// conv taps and weights for every row and writes four channels per lane. This
/// kernel gives one thread the same four channels for eight consecutive rows,
/// caches its weights in registers, keeps the three previous input rows as the
/// conv window, and vector-loads and vector-stores four channels (with a
/// scalar fallback where the last stride is not one). Conv accumulation, SiLU,
/// L2 norm, q scale and every rounding are the parent's, so the outputs are
/// bit-identical. The first call per head geometry probes both kernels on a
/// fixed 17-row strided window and falls back to the parent on any mismatch.
///
/// Exact-`1` opt-in, default off. With the switch off,
/// `Qwen4ExpGDNPrefillPrework.apply` launches its parent kernel unchanged.
/// Kill: `DARKBLOOM_QWEN4_GDN_PREWORK_SLIDING=0` (or unset).
enum Qwen4ExpGDNPrefillPreworkSliding {
    static let envFlag = "DARKBLOOM_QWEN4_GDN_PREWORK_SLIDING"
    static let blockTokens = 8
    static let probeTokens = 17

    static func isEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[envFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
        return raw == "1"
    }

    static let enabledByEnvironment = isEnabled()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var decided: [Geometry: Bool] = [:]
    private static let logger = Logger(subsystem: "darkbloom", category: "Qwen4GDNPreworkSliding")

    private static let calls = OSAllocatedUnfairLock(initialState: 0)
    static func resetInvocationCount() { calls.withLock { $0 = 0 } }
    static func invocationCount() -> Int { calls.withLock { $0 } }
    static func recordInvocation() { calls.withLock { $0 += 1 } }

    struct Geometry: Hashable, Sendable {
        let keyHeads: Int
        let valueHeads: Int
        let keyDim: Int
        let valueDim: Int
    }

    /// Whether this geometry takes the sliding kernel. Probes once per
    /// geometry: a fixed 17-row strided window through both kernels, bit for
    /// bit; a mismatch keeps the parent kernel and logs one line.
    static func selected(
        keyHeads: Int, valueHeads: Int, keyDim: Int, valueDim: Int
    ) -> Bool {
        let geometry = Geometry(
            keyHeads: keyHeads, valueHeads: valueHeads, keyDim: keyDim, valueDim: valueDim)
        if let known = lock.withLock({ decided[geometry] }) { return known }
        let chosen = probe(geometry)
        lock.withLock { decided[geometry] = chosen }
        let mode = chosen ? "sliding" : "fallback: parent kernel (probe mismatch)"
        logger.notice(
            "qwen4_gdn_prework_sliding hk=\(keyHeads, privacy: .public) hv=\(valueHeads, privacy: .public) \(mode, privacy: .public)"
        )
        return chosen
    }

    private static func probe(_ geometry: Geometry) -> Bool {
        guard geometry.keyDim == 128, geometry.valueDim == 128,
            geometry.keyHeads > 0, geometry.valueHeads > 0
        else { return false }
        let channels =
            2 * geometry.keyHeads * geometry.keyDim + geometry.valueHeads * geometry.valueDim
        let steps = probeTokens
        let keys = MLXRandom.split(key: MLXRandom.key(0x4750_5245), into: 3)
        let state = (MLXRandom.normal([1, 3, channels], key: keys[0]) * 0.3)
            .asType(.bfloat16)
        let fused = (MLXRandom.normal([1, steps, channels + 64], key: keys[1]) * 0.5)
            .asType(.bfloat16)
        let qkv = fused[0..., 0..., 0 ..< channels]
        let weight = (MLXRandom.normal([channels, 4, 1], key: keys[2]) * 0.5)
            .asType(.bfloat16)
        let scale = MLXArray(pow(Float(geometry.keyDim), -0.5)).asType(.bfloat16).reshaped([1])
        let parent = Qwen4ExpGDNPrefillPrework.legacyLaunch(
            convState: state, qkv: qkv, weight: weight, scale: scale,
            keyHeads: geometry.keyHeads, valueHeads: geometry.valueHeads,
            keyDim: geometry.keyDim, valueDim: geometry.valueDim)
        let sliding = launch(
            convState: state, qkv: qkv, weight: weight, scale: scale,
            keyHeads: geometry.keyHeads, valueHeads: geometry.valueHeads,
            keyDim: geometry.keyDim, valueDim: geometry.valueDim)
        eval(parent[0], parent[1], parent[2], sliding[0], sliding[1], sliding[2])
        return (0 ..< 3).allSatisfy { bitsEqual(parent[$0], sliding[$0]) }
    }

    private static func bitsEqual(_ x: MLXArray, _ y: MLXArray) -> Bool {
        guard x.shape == y.shape, x.dtype == y.dtype else { return false }
        let bits: DType = (x.dtype == .bfloat16 || x.dtype == .float16) ? .uint16 : .uint32
        return all(x.view(dtype: bits) .== y.view(dtype: bits)).item(Bool.self)
    }

    static func launch(
        convState: MLXArray, qkv: MLXArray, weight: MLXArray, scale: MLXArray,
        keyHeads: Int, valueHeads: Int, keyDim: Int, valueDim: Int
    ) -> [MLXArray] {
        let steps = qkv.dim(1)
        let blocks = max((steps + blockTokens - 1) / blockTokens, 1)
        return kernel(
            [convState, qkv, weight, scale],
            template: [("T", qkv.dtype), ("HK", keyHeads), ("HV", valueHeads)],
            grid: (32, blocks, 2 * keyHeads + valueHeads), threadGroup: (32, 1, 1),
            outputShapes: [
                [1, steps, keyHeads, keyDim], [1, steps, keyHeads, keyDim],
                [1, steps, valueHeads, valueDim],
            ],
            outputDTypes: [qkv.dtype, qkv.dtype, qkv.dtype])
    }

    private static let header = """
        // MLX's `Sigmoid` functor exactly (`metal::precise::exp`).
        struct Qwen4PreworkSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        """

    private static let source = """
        constexpr int D = 128;
        constexpr int KEPT = 3;
        const uint lane = thread_index_in_simdgroup;
        const int block = int(threadgroup_position_in_grid.y);
        const int t0 = block * 8;
        const uint head = threadgroup_position_in_grid.z;
        const uint S = uint(xin_shape[1]);
        if (head >= uint(2 * HK + HV)) { return; }
        const uint c0 = head * D + lane * 4;
        const bool stVec = st_strides[2] == 1 && (st_strides[1] % 4) == 0;
        const bool inVec = xin_strides[2] == 1 && (xin_strides[1] % 4) == 0;
        float wf[4][4];
        for (int k = 0; k < 4; ++k) {
            const uint c = c0 + uint(k);
            for (int j = 0; j < KEPT + 1; ++j) {
                wf[k][j] = static_cast<float>(w[c * w_strides[0] + j * w_strides[1]]);
            }
        }
        T hist[3][4];
        for (int j = 0; j < 3; ++j) {
            const int r = t0 - 3 + j;
            if (r < 0) {
                const int sr = r + 3;
                if (stVec) {
                    const vec<T, 4> v = *(const device vec<T, 4>*)(st + sr * st_strides[1] + c0);
                    hist[j][0] = v[0]; hist[j][1] = v[1]; hist[j][2] = v[2]; hist[j][3] = v[3];
                } else {
                    for (int k = 0; k < 4; ++k) {
                        const uint c = c0 + uint(k);
                        hist[j][k] = st[sr * st_strides[1] + c * st_strides[2]];
                    }
                }
            } else if (r < int(S)) {
                if (inVec) {
                    const vec<T, 4> v =
                        *(const device vec<T, 4>*)(xin + (size_t)r * xin_strides[1] + c0);
                    hist[j][0] = v[0]; hist[j][1] = v[1]; hist[j][2] = v[2]; hist[j][3] = v[3];
                } else {
                    for (int k = 0; k < 4; ++k) {
                        const uint c = c0 + uint(k);
                        hist[j][k] = xin[(size_t)r * xin_strides[1] + c * xin_strides[2]];
                    }
                }
            } else {
                for (int k = 0; k < 4; ++k) hist[j][k] = static_cast<T>(0);
            }
        }
        for (int dt = 0; dt < 8; ++dt) {
            const int t = t0 + dt;
            if (t >= int(S)) { break; }
            T x[4];
            {
                T cur[4];
                if (inVec) {
                    const vec<T, 4> v =
                        *(const device vec<T, 4>*)(xin + (size_t)t * xin_strides[1] + c0);
                    cur[0] = v[0]; cur[1] = v[1]; cur[2] = v[2]; cur[3] = v[3];
                } else {
                    for (int k = 0; k < 4; ++k) {
                        const uint c = c0 + uint(k);
                        cur[k] = xin[(size_t)t * xin_strides[1] + c * xin_strides[2]];
                    }
                }
                for (int k = 0; k < 4; ++k) {
                    float acc = 0.0f;
                    acc += static_cast<float>(hist[0][k]) * wf[k][0];
                    acc += static_cast<float>(hist[1][k]) * wf[k][1];
                    acc += static_cast<float>(hist[2][k]) * wf[k][2];
                    acc += static_cast<float>(cur[k]) * wf[k][3];
                    const T conv = static_cast<T>(acc);
                    const T sig = Qwen4PreworkSigmoid()(conv);
                    x[k] = conv * sig;
                }
                for (int k = 0; k < 4; ++k) {
                    hist[0][k] = hist[1][k];
                    hist[1][k] = hist[2][k];
                    hist[2][k] = cur[k];
                }
            }
            const size_t row = size_t(t);
            if (head >= uint(2 * HK)) {
                device T* dst = vn + (row * HV + (head - 2 * HK)) * D + lane * 4;
                *(device vec<T, 4>*)dst = vec<T, 4>{x[0], x[1], x[2], x[3]};
                continue;
            }
            T total = static_cast<T>(0);
            for (int k = 0; k < 4; ++k) {
                const T squared = x[k] * x[k];
                total = squared + total;
            }
            total = static_cast<T>(simd_sum(static_cast<float>(total)));
            total = static_cast<T>(0) + total;
            const T shifted = total + static_cast<T>(1e-6f);
            const T inv = static_cast<T>(metal::precise::rsqrt(static_cast<float>(shifted)));
            const bool is_q = head < uint(HK);
            const T scale = qs[0];
            device T* dst =
                (is_q ? qn : kn) + (row * HK + (is_q ? head : head - HK)) * D + lane * 4;
            T out[4];
            for (int k = 0; k < 4; ++k) {
                T y = x[k] * inv;
                if (is_q) { y = y * scale; }
                out[k] = y;
            }
            *(device vec<T, 4>*)dst = vec<T, 4>{out[0], out[1], out[2], out[3]};
        }
        """

    private static let kernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_gdn_prework_sliding",
        inputNames: ["st", "xin", "w", "qs"],
        outputNames: ["qn", "kn", "vn"],
        source: source,
        header: header,
        ensureRowContiguous: false)
}
