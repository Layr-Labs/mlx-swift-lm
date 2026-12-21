// Copyright © 2026 Eigen Labs.
//
// Fused PLE post-projection mixer (`normKey` + `normQuery` + dot + gate +
// `normConv`) in ONE launch for both decode/verify windows and prefill chunks.
//
// Each `(token, stream)` slice is an independent `hiddenSize`-wide row (`2048`
// for A3B, `TG = 512`, `NS = 16` SIMD groups, `N_READS = 4` consecutive values
// per thread):
//   1. `normKey(rawKeys)` and `normQuery(hidden)` run in registers with
//      `Qwen4ExpRMSNormKernel.simdGroupsKernel`'s exact FP32 sum-of-squares and
//      two-stage `simd_sum`, sharing a single threadgroup barrier;
//   2. `prod = kn * qn` in BF16, reduced with MLX's `row_reduce` BF16 sum order
//      (`N_READS = 4` per thread, BF16 `simd_sum`, threadgroup partials, BF16
//      `simd_sum` + `+0` fold);
//   3. `gate = sigmoid(sign(g) * sqrt(max(|g|, floor)))`, `g = dot / divisor`,
//      using MLX's exact `Divide`, `Abs`, `Maximum`, `Sqrt`, `Sign`, `Sigmoid`,
//      and `Multiply` functors in BF16;
//   4. `gated = gate * values` written to `out_gated` while accumulating
//      `normConv(gated)`'s FP32 sum of squares in registers, writing
//      `out_normed` after one barrier.
//
// Eliminates 5 kernel launches per PLE call and all intermediate `keys`,
// `queries`, `keys * queries`, `dot` DRAM reads/writes (~400 MB saved on a 4K
// prompt). Enabled only after `preCheck` matches the reference graph bit for
// bit at load time across `< 32` and `>= 32` row counts.
// Kill switch: `DARKBLOOM_QWEN4_PLE_FUSED_MIX=0`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpPLEMixKernel {
    static let envFlag = "DARKBLOOM_QWEN4_PLE_FUSED_MIX"

    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private struct GeometryKey: Hashable {
        let hiddenSize: Int
        let hcCount: Int
        let weightDType: DType
        let epsBits: UInt32
    }

    private struct LaunchKey: Hashable {
        let hiddenSize: Int
        let hcCount: Int
        let weightDType: DType
        let batch: Int
        let tokens: Int
    }

    private struct Constants {
        let eps: MLXArray
        let divisor: MLXArray
        let floor: MLXArray
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [GeometryKey: Bool] = [:]
    nonisolated(unsafe) private static var constantsCache: [GeometryKey: Constants] = [:]
    nonisolated(unsafe) private static var launchCache:
        [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static func constants(for key: GeometryKey, eps: Float) -> Constants {
        lock.withLock {
            if let cached = constantsCache[key] { return cached }
            let epsArr = MLXArray([eps])
            let divArr = MLXArray([Float32(sqrt(Float(key.hiddenSize)))]).asType(.bfloat16)
            let flrArr = MLXArray([Float(1e-6)]).asType(.bfloat16)
            eval(epsArr, divArr, flrArr)
            let made = Constants(eps: epsArr, divisor: divArr, floor: flrArr)
            constantsCache[key] = made
            return made
        }
    }

    static func covers(
        hidden: MLXArray, rawKeys: MLXArray, values: MLXArray,
        normKey: Qwen4ExpRMSNorm, normQuery: Qwen4ExpRMSNorm, normConv: Qwen4ExpRMSNorm,
        hcCount: Int, hiddenSize: Int
    ) -> Bool {
        let width = hcCount * hiddenSize
        guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu,
            hcCount == 4, hiddenSize == 2_048,
            hidden.ndim == 3, rawKeys.shape == hidden.shape,
            hidden.dim(2) == width,
            values.ndim == 3, values.dim(0) == hidden.dim(0),
            values.dim(1) == hidden.dim(1), values.dim(2) == hiddenSize,
            hidden.dtype == .bfloat16, rawKeys.dtype == .bfloat16, values.dtype == .bfloat16,
            normKey.groupSize == hiddenSize, normQuery.groupSize == hiddenSize,
            normConv.groupSize == hiddenSize,
            normKey.weight.shape == [width], normQuery.weight.shape == [width],
            normConv.weight.shape == [width],
            normKey.weight.dtype == normQuery.weight.dtype,
            normKey.weight.dtype == normConv.weight.dtype,
            [.bfloat16, .float32].contains(normKey.weight.dtype),
            normKey.eps == normQuery.eps, normKey.eps == normConv.eps
        else { return false }
        let totalRows = hidden.dim(0) * hidden.dim(1) * hcCount
        return totalRows >= 1 && totalRows <= 65_535
    }

    static func apply(
        hidden: MLXArray, rawKeys: MLXArray, values: MLXArray,
        normKey: Qwen4ExpRMSNorm, normQuery: Qwen4ExpRMSNorm, normConv: Qwen4ExpRMSNorm,
        hcCount: Int, hiddenSize: Int
    ) -> (gated: MLXArray, normed: MLXArray)? {
        guard covers(
            hidden: hidden, rawKeys: rawKeys, values: values,
            normKey: normKey, normQuery: normQuery, normConv: normConv,
            hcCount: hcCount, hiddenSize: hiddenSize),
            Qwen4ExpDecodeProfile.dumpDirectory == nil
        else { return nil }
        let gKey = GeometryKey(
            hiddenSize: hiddenSize, hcCount: hcCount, weightDType: normKey.weight.dtype,
            epsBits: normKey.eps.bitPattern)
        guard lock.withLock({ verdicts[gKey] == true }) else { return nil }
        return launchUnchecked(
            hidden: hidden, rawKeys: rawKeys, values: values,
            normKey: normKey, normQuery: normQuery, normConv: normConv,
            hcCount: hcCount, hiddenSize: hiddenSize, gKey: gKey)
    }

    private static func launchUnchecked(
        hidden: MLXArray, rawKeys: MLXArray, values: MLXArray,
        normKey: Qwen4ExpRMSNorm, normQuery: Qwen4ExpRMSNorm, normConv: Qwen4ExpRMSNorm,
        hcCount: Int, hiddenSize: Int, gKey: GeometryKey
    ) -> (gated: MLXArray, normed: MLXArray) {
        let batch = hidden.dim(0)
        let tokens = hidden.dim(1)
        let width = hcCount * hiddenSize
        let totalRows = batch * tokens * hcCount
        let consts = constants(for: gKey, eps: normKey.eps)
        let lKey = LaunchKey(
            hiddenSize: hiddenSize, hcCount: hcCount, weightDType: normKey.weight.dtype,
            batch: batch, tokens: tokens)
        let launch: MLXFast.MLXFastKernel.Launch
        if let cached = lock.withLock({ launchCache[lKey] }) {
            launch = cached
        } else {
            let built = kernel.prepare(
                template: [
                    ("T", DType.bfloat16),
                    ("WT", normKey.weight.dtype),
                    ("D", hiddenSize),
                    ("HC", hcCount),
                    ("TG", 512),
                ],
                grid: (512, 1, totalRows),
                threadGroup: (512, 1, 1),
                outputShapes: [[batch, tokens, width], [batch, tokens, width]],
                outputDTypes: [.bfloat16, .bfloat16])
            lock.withLock {
                if launchCache.count < 128 {
                    launchCache[lKey] = built
                }
            }
            launch = built
        }
        let outputs = launch([
            hidden, rawKeys, values,
            normKey.weight, normQuery.weight, normConv.weight,
            consts.eps, consts.divisor, consts.floor,
        ])
        return (outputs[0], outputs[1])
    }

    @discardableResult
    static func preCheck(
        normKey: Qwen4ExpRMSNorm, normQuery: Qwen4ExpRMSNorm, normConv: Qwen4ExpRMSNorm,
        hcCount: Int, hiddenSize: Int
    ) -> Bool {
        let width = hcCount * hiddenSize
        let probeZero = MLXArray.zeros([1, 1, width], dtype: .bfloat16)
        let probeValZero = MLXArray.zeros([1, 1, hiddenSize], dtype: .bfloat16)
        guard covers(
            hidden: probeZero, rawKeys: probeZero, values: probeValZero,
            normKey: normKey, normQuery: normQuery, normConv: normConv,
            hcCount: hcCount, hiddenSize: hiddenSize)
        else { return false }
        let gKey = GeometryKey(
            hiddenSize: hiddenSize, hcCount: hcCount, weightDType: normKey.weight.dtype,
            epsBits: normKey.eps.bitPattern)
        if let cached = lock.withLock({ verdicts[gKey] }) { return cached }
        var ok = true
        // Test decode/verify widths (< 32 rows) and prefill width (>= 32 rows, 33*4 = 132 rows).
        let widthsAndScales: [(Int, Float)] = [(1, 0.7), (2, 0.001), (4, 12.0), (33, 1.5)]
        for (idx, (w, scale)) in widthsAndScales.enumerated() where ok {
            let h = (MLXRandom.normal(
                [1, w, width], key: MLXRandom.key(UInt64(0x504C_4530 + idx * 3))) * scale)
                .asType(.bfloat16)
            let rk = (MLXRandom.normal(
                [1, w, width], key: MLXRandom.key(UInt64(0x504C_4531 + idx * 3))) * scale)
                .asType(.bfloat16)
            let val = (MLXRandom.normal(
                [1, w, hiddenSize], key: MLXRandom.key(UInt64(0x504C_4532 + idx * 3))) * scale)
                .asType(.bfloat16)
            let keys = normKey(rk).reshaped(1, w, hcCount, hiddenSize)
            let queries = normQuery(h).reshaped(1, w, hcCount, hiddenSize)
            var gate = (keys * queries).sum(axis: -1, keepDims: true)
            gate = gate / sqrt(Float(hiddenSize))
            let floor = MLXArray(Float(1e-6)).asType(gate.dtype)
            gate = MLX.sign(gate) * sqrt(MLX.maximum(MLX.abs(gate), floor))
            let refGated = (sigmoid(gate) * val.expandedDimensions(axis: -2)).reshaped(1, w, width)
            let refNormed = normConv(refGated)
            let cand = launchUnchecked(
                hidden: h, rawKeys: rk, values: val,
                normKey: normKey, normQuery: normQuery, normConv: normConv,
                hcCount: hcCount, hiddenSize: hiddenSize, gKey: gKey)
            eval(refGated, refNormed, cand.gated, cand.normed)
            let sameGated = all(refGated.view(dtype: .uint16) .== cand.gated.view(dtype: .uint16))
                .item(Bool.self)
            let sameNormed = all(
                refNormed.view(dtype: .uint16) .== cand.normed.view(dtype: .uint16)
            ).item(Bool.self)
            if !sameGated || !sameNormed {
                ok = false
            }
        }
        lock.withLock { verdicts[gKey] = ok }
        FileHandle.standardError.write(
            Data(
                "[qwen4-ple-mix] load-time self-check: \(ok ? "ok" : "mismatched (off)")\n".utf8))
        return ok
    }

    private static let header = """
        struct Qwen4PLEMixSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        struct Qwen4PLEMixSign {
          template <typename U>
          U operator()(U x) thread {
            return static_cast<U>((x > U(0)) - (x < U(0)));
          }
        };
        struct Qwen4PLEMixMax {
          template <typename U>
          U operator()(U x, U y) thread {
            if (metal::isnan(x)) { return x; }
            return x > y ? x : y;
          }
        };
        """

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_ple_mix_fused",
        inputNames: ["h", "rk", "val", "wk", "wq", "wc", "eps", "div_c", "flr_c"],
        outputNames: ["out_gated", "out_normed"],
        source: """
            constexpr int N_READS = 4;
            constexpr int NS = TG / 32;
            constexpr int BLOCKS = D / (TG * N_READS);
            constexpr int PER_THREAD = BLOCKS * N_READS;
            alignas(16) threadgroup float part_k[NS];
            alignas(16) threadgroup float part_q[NS];
            alignas(16) threadgroup T part_dot[NS];
            const uint lane = thread_index_in_simdgroup;
            const uint v = simdgroup_index_in_threadgroup;
            const uint row = threadgroup_position_in_grid.z;
            const uint bt = row / uint(HC);
            const uint hc = row % uint(HC);
            const int t = int(v) * 32 + int(lane);

            const device T* h_row = h + size_t(row) * D;
            const device T* rk_row = rk + size_t(row) * D;
            const device T* val_row = val + size_t(bt) * D;
            const size_t w_off = size_t(hc) * D;

            float q_vals[PER_THREAD];
            float k_vals[PER_THREAD];
            float tot_q = 0.0f;
            float tot_k = 0.0f;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * TG * N_READS + t * N_READS + i;
                  const float qv = static_cast<float>(h_row[idx]);
                  const float kv = static_cast<float>(rk_row[idx]);
                  q_vals[blk * N_READS + i] = qv;
                  k_vals[blk * N_READS + i] = kv;
                  tot_q = (qv * qv) + tot_q;
                  tot_k = (kv * kv) + tot_k;
                }
              }
              tot_q = 0.0f + tot_q;
              tot_k = 0.0f + tot_k;
            }
            const float pq = simd_sum(tot_q);
            const float pk = simd_sum(tot_k);
            if (lane == 0) {
              part_q[v] = pq;
              part_k[v] = pk;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float sum_q = simd_sum(int(lane) < NS ? part_q[lane] : 0.0f);
            const float sum_k = simd_sum(int(lane) < NS ? part_k[lane] : 0.0f);
            float inv_q;
            float inv_k;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              inv_q = metal::precise::rsqrt(sum_q * (1.0f / float(D)) + eps[0]);
              inv_k = metal::precise::rsqrt(sum_k * (1.0f / float(D)) + eps[0]);
            }

            T dot_tot = static_cast<T>(0);
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * TG * N_READS + t * N_READS + i;
                  const float sq = 1.0f + static_cast<float>(wq[w_off + idx]);
                  const float sk = 1.0f + static_cast<float>(wk[w_off + idx]);
                  const T qn = static_cast<T>((q_vals[blk * N_READS + i] * inv_q) * sq);
                  const T kn = static_cast<T>((k_vals[blk * N_READS + i] * inv_k) * sk);
                  const T prod = kn * qn;
                  dot_tot = prod + dot_tot;
                }
              }
              dot_tot = static_cast<T>(0) + dot_tot;
            }
            const T pdot = static_cast<T>(simd_sum(static_cast<float>(dot_tot)));
            if (lane == 0) {
              part_dot[v] = pdot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const T dot = static_cast<T>(
                simd_sum(static_cast<float>(int(lane) < NS ? part_dot[lane] : static_cast<T>(0))));
            T s_gate;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              T g = dot / div_c[0];
              const T ag = metal::abs(g);
              const T mg = Qwen4PLEMixMax()(ag, flr_c[0]);
              const T sqg = static_cast<T>(metal::precise::sqrt(static_cast<float>(mg)));
              const T sg = Qwen4PLEMixSign()(g);
              g = sg * sqg;
              s_gate = Qwen4PLEMixSigmoid()(g);
            }

            device T* dst_gated = out_gated + size_t(row) * D;
            device T* dst_normed = out_normed + size_t(row) * D;
            float g_vals[PER_THREAD];
            float tot_c = 0.0f;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * TG * N_READS + t * N_READS + i;
                  const T gv = s_gate * val_row[idx];
                  dst_gated[idx] = gv;
                  const float gf = static_cast<float>(gv);
                  g_vals[blk * N_READS + i] = gf;
                  tot_c = (gf * gf) + tot_c;
                }
              }
              tot_c = 0.0f + tot_c;
            }
            const float pc = simd_sum(tot_c);
            if (lane == 0) {
              part_k[v] = pc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float sum_c = simd_sum(int(lane) < NS ? part_k[lane] : 0.0f);
            float inv_c;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              inv_c = metal::precise::rsqrt(sum_c * (1.0f / float(D)) + eps[0]);
            }
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * TG * N_READS + t * N_READS + i;
                  const float sc = 1.0f + static_cast<float>(wc[w_off + idx]);
                  dst_normed[idx] = static_cast<T>((g_vals[blk * N_READS + i] * inv_c) * sc);
                }
              }
            }
            \(KernelScratch.clear("part_k part_q part_dot"))
            """,
        header: header,
        ensureRowContiguous: true)
}
