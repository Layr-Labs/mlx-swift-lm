// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The attention's four input projections for the two windows of a copied pair,
/// with each window read where it is. `Qwen4ExpVerifyFold8` takes one array of
/// eight rows, so both windows were first copied into one buffer, with a barrier
/// behind the copy, in every attention layer of every pair. The shape is today's
/// (eight tokens by two output rows a SIMD group, two groups a threadgroup), and
/// every output keeps its products, its order of additions and its roundings.
///
/// Compared bit for bit at load with the launch it replaces, on real banks. A
/// difference or an error keeps the old launch. Nothing is timed.
/// `DARKBLOOM_QWEN4_PAIR_QSA_SHAPE=0` turns it off; `TxRxS` sets another shape.
enum Qwen4ExpPairAttention {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    // MARK: Switches

    private static func text(_ key: String) -> String? {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PAIR_" + key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return raw == nil || raw == "" || raw == "0" ? nil : raw
    }
    private static func numbers(_ key: String, count: Int) -> [Int]? {
        guard let raw = text(key) else { return nil }
        let parts = raw.split(separator: "x").compactMap { Int($0) }
        guard parts.count == count else {
            report(key, "not a shape: \(raw)")
            return nil
        }
        return parts
    }
    struct Shape: Sendable, Hashable {
        let tokens: Int
        let rows: Int
        let groups: Int

        init?(_ n: [Int]?) {
            guard let n, n.count == 3 else { return nil }
            let whole = n[0] == 8 && (n[1] == 2 || n[1] == 3) && [1, 2, 4].contains(n[2])
            let halves = n[0] == 4 && [2, 3, 4].contains(n[1]) && [2, 4].contains(n[2])
            guard whole || halves else { return nil }
            (tokens, rows, groups) = (n[0], n[1], n[2])
        }
        /// Output rows of one threadgroup.
        var span: Int { rows * (tokens == 8 ? groups : groups / 2) }
        var name: String { "\(tokens)x\(rows)x\(groups)" }
    }

    private static let explicitShapeOverride =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PAIR_QSA_SHAPE"] != nil
    static let attentionShape: Shape? = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PAIR_QSA_SHAPE"]
        return raw == nil ? Shape([8, 2, 2]) : Shape(numbers("QSA_SHAPE", count: 3))
    }()
    /// Precompute each token's 8-element lane sums once per paired QSA layer
    /// (eliminating 37,376 redundant K=2048 sum reductions per layer).
    /// Kill: `DARKBLOOM_QWEN4_PAIR_QSA_SUMS=0`.
    static let sumsEnabled: Bool = Qwen4ExpWave6Gates.optIn("DARKBLOOM_QWEN4_PAIR_QSA_SUMS")
    static func report(_ what: String, _ result: String) {
        FileHandle.standardError.write(Data("[qwen4-pair-attention] \(what): \(result)\n".utf8))
    }

    /// Every output of `got` has the bits of `want`.
    static func same(_ got: [MLXArray], _ want: [MLXArray]) throws -> Bool {
        guard !want.isEmpty, got.count == want.count else { return false }
        var checks = [MLXArray]()
        for (a, b) in zip(got, want) {
            guard a.shape == b.shape, a.dtype == b.dtype else { return false }
            let bits: DType = a.dtype.size == 2 ? .uint16 : .uint32
            checks.append(all(a.view(dtype: bits) .== b.view(dtype: bits)))
        }
        try checkedEval(checks)
        return checks.allSatisfy { $0.item(Bool.self) }
    }

    /// Runs `body` in its own error scope; false for an error.
    static func passes(_ body: () throws -> Bool) -> Bool {
        (try? withError { fault -> Bool in
            let ok = try body()
            try fault.check()
            return ok
        }) ?? false
    }

    /// Two windows `[1, 4, k]` and the same rows in one array, three scales.
    private static func probes(_ k: Int, seed: Int) -> [(a: MLXArray, b: MLXArray, both: MLXArray)] {
        [Float(0.5), 4, 0.01].enumerated().map { i, factor in
            func window(_ w: Int) -> MLXArray {
                let key: MLXArray = MLXRandom.key(UInt64(0x3858_0000 + seed * 16 + i * 2 + w))
                let noise: MLXArray = MLXRandom.normal([1, 4, k], key: key)
                return (noise * factor).asType(.bfloat16)
            }
            let a = window(0)
            let b = window(1)
            return (a, b, concatenated([a, b], axis: 1))
        }
    }

    /// One SIMD group: TC tokens (0 to 3 from `xa`, 4 to 7 from `xb`) by R output
    /// rows from `start`. The last strip slides back into the bank and masks the
    /// rows it repeats. `SHUF`: a lane loads one factor pair a row and the owner
    /// hands it round; else every lane loads its own.
    private static let header = Qwen4ExpLaneSums.header + """
        using namespace metal;
        template <typename T, int K, int TC, int R, bool SHUF, bool HAS_SUMS = false>
        inline void er_project(
            const device T* xa, const device T* xb, const device float* sums,
            const device uint* w, const device T* scales, const device T* biases, device T* y,
            uint n_size, uint start, uint token0, uint lane) {
          static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                        "packed loads need only scalar alignment");
          static_assert(K % 2048 == 0, "whole factor strips");
          constexpr int NV = TC * R;
          static_assert(NV <= 32, "lane sums: at most 32 values");
          if (start >= n_size) return;
          const uint base = min(start, n_size - uint(R));
          float result[TC][R] = {};
          for (uint strip = 0; strip < uint(K); strip += 2048) {
            uint factors[R] = {};
            if (SHUF) {
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < R; ++r) {
                const uint gi = (base + r) * (K / 64) + strip / 64 + lane;
                factors[r] = as_type<uint>(ushort2(
                    as_type<ushort>(scales[gi]), as_type<ushort>(biases[gi])));
              }
            }
            for (uint step = 0; step < 8; ++step) {
              const uint col = strip + step * 256 + lane * 8;
              const ushort owner = ushort(step * 4 + lane / 8);
              uint2 pw[R];
              T s_raw[R], b_raw[R];
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < R; ++r) {
                pw[r] = uint2(*(const device packed_uint2*)(w + (base + r) * (K / 4) + col / 4));
                if (!SHUF) {
                  const uint gi = (base + r) * (K / 64) + col / 64;
                  s_raw[r] = scales[gi];
                  b_raw[r] = biases[gi];
                }
              }
              half4 lo[R], hi[R];
              float s[R], b[R];
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < R; ++r) {
                lo[r] = half4(as_type<uchar4>(pw[r].x));
                hi[r] = half4(as_type<uchar4>(pw[r].y));
                if (SHUF) {
                  const ushort2 sb = as_type<ushort2>(simd_shuffle(factors[r], owner));
                  s[r] = float(as_type<T>(sb.x));
                  b[r] = float(as_type<T>(sb.y));
                } else {
                  s[r] = float(s_raw[r]);
                  b[r] = float(b_raw[r]);
                }
              }
              _Pragma("clang loop unroll(full)")
              for (int t = 0; t < TC; ++t) {
                const device packed_ushort4* a = (const device packed_ushort4*)(
                    (t < 4 ? xa : xb) + (t % 4) * K + col);
                const float4 u = float4(as_type<vec<T, 4>>(ushort4(a[0])));
                const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[1])));
                float sum;
                if (HAS_SUMS) {
                  sum = sums[(token0 + uint(t)) * (uint(K) / 8u) + (col >> 3u)];
                } else {
                  sum = 0.0f;
                  for (int j = 0; j < 4; ++j) sum += u[j];
                  for (int j = 0; j < 4; ++j) sum += v[j];
                }
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < R; ++r) {
                  float dot8 = 0.0f;
                  for (int j = 0; j < 4; ++j) dot8 += u[j] * float(lo[r][j]);
                  for (int j = 0; j < 4; ++j) dot8 += v[j] * float(hi[r][j]);
                  const float term = s[r] * dot8 + sum * b[r];
                  result[t][r] += term;
                }
              }
            }
          }
          constexpr int NA0 = NV < 16 ? NV : 16;
          constexpr int NP = NA0 <= 8 ? 8 : 16;
          float flat[NP];
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < NP; ++i) flat[i] = i < NA0 ? result[i / R][i % R] : 0.0f;
          const float value = qwen4_lane_sum<NP>(flat, lane);
          if (lane < uint(NA0)) {
            const uint r = lane % uint(R);
            if (base + r >= start) {
              y[(token0 + lane / uint(R)) * n_size + base + r] = T(value);
            }
          }
          if (NV > 16) {
            constexpr int NR = NV > 16 ? NV - 16 : 1;
            constexpr int NQ = NR <= 8 ? 8 : 16;
            float rest[NQ];
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < NQ; ++i) {
              rest[i] = i < (NV - 16) ? result[(16 + i) / R][(16 + i) % R] : 0.0f;
            }
            const float tail = qwen4_lane_sum<NQ>(rest, lane);
            if (lane < uint(NV - 16)) {
              const uint r = (16u + lane) % uint(R);
              if (base + r >= start) {
                y[(token0 + (16u + lane) / uint(R)) * n_size + base + r] = T(tail);
              }
            }
          }
        }

        """

    // MARK: The attention's input projections

    private static let attentionSizes = [8192, 512, 512, 128]
    private static let lock = NSLock()
    nonisolated(unsafe) private static var attentionPlan: (sums: Launch?, main: Launch)?

    private static func inputs(_ banks: [Qwen4ExpTileProjection]) -> [MLXArray] {
        banks.flatMap { [$0.weight, $0.scales, $0.biases] }
    }

    private static func run(
        _ plan: (sums: Launch?, main: Launch), _ a: MLXArray, _ b: MLXArray,
        _ bankInputs: [MLXArray], precomputedSums: MLXArray? = nil
    ) -> [MLXArray]? {
        let out: [MLXArray]
        if let sums = plan.sums {
            let sArr: MLXArray
            if let precomputedSums, precomputedSums.shape == [2048], precomputedSums.dtype == .float32 {
                sArr = precomputedSums
            } else {
                let s = sums([a, b])
                guard s.count == 1 else { return nil }
                sArr = s[0]
            }
            out = plan.main([a, b, sArr] + bankInputs)
        } else {
            out = plan.main([a, b] + bankInputs)
        }
        return out.count == 4 ? out : nil
    }

    /// The four projections of two windows `[1, 4, 2048]`, or nil: today's launch.
    static func attention(
        _ pair: (MLXArray, MLXArray), _ banks: [Qwen4ExpTileProjection],
        precomputedSums: MLXArray? = nil
    ) -> [MLXArray]? {
        guard attentionShape != nil, pair.0.shape == [1, 4, 2048], pair.1.shape == pair.0.shape,
            pair.0.dtype == .bfloat16, pair.1.dtype == .bfloat16,
            let plan = lock.withLock({ attentionPlan }), valid(banks)
        else { return nil }
        return run(plan, pair.0, pair.1, inputs(banks), precomputedSums: precomputedSums)
    }

    private static func valid(_ banks: [Qwen4ExpTileProjection]) -> Bool {
        banks.map { $0.weight.dim(0) } == attentionSizes
            && banks.allSatisfy {
                $0.bits == 8 && $0.groupSize == 64 && $0.weight.dtype == .uint32
                    && $0.weight.ndim == 2 && $0.weight.dim(1) == 512
                    && $0.scales.dtype == .bfloat16 && $0.biases.dtype == .bfloat16
                    && $0.scales.shape == [$0.weight.dim(0), 32]
                    && $0.biases.shape == $0.scales.shape
            }
    }

    /// `today`: today's eight-row launch for a joined `[1, 8, 2048]` input.
    static func prepareAttention(
        _ banks: [Qwen4ExpTileProjection], today: (MLXArray) -> [MLXArray]?
    ) {
        guard let shape = attentionShape, valid(banks), lock.withLock({ attentionPlan == nil })
        else { return }
        let bankInputs = inputs(banks)
        let probeSet = probes(2048, seed: 3)
        let sharedSums: Launch? = sumsEnabled
            ? laneSumsKernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (2048, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[2048]], outputDTypes: [.float32])
            : nil

        func qualify(_ candidateShape: Shape) -> (plan: (sums: Launch?, main: Launch), summed: Bool)? {
            let tiles = attentionSizes.map { ($0 + candidateShape.span - 1) / candidateShape.span }
            let template: [(String, any KernelTemplateArg)] = [
                ("T", DType.bfloat16), ("TC", candidateShape.tokens),
                ("ROWS", candidateShape.rows), ("SGS", candidateShape.groups),
                ("T1", tiles[0]), ("T2", tiles[0] + tiles[1]),
                ("T3", tiles[0] + tiles[1] + tiles[2]),
            ]
            if let sharedSums {
                let main = attentionSummedKernel.prepare(
                    template: template,
                    grid: (32, candidateShape.groups, tiles.reduce(0, +)),
                    threadGroup: (32, candidateShape.groups, 1),
                    outputShapes: attentionSizes.map { [1, 8, $0] },
                    outputDTypes: Array(repeating: DType.bfloat16, count: 4))
                let plan = (sums: Optional(sharedSums), main: main)
                let ok = passes {
                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                    for p in probeSet {
                        guard let want = today(p.both),
                            let got = run(plan, p.a, p.b, bankInputs),
                            try same(got, want)
                        else { return false }
                    }
                    return true
                }
                if ok { return (plan: plan, summed: true) }
            }
            let main = attentionKernel.prepare(
                template: template,
                grid: (32, candidateShape.groups, tiles.reduce(0, +)),
                threadGroup: (32, candidateShape.groups, 1),
                outputShapes: attentionSizes.map { [1, 8, $0] },
                outputDTypes: Array(repeating: DType.bfloat16, count: 4))
            let plan = (sums: Launch?.none, main: main)
            let ok = passes {
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                for p in probeSet {
                    guard let want = today(p.both),
                        let got = run(plan, p.a, p.b, bankInputs),
                        try same(got, want)
                    else { return false }
                }
                return true
            }
            if ok { return (plan: plan, summed: false) }
            return nil
        }

        guard let base = qualify(shape) else {
            report("attention inputs \(shape.name), two inputs", "DIFFERENT or failed, today's shape")
            return
        }
        var chosen = (shape: shape, plan: base.plan, summed: base.summed)
        // Default (no explicit `DARKBLOOM_QWEN4_PAIR_QSA_SHAPE`): also qualify 8x3x2
        // and race it at load against 8x2x2 (16 balanced trials, cutoff 0.99).
        if Qwen4ExpWave6Gates.pairQSA8x3x2, !explicitShapeOverride,
            let wideShape = Shape([8, 3, 2]), let wide = qualify(wideShape)
        {
            let preferWide = (try? withError { fault -> Bool in
                let won = try Qwen4ExpKernelChoice.preferAlternative(
                    "pair attention 8x3x2 vs 8x2x2", outputs: 4, trials: 16, cutoff: 0.99
                ) { alternative, i in
                    let p = probeSet[i % probeSet.count]
                    return run(alternative ? wide.plan : base.plan, p.a, p.b, bankInputs) ?? []
                }
                try fault.check()
                return won
            }) ?? false
            if preferWide { chosen = (wideShape, wide.plan, wide.summed) }
        }
        lock.withLock { attentionPlan = chosen.plan }
        report(
            "attention inputs \(chosen.shape.name), two inputs\(chosen.summed ? " + pair sums" : "")",
            "bit-exact, used")
    }

    private static let laneSumsKernel = MLXFast.metalKernel(
        name: "qwen4_pair_attention_lane_sums",
        inputNames: ["x", "x2"],
        outputNames: ["sums"],
        source: """
            const uint i = thread_position_in_grid.x;
            if (i >= 2048u) return;
            const uint t = i >> 8u, c = i & 255u;
            const device packed_ushort4* a = (const device packed_ushort4*)(
                (t < 4u ? x : x2) + (t & 3u) * 2048u + c * 8u);
            const float4 u = float4(as_type<vec<T, 4>>(ushort4(a[0])));
            const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[1])));
            float sum = 0.0f;
            for (int j = 0; j < 4; ++j) sum += u[j];
            for (int j = 0; j < 4; ++j) sum += v[j];
            sums[i] = sum;
            """,
        ensureRowContiguous: true)

    private static func attentionSource(hasSums: Bool) -> String {
        let sumArg = hasSums ? "sums" : "nullptr"
        let flag = hasSums ? "true" : "false"
        return """
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint z = threadgroup_position_in_grid.z;
            const uint per = TC == 8 ? SGS : SGS / 2;
            const uint own = TC == 8 ? sg : sg / 2;
            const bool second = TC == 4 && sg % 2 == 1;
            const device T* xa = second ? x2 : x;
            const uint token0 = second ? 4u : 0u;
            if (z < uint(T1)) {
              er_project<T, 2048, TC, ROWS, true, \(flag)>(xa, x2, \(sumArg), w0, scales0, biases0, y0, 8192u,
                  (z * per + own) * uint(ROWS), token0, lane);
            } else if (z < uint(T2)) {
              er_project<T, 2048, TC, ROWS, true, \(flag)>(xa, x2, \(sumArg), w1, scales1, biases1, y1, 512u,
                  ((z - uint(T1)) * per + own) * uint(ROWS), token0, lane);
            } else if (z < uint(T3)) {
              er_project<T, 2048, TC, ROWS, true, \(flag)>(xa, x2, \(sumArg), w2, scales2, biases2, y2, 512u,
                  ((z - uint(T2)) * per + own) * uint(ROWS), token0, lane);
            } else {
              er_project<T, 2048, TC, ROWS, true, \(flag)>(xa, x2, \(sumArg), w3, scales3, biases3, y3, 128u,
                  ((z - uint(T3)) * per + own) * uint(ROWS), token0, lane);
            }
            """
    }

    private static let attentionKernel = MLXFast.metalKernel(
        name: "qwen4_pair_attention_inputs",
        inputNames: ["x", "x2"] + (0 ..< 4).flatMap { ["w\($0)", "scales\($0)", "biases\($0)"] },
        outputNames: ["y0", "y1", "y2", "y3"],
        source: attentionSource(hasSums: false),
        header: header, ensureRowContiguous: true)

    private static let attentionSummedKernel = MLXFast.metalKernel(
        name: "qwen4_pair_attention_inputs_summed",
        inputNames: ["x", "x2", "sums"]
            + (0 ..< 4).flatMap { ["w\($0)", "scales\($0)", "biases\($0)"] },
        outputNames: ["y0", "y1", "y2", "y3"],
        source: attentionSource(hasSums: true),
        header: header, ensureRowContiguous: true)
}
