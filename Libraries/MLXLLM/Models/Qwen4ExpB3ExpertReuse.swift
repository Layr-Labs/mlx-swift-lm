// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXFast
import MLXLMCommon

/// The cached launches belong to this target model, stream and generation.
/// Only bank identities are retained. No token data, routes or KV state.
final class Qwen4ExpB3ExpertReuse: @unchecked Sendable {
    typealias Problem = Qwen4ExpExpertFront
    typealias Folds = Qwen4ExpMoEDecodeFolds
    static let key = "DARKBLOOM_QWEN4_B3_GATEUP_REUSE"
    static let enabled = Qwen4ExpEnvironment.snapshot[key] == "1"

    static func allowed(_ width: Int, _ e: [String: String], gpu: String, arch: String) -> Bool {
        guard e[key] == "1",
            e["DARKBLOOM_QWEN4_B3_ROUTE_PAIRS"] == nil,
            e["DARKBLOOM_QWEN4_MTP_B3_DRAFT_TILE"] == nil,
            e["DARKBLOOM_QWEN4_MTP_B3_DRAFT_ARGMAX"] == nil, gpu == "Apple M5 Ultra", arch == "applegpu_g17d",
            Qwen4ExpExactSharedGate.enabled(environment: e),
            e["DARKBLOOM_QWEN4_EXACT_ROUTER"] != "0",
            e["DARKBLOOM_PREFIX_CACHE"] == "0", e["DARKBLOOM_PREFIX_CACHE_MEMORY"] == "0",
            e["DARKBLOOM_QWEN4_DECODE_MOE_SB20"] == nil,
            e["DARKBLOOM_QWEN4_MULTIROW_MOE_FRONT_BAND"] == nil,
            e["DARKBLOOM_QWEN4_B3_EXPERT_REUSE"] == nil
        else { return false }
        return width == 1 || (width == 2 && e["DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS"] == "5"
            && e["DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH"] == "1"
            && e["DARKBLOOM_QWEN4_MTP_COHORT_ROW_BUDGET"] == nil)
    }

    static func native(_ c: Qwen4ExpTextConfiguration) -> Bool {
        guard c.modelType == "qwen4_moe" || c.modelType == "qwen4_moe_text",
            c.hiddenLayers == 40, c.hiddenSize == 2048, c.hcCount == 4,
            c.numExperts == 256, c.numExpertsPerTok == 8, c.moeIntermediateSize == 512,
            c.sharedExpertIntermediateSize == 512, c.mtpNumHiddenLayers == 1,
            c.vocabularySize == 248_320, !c.tieWordEmbeddings,
            c.attentionHeads == 16, c.kvHeads == 2, c.headDim == 256,
            c.indexerNHeads == 4, c.indexerKVHeads == 1, c.indexerHeadDim == 128,
            c.indexerCompressRatio == 4, c.indexerBudget == 2048
        else { return false }
        return true
    }

    struct Window: @unchecked Sendable {
        let width: Int
        let banks: Set<ObjectIdentifier>
        let launches: Launches

        func apply(_ p: Problem, _ x: MLXArray) -> Problem.Output? {
            let rows = 3 * width
            guard p.adjacent, x.ndim == 3, x.dtype == .bfloat16, x.shape3 == (3, width, 2048),
                p.logits.dtype == .bfloat16,
                (p.logits.ndim == 3 && p.logits.shape3 == (3, width, 256))
                    || (p.logits.ndim == 2 && p.logits.shape2 == (rows, 256)),
                banks.contains(ObjectIdentifier(p.routed.weight)), Qwen4ExpAffineQMV.permitsB3Reuse
            else { return nil }
            // The Metal kernels hardcode all bank strides, including the
            // separate group sizes of the shared expert and its scalar gate.
            func shared(_ b: Problem.Packed, _ n: Int, _ group: Int) -> Bool {
                b.bits == 8 && b.groupSize == group && b.weight.dtype == .uint32
                    && b.weight.ndim == 2 && b.weight.shape2 == (n, 512)
                    && b.scales.dtype == .bfloat16 && b.biases.dtype == .bfloat16
                    && b.scales.ndim == 2 && b.biases.ndim == 2
                    && b.scales.shape2 == (n, 2048 / group) && b.biases.shape2 == b.scales.shape2
            }
            let r = p.routed
            guard shared(p.gate, 512, 128), shared(p.up, 512, 128), shared(p.gateLogit, 1, 64),
                r.bits == 4, r.groupSize == 64, r.weight.dtype == .uint32,
                r.weight.ndim == 3, r.weight.shape3 == (256, 1024, 256),
                r.scales.dtype == .bfloat16, r.biases.dtype == .bfloat16,
                r.scales.ndim == 3, r.biases.ndim == 3,
                r.scales.shape3 == (256, 1024, 32), r.biases.shape3 == r.scales.shape3
            else { return nil }
            let picked = launches.route([p.logits.reshaped(rows, 256)])
            guard picked.count == 5 else { return nil }
            let y = launches.front([
                x.reshaped(rows, 2048), p.gate.weight, p.gate.scales, p.gate.biases,
                p.up.weight, p.up.scales, p.up.biases,
                p.gateLogit.weight, p.gateLogit.scales, p.gateLogit.biases,
                r.weight, r.scales, r.biases, picked[2], picked[3], picked[4],
            ])
            guard y.count == 3 else { return nil }
            Qwen4ExpAffineQMV.recordReusedFront()
            return (y[0], y[1], y[2], picked[0], picked[1])
        }
    }

    @TaskLocal static var current: Window?
    private let lock = NSLock()
    private var generation: UInt = 0
    private var plan: (stream: StreamOrDevice, windows: [Int: Window])?

    func withWindow<R>(_ ids: MLXArray, width: Int, _ body: () -> R) -> R {
        guard Self.enabled else { return body() }
        guard width > 0, ids.ndim == 2, ids.shape2 == (3, width),
            let window = lock.withLock({ plan?.stream == .default ? plan?.windows[width] : nil })
        else { return Self.$current.withValue(nil, operation: body) }
        return Self.$current.withValue(window, operation: body)
    }

    func prepare(_ layers: [Qwen4ExpDecoderLayer], _ config: Qwen4ExpTextConfiguration) {
        guard Self.enabled else { return }
        let version = lock.withLock {
            generation &+= 1
            plan = nil
            return generation
        }
        guard Qwen4ExpMoEFrontDedup.enabledByEnvironment, layers.count == 40, Self.native(config), Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpFusions.isEnabled, Qwen4ExpRowOwnedRouter.enabled(),
            Qwen4ExpMultirow.isEnabled(modelType: config.modelType), Folds.isEnabled,
            Folds.frontEnabled, Folds.tailEnabled, Folds.combineEnabled,
            Folds.routedEnabled, Folds.routerFoldEnabled, Folds.multirowFolds,
            Folds.moeRowsAdjacent(multirow: true), Qwen4ExpFusedRouter.isEnabled,
            Qwen4ExpAffineQMV.permitsB3Reuse
        else { return }
        let stream = StreamOrDevice.default
        var windows = [Int: Window]()
        for width in 1 ... 2 {
            guard Self.allowed(width, Qwen4ExpEnvironment.snapshot,
                gpu: Qwen4ExpInexactOptIn.gpuName, arch: GPU.deviceInfo().architecture),
                !Folds.routesInOwnLaunch(multirow: true, tokenRows: 3 * width),
                3 * width <= Folds.rowLimit(multirow: true)
            else { continue }
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            windows[width] = Self.qualify(width, layers.map { $0.mlp })
        }
        lock.withLock {
            if generation == version, stream == .default { plan = (stream, windows) }
        }
    }

    static func forcedLogits(rows: Int, trial: Int) -> [Float] {
        var scores = [Float](repeating: 0, count: rows * 256)
        if trial == 0 { return scores }
        for t in 0 ..< rows {
            for rank in 0 ..< 8 {
                let index = trial == 1 ? t * 8 + rank : (t == rows - 1 ? 128 + rank : 248 + rank)
                scores[t * 256 + index] = Float(10 + (rank + t) % 8)
            }
        }
        return scores
    }

    // Publish this width only after exact checks at all forty target banks.
    private static func qualify(_ width: Int, _ blocks: [Qwen35SparseMoeBlock]) -> Window? {
        let rows = 3 * width
        return try? withError { error -> Window? in
            guard let launches = prepareLaunches(width)
            else { return nil }
            let zeros = MLXArray.zeros([rows, 8], dtype: .uint32)
            var identities = Set<ObjectIdentifier>()
            for block in blocks {
                guard let banks = block.switchMLP.qwen4DecodeBanks(zeros) else { return nil }
                identities.insert(ObjectIdentifier(banks.gateUp.weight))
            }
            guard identities.count == 40 else { return nil }
            let window = Window(width: width, banks: identities, launches: launches)
            try error.check()
            for (i, block) in blocks.enumerated() {
                let raw = MLXRandom.normal(
                    [3, width, 2056], key: MLXRandom.key(UInt64(0xB3_E000 + i + rows * 4))
                ).asType(.bfloat16)
                let x = raw[0..., 0..., 0 ..< 2048]
                guard let g = Folds.qmvPacking(block.sharedExpert.gateProj, rows: rows),
                    let u = Folds.qmvPacking(block.sharedExpert.upProj, rows: rows),
                    let l = Folds.qmvPacking(block.sharedExpertGate, rows: rows),
                    let banks = block.switchMLP.qwen4DecodeBanks(
                        MLXArray.zeros([rows, 8], dtype: .uint32))
                else { return nil }
                let forced = MLXArray(forcedLogits(rows: rows, trial: i % 3))
                    .reshaped([3, width, 256]).asType(.bfloat16)
                let random = MLXRandom.normal(
                    [3, width, 256], key: MLXRandom.key(UInt64(0xB3_A000 + i + rows * 4))
                ).asType(.bfloat16)
                for scores in [random, forced] {
                    let p = Problem(
                        gate: g, up: u, gateLogit: l, routed: banks.gateUp, logits: scores,
                        adjacent: true)
                    guard let a = p.run(.folded, x), let b = window.apply(p, x) else { return nil }
                    try error.check()
                    guard try Problem.matches(
                        [a.swiglu, a.gateLogit, a.routed, a.ids, a.scores],
                        [b.swiglu, b.gateLogit, b.routed, b.ids, b.scores])
                    else { return nil }
                    try error.check()
                }
            }
            return window
        }
    }


    // Each lane owns one low slot and, at W=6, possibly one high slot.
    // Both halves see every assignment before the two exclusive scans.
    static let compaction = """
        if (b_idx == 0u) {
            constexpr uint total = W * 8;
            static_assert(W == 3 || W == 6, "three requests only");
            const uint a = lane;
            const uint b = lane + 32u;
            const uint low = tg_ids[min(a, total - 1u)];
            const uint high = tg_ids[min(b, total - 1u)];
            bool firstLow = a < total;
            bool firstHigh = b < total;
            uint packedLow = 0u;
            uint packedHigh = 0u;
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < total; ++j) {
                const uint peer = simd_shuffle(j < 32u ? low : high, ushort(j & 31u));
                const uint token = j / 8u;
                const uint member = (1u << token) | ((j & 7u) << (6u + 3u * token));
                const bool matchLow = peer == low;
                const bool matchHigh = peer == high;
                firstLow = firstLow && !(matchLow && j < a);
                firstHigh = firstHigh && !(matchHigh && j < b);
                packedLow |= matchLow ? member : 0u;
                packedHigh |= matchHigh ? member : 0u;
            }
            const uint takeLow = uint(firstLow);
            const uint takeHigh = uint(firstHigh);
            const uint base = simd_sum(takeLow);
            const uint lo = simd_prefix_exclusive_sum(takeLow);
            const uint hi = base + simd_prefix_exclusive_sum(takeHigh);
            const uint count = base + simd_sum(takeHigh);
            if (firstLow) {
                u_expert[lo] = low;
                u_packed[lo] = packedLow;
            }
            if (firstHigh) {
                u_expert[hi] = high;
                u_packed[hi] = packedHigh;
            }
            if (lane == 0u) { u_count[0] = count; }
        }
        """

    static func sources() -> (route: String, front: String)? {
        let root = Qwen4ExpMoEFrontDedup.routerDedupSource
        let anchor = "threadgroup_barrier(mem_flags::mem_threadgroup);"
        let split = root.components(separatedBy: anchor)
        guard split.count == 2, split[1].contains("static_assert(total <= 32,") else { return nil }
        var front = Qwen4ExpMoEFrontDedup.frontDedupSource
        let fields = [
            ("packed & 0xFu", "packed & 0x3Fu"),
            ("(packed >> (4u + uint(ti) * 4u)) & 0xFu",
             "(packed >> (6u + uint(ti) * 3u)) & 7u"),
        ]
        for (old, new) in fields {
            let parts = front.components(separatedBy: old)
            guard parts.count == 2 else { return nil }
            front = parts[0] + new + parts[1]
        }
        return (split[0] + anchor + "\n" + compaction, front)
    }

    struct Launches: Sendable {
        let route: MLXFast.MLXFastKernel.Launch
        let front: MLXFast.MLXFastKernel.Launch
    }

    static func prepareLaunches(_ width: Int) -> Launches? {
        guard width == 1 || width == 2, let msl = sources(),
            Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 512, bits: 8) == 2,
            Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8) == 1
        else { return nil }
        let rows = width * 3
        let capacity = rows * 8
        let routeKernel = MLXFast.metalKernel(
            name: "qwen4_b3_unique_gateup_route",
            inputNames: ["logits"],
            outputNames: ["ids_out", "scores_out", "u_expert", "u_packed", "u_count"],
            source: msl.route, header: "using namespace metal;\n", ensureRowContiguous: true)
        let frontKernel = MLXFast.metalKernel(
            name: "qwen4_b3_unique_gateup_front",
            inputNames: [
                "x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l",
                "w_r", "s_r", "b_r", "u_expert", "u_packed", "u_count",
            ],
            outputNames: ["y", "yl", "yr"], source: msl.front,
            header: Qwen4ExpMoEFrontDedup.frontDedupHeader, ensureRowContiguous: true)
        let route = routeKernel.prepare(
            template: [("T", DType.bfloat16), ("W", rows)],
            grid: (32, rows, 1), threadGroup: (32, rows, 1),
            outputShapes: [[rows, 8], [rows, 8], [capacity], [capacity], [1]],
            outputDTypes: [.uint32, .bfloat16, .uint32, .uint32, .uint32])
        let front = frontKernel.prepare(
            template: [
                ("T", DType.bfloat16), ("W", rows), ("BITS", 8), ("GS", 128),
                ("PACKS_PER_THREAD", 2), ("BITS2", 8), ("GS2", 64), ("PACKS_PER_THREAD2", 1),
                ("BITS_R", 4), ("GS_R", 64), ("K_SIZE", 2048), ("N_SIZE", 512),
                ("N2_SIZE", 1), ("N_TILES", 128), ("I_SIZE", 512), ("R_TILES", 128),
                ("TOPK", 8),
            ],
            grid: (32, 2, 129 + capacity * 128), threadGroup: (32, 2, 1),
            outputShapes: [[3, width, 512], [3, width, 1], [capacity, 512]],
            outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
        return Launches(route: route, front: front)
    }
}
