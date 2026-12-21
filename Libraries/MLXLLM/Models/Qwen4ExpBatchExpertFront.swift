// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXFast
import MLXLMCommon
import os

/// Reuse weights within one target forward. Only immutable launch geometry is
/// retained by the model. Routes, products and activations are invocation-local.
final class Qwen4ExpBatchExpertFront: @unchecked Sendable {
    typealias Problem = Qwen4ExpExpertFront
    typealias Folds = Qwen4ExpMoEDecodeFolds
    static let key = "DARKBLOOM_QWEN4_B3_EXPERT_REUSE"
    static let enabled = Qwen4ExpEnvironment.snapshot[key] == "1"
    private static let log = Logger(subsystem: "darkbloom", category: "Qwen4BatchExpertFront")

    static func eligible(
        model: String?, gpu: String, arch: String, environment: [String: String]
    ) -> Bool {
        environment[key] == "1" && (model == "qwen4_moe" || model == "qwen4_moe_text")
            && gpu == Qwen4ExpProductionArms.qualifiedGPU && arch == "applegpu_g17d"
            && environment["DARKBLOOM_QWEN4_EXACT_ROUTER"] != "0"
            && Qwen4ExpExactSharedGate.enabled(environment: environment)
            && environment["DARKBLOOM_QWEN4_DECODE_MOE_SB20"] == nil
            && environment["DARKBLOOM_QWEN4_MULTIROW_MOE_FRONT_BAND"] == nil
            && environment["DARKBLOOM_QWEN4_B3_GATEUP_REUSE"] == nil
            && environment["DARKBLOOM_QWEN4_B3_ROUTE_PAIRS"] == nil
            && environment["DARKBLOOM_QWEN4_GDN_MULTIROW_DEFERRED"] == nil
            && environment["DARKBLOOM_PREFIX_CACHE"] == "0"
            && environment["DARKBLOOM_PREFIX_CACHE_MEMORY"] == "0"
    }

    static let downEnabled = enabled && Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_B3_EXPERT_DOWN"] == "1"

    // Constructible only from this forward's route kernel. Never put these
    // arrays in a cached window or index them by request identity.
    struct Routes {
        let rows: Int
        let launch: MLXFast.MLXFastKernel.Launch
        let info, ranks, count: MLXArray

        fileprivate init?(_ p: [MLXArray], rows: Int, launch: MLXFast.MLXFastKernel.Launch) {
            guard (rows == 3 || rows == 6), p.count == 5,
                p[2].dtype == .uint32, p[2].size == rows * 8,
                p[3].dtype == .uint32, p[3].size == rows * 8,
                p[4].dtype == .uint32, p[4].size == 1
            else { return nil }
            self.rows = rows
            self.launch = launch
            (info, ranks, count) = (p[2], p[3], p[4])
        }
    }

    // A byte-equal result from two fallback calls must not qualify a window.
    // After qualification, observe exactly the first model call of each
    // width. These are host graph dispatch counts, not GPU completion.
    final class Witness: @unchecked Sendable {
        private let lock = NSLock()
        private var front = 0
        private var down = 0
        // A nil tail drops the entire block and triggers ordinary routing.
        // Count only candidate graph nodes returned to the caller.
        func complete(downUsed: Bool?) {
            guard let downUsed else { return }
            lock.withLock {
                front += 1
                if downUsed { down += 1 }
            }
        }
        func counts() -> (Int, Int) { lock.withLock { (front, down) } }
        func fired(requireDown: Bool) -> Bool {
            counts() == (1, requireDown ? 1 : 0)
        }
    }

    struct Window: Sendable {
        let width: Int
        let route: MLXFast.MLXFastKernel.Launch
        let front: MLXFast.MLXFastKernel.Launch

        var down: MLXFast.MLXFastKernel.Launch? = nil
        var witness: Witness? = nil

        func checkDown(
            _ tail: Qwen4ExpExpertTail, launch: MLXFast.MLXFastKernel.Launch, trial: Int
        ) throws -> Bool {
            let rows = 3 * width
            func sample(_ shape: [Int], _ offset: Int) -> MLXArray {
                MLXRandom.normal(
                    shape, key: MLXRandom.key(UInt64(0xD300 + 100 * width + 10 * trial + offset))
                ).asType(.bfloat16)
            }
            let xs = sample([3, width, 520], 1)[0..., 0..., 0 ..< 512]
            let xr = sample([rows * 8, 520], 2)[0..., 0 ..< 512]
            let gate = sample([3, width, 1], 3)
            let logits = MLXArray(Qwen4ExpBatchExpertFront.forcedLogits(rows: rows, trial: trial))
                .reshaped([3, width, 256]).asType(.bfloat16)
            let picked = route([logits])
            guard let routes = Routes(picked, rows: rows, launch: launch) else { return false }
            func match(_ input: MLXArray, _ scores: MLXArray, _ g: MLXArray) throws -> Bool {
                let front: Problem.Output = (input, g, xr, picked[0], scores)
                guard let a = Qwen4ExpAffineQMV.tryMoETail(
                    sharedX: input, shared: tail.shared, routedX: xr, indices: picked[0],
                    routed: tail.routed, scores: scores, gate: g, rows: rows, topK: 8,
                    rowsAdjacent: true),
                    let b = tail.batchDown(input, front: front, routes: routes)
                else { return false }
                return try Problem.matches([a], [b])
            }
            guard try match(xs, picked[1], gate) else { return false }
            if trial == 2 {
                let zero = MLXArray.zeros(xs.shape, dtype: .bfloat16)
                for k in 0 ..< 8 {
                    var mask = [Float](repeating: 0, count: rows * 8)
                    for t in 0 ..< rows { mask[t * 8 + k] = 1 }
                    let scores = MLXArray(mask).reshaped([rows, 8]).asType(.bfloat16)
                    guard try match(zero, scores, gate) else { return false }
                }
                let open = MLXArray([Float](repeating: 32, count: rows))
                    .reshaped([3, width, 1]).asType(.bfloat16)
                return try match(xs, MLXArray.zeros([rows, 8], dtype: .bfloat16), open)
            }
            return true
        }

        func checksBlock(_ block: Qwen35SparseMoeBlock) throws -> Bool {
            var candidate = self
            let seed = UInt64(0xB3_5100 + width)
            let packed = MLXRandom.normal([3, width, 2048], key: MLXRandom.key(seed)).asType(.bfloat16)
            let padded = MLXRandom.normal([3, width, 2056], key: MLXRandom.key(seed + 1))
                .asType(.bfloat16)
            for x in [packed, padded[0..., 0..., 0 ..< 2048]] {
                let witness = Witness()
                candidate.witness = witness
                let ref = Qwen4ExpBatchExpertFront.$current.withValue(nil) { block(x) }
                let got = Qwen4ExpBatchExpertFront.$current.withValue(candidate) { block(x) }
                guard witness.fired(requireDown: down != nil),
                    try Problem.matches([ref], [got])
                else { return false }
            }
            return true
        }

        func apply(_ p: Problem, _ x: MLXArray) -> Problem.Output? {
            products(p, x)?.output
        }

        func products(
            _ p: Problem, _ x: MLXArray
        ) -> (output: Problem.Output, routes: Routes?)? {
            let rows = 3 * width
            guard p.adjacent, x.ndim == 3, x.dtype == .bfloat16, x.shape3 == (3, width, 2048),
                p.logits.dtype == .bfloat16, p.logits.size == rows * 256,
                p.logits.ndim >= 2, p.logits.dim(-1) == 256,
                Qwen4ExpAffineQMV.frontSplitOverride == nil,
                Qwen4ExpAffineQMV.frontPairedOverride == nil,
                Qwen4ExpAffineQMV.frontEarlyRanksOverride == nil,
                Qwen4ExpAffineQMV.canRunBatchExpertFront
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
            let picked = route([p.logits])
            guard picked.count == 5 else { return nil }
            let y = front([
                x, p.gate.weight, p.gate.scales, p.gate.biases,
                p.up.weight, p.up.scales, p.up.biases,
                p.gateLogit.weight, p.gateLogit.scales, p.gateLogit.biases,
                r.weight, r.scales, r.biases, picked[2], picked[3], picked[4],
            ])
            guard y.count == 3 else { return nil }
            let routes = down.flatMap { Routes(picked, rows: rows, launch: $0) }
            Qwen4ExpAffineQMVInvocation.recordNative()
            return ((y[0], y[1], y[2], picked[0], picked[1]), routes)
        }
    }

    @TaskLocal static var current: Window?
    private let lock = NSLock()
    private var generation: UInt = 0
    private var plan: (stream: StreamOrDevice, windows: [Int: Window])?

    func withWindow<R>(_ ids: MLXArray, width: Int, _ body: () -> R) -> R {
        guard Self.enabled else { return body() }
        guard width > 0, ids.ndim == 2, ids.shape2 == (3, width),
            let window = takeWindow(width)
        else { return Self.$current.withValue(nil, operation: body) }
        let result = Self.$current.withValue(window, operation: body)
        if let witness = window.witness {
            let (front, down) = witness.counts()
            Self.log.notice(
                "b3 first width=\(width, privacy: .public) front=\(front, privacy: .public) down=\(down, privacy: .public)")
        }
        return result
    }

    private func takeWindow(_ width: Int) -> Window? {
        let stream = StreamOrDevice.default
        return lock.withLock {
            guard let active = plan, active.stream == stream,
                let window = active.windows[width]
            else { return nil }
            if window.witness != nil { plan?.windows[width]?.witness = nil }
            return window
        }
    }

    func prepare(_ layers: [Qwen4ExpDecoderLayer], _ config: Qwen4ExpTextConfiguration) {
        guard Self.enabled else { return }
        let version = lock.withLock {
            generation &+= 1
            plan = nil
            return generation
        }
        guard Qwen4ExpExactSharedGate.enabled(),
            Problem.singleDedupMode.enabled
        else {
            Self.log.notice("b3 expert needs EXACT_SHARED_GATE (not 0) and SINGLE_DEDUP_FRONT on")
            return
        }
        let model = config.modelType
        guard layers.count == 40, Qwen4ExpB3ExpertReuse.native(config),
            Device.defaultDevice().deviceType == .gpu, Qwen4ExpStageRepeat.spec == nil,
            Self.eligible(model: model, gpu: Qwen4ExpInexactOptIn.gpuName,
                arch: GPU.deviceInfo().architecture, environment: Qwen4ExpEnvironment.snapshot),
            Qwen4ExpFusions.isEnabled, Qwen4ExpRowOwnedRouter.enabled(),
            Qwen4ExpMultirow.isEnabled(modelType: model), Folds.isEnabled,
            Folds.frontEnabled, Folds.tailEnabled, Folds.combineEnabled,
            Folds.routedEnabled, Folds.routerFoldEnabled, Folds.multirowFolds,
            Folds.moeRowsAdjacent(multirow: true), Qwen4ExpFusedRouter.isEnabled,
            Qwen4ExpAffineQMV.canRunBatchExpertFront
        else {
            Self.log.notice("b3 expert rejected by model, device, exact router or fold policy")
            return
        }
        let stream = StreamOrDevice.default
        let banks = [layers[0].mlp, layers[20].mlp, layers[39].mlp]
        var windows = [Int: Window]()
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        for width in 1 ... 2 {
            let env = Qwen4ExpEnvironment.snapshot
            guard width == 1 || (env["DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH"] == "1"
                && env["DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS"] == "5"
                && env["DARKBLOOM_QWEN4_MTP_COHORT_ROW_BUDGET"] == nil) else { continue }
            guard !Folds.routesInOwnLaunch(multirow: true, tokenRows: 3 * width),
                3 * width <= Folds.rowLimit(multirow: true)
            else {
                Self.log.notice("b3 expert width=\(width, privacy: .public) rejected by router or row limit")
                continue
            }
            guard var window = Self.qualify(width, banks) else {
                Self.log.notice("b3 expert width=\(width, privacy: .public) failed front qualification")
                continue
            }
            if Self.downEnabled { window.down = Self.qualifyDown(window, banks) }
            window.witness = Witness()
            windows[width] = window
            let down = window.down != nil
            Self.log.notice("b3 expert width=\(width, privacy: .public) front=true down=\(down, privacy: .public)")
        }
        lock.withLock {
            if generation == version, stream == .default { plan = (stream, windows) }
        }
    }

    // Separate all-shared, disjoint and five-of-six cases exercise the high
    // mask bits, second routed pass, rank reconstruction and ties.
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

    // A tail rejection leaves a qualified front usable. Check individual
    // projections too, since a small slot error can round away in the mix.
    private static func qualifyDown(
        _ window: Window, _ blocks: [Qwen35SparseMoeBlock]
    ) -> MLXFast.MLXFastKernel.Launch? {
        let rows = 3 * window.width
        return try? withError { error -> MLXFast.MLXFastKernel.Launch? in
            guard let launch = Qwen4ExpExpertTail.batchDownLaunch(rows: rows) else { return nil }
            try error.check()
            for (i, block) in blocks.enumerated() {
                guard let shared = Folds.qmvPacking(block.sharedExpert.downProj, rows: rows),
                    let banks = block.switchMLP.qwen4DecodeBanks(
                        MLXArray.zeros([rows, 8], dtype: .uint32))
                else { return nil }
                let tail = Qwen4ExpExpertTail(shared: shared, routed: banks.down, rows: rows)
                guard try window.checkDown(tail, launch: launch, trial: i) else { return nil }
                try error.check()
            }
            var candidate = window
            candidate.down = launch
            guard try candidate.checksBlock(blocks[0]) else { return nil }
            try error.check()
            return launch
        }
    }

    private static func qualify(_ width: Int, _ blocks: [Qwen35SparseMoeBlock]) -> Window? {
        let rows = 3 * width
        return try? withError { error -> Window? in
            guard let window = Problem.batchExpertLaunches(width: width) else { return nil }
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
                let forced = MLXArray(forcedLogits(rows: rows, trial: i))
                    .reshaped([3, width, 256]).asType(.bfloat16)
                // Production router selection, including the canonical fallback,
                // is checked through the block itself below.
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
            guard try window.checksBlock(blocks[0]) else { return nil }
            try error.check()
            return window
        }
    }
}
