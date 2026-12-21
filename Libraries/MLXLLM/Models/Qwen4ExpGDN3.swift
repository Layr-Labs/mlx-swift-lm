// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN

/// Native Qwen4 target GDN input projection only. One calibrated launch per
/// width. All projections retain the original [request, position, channel] axes.
final class Qwen4ExpGDN3: @unchecked Sendable {
    static let key = "DARKBLOOM_QWEN4_B3_GDN3"
    static let trace = Qwen4ExpEnvironment.snapshot[key + "_TRACE"] == "1"
    private let lock = NSLock()
    private var owner: Lease?
    private var plans = [Int: Plan]()

    static func allowed(
        _ width: Int, _ e: [String: String], gpu: String, arch: String
    ) -> Bool {
        guard e[key] == "1", gpu == "Apple M5 Ultra", arch == "applegpu_g17d",
            e["DARKBLOOM_PREFIX_CACHE"] == "0", e["DARKBLOOM_PREFIX_CACHE_MEMORY"] == "0",
            e["DARKBLOOM_QWEN4_GDN_W23_VEC"] == "1",
            e["DARKBLOOM_QWEN4_TILE_R4"] == nil, e["DARKBLOOM_QWEN4_KERNEL_CHOICE_PINS"] == nil,
            e["DARKBLOOM_QWEN4_GDN_MULTIROW_DEFERRED"] == nil
        else { return false }
        return width == 1 || (width == 2
            && e["DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS"] == "5"
            && e["DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH"] == "1"
            && e["DARKBLOOM_QWEN4_MTP_COHORT_ROW_BUDGET"] == nil)
    }

    static func accepts(batch: Int, width: Int, capture: Bool, decode: Bool) -> Bool {
        batch == 3 && ((width == 1 && !capture && decode) || (width == 2 && capture && !decode))
    }

    static func native(_ c: Qwen4ExpTextConfiguration) -> Bool {
        (c.modelType == "qwen4_moe" || c.modelType == "qwen4_moe_text")
            && c.hiddenLayers == 40 && c.hiddenSize == 2048 && c.hcCount == 4
            && c.mtpNumHiddenLayers == 1 && c.vocabularySize == 248_320
            && !c.tieWordEmbeddings && c.numExperts == 256 && c.numExpertsPerTok == 8
            && c.moeIntermediateSize == 512 && c.sharedExpertIntermediateSize == 512
            && c.attentionHeads == 16 && c.kvHeads == 2 && c.headDim == 256
            && c.linearNumKeyHeads == 16 && c.linearNumValueHeads == 32
            && c.linearKeyHeadDim == 128 && c.linearValueHeadDim == 128
            && c.indexerNHeads == 4 && c.indexerKVHeads == 1 && c.indexerHeadDim == 128
            && c.indexerCompressRatio == 4 && c.indexerBudget == 2048
    }

    /// A subsequent prepare invalidates outstanding scopes even if the new
    /// geometry fails. No strong reference to a module or its arrays survives.
    private final class Lease: @unchecked Sendable {
        let device = Device.defaultDevice()
        let stream = StreamOrDevice.default
        let lock = NSLock()
        var live = true

        var current: Bool {
            live && device.deviceType == .gpu && device == Device.defaultDevice() && stream == .default
        }
    }

    private final class Bank: @unchecked Sendable {
        weak var weight: MLXArray?
        weak var scales: MLXArray?
        weak var biases: MLXArray?

        init?(_ q: QuantizedLinear) {
            guard let p = Qwen4ExpNarrowProjection.quantized(q), q.globalScale == nil,
                p.groupSize == 64, p.bits == 8,
                p.weight.shape == [12_352, 512], p.weight.dtype == .uint32,
                p.scales.shape == [12_352, 32], p.scales.dtype == .bfloat16,
                p.biases.shape == p.scales.shape, p.biases.dtype == .bfloat16
            else { return nil }
            weight = p.weight
            scales = p.scales
            biases = p.biases
        }
    }

    private struct Plan: Sendable {
        let lease: Lease
        let width: Int
        let banks: [Bank]
        let launch: MLXFast.MLXFastKernel.Launch
    }

    /// One synchronous target forward owns this cursor. Reject repeated,
    /// replaced or out-of-order banks and stop at the first missed projection.
    struct Progress {
        private(set) var index = 0
        private var active = true

        mutating func accept(live: Bool, matched: Bool) -> Bool {
            guard active, live, index < 30, matched else {
                active = false
                return false
            }
            index += 1
            return true
        }

        mutating func finish(live: Bool) -> Int {
            defer { active = false }
            return active && live ? index : -1
        }
    }

    private final class Cursor: Qwen4GDN3Projection, @unchecked Sendable {
        let plan: Plan
        private var progress = Progress()

        init(_ plan: Plan) { self.plan = plan }

        func project(
            _ x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray
        ) -> MLXArray? {
            plan.lease.lock.withLock {
                let count = progress.index
                let matches = count < plan.banks.count &&
                    x.ndim == 3 && x.shape3 == (3, plan.width, 2048) && x.dtype == .bfloat16
                    && plan.banks[count].weight === weight && plan.banks[count].scales === scales
                    && plan.banks[count].biases === biases
                guard progress.accept(live: plan.lease.current, matched: matches)
                else { return nil }
                let values = plan.launch([x, weight, scales, biases])
                guard values.count == 1, let y = values.first, y.dtype == .bfloat16,
                    y.ndim == 3, y.shape3 == (3, plan.width, 12_352)
                else {
                    _ = progress.finish(live: false)
                    return nil
                }
                return y
            }
        }

        func finish() -> Int {
            plan.lease.lock.withLock {
                progress.finish(live: plan.lease.current)
            }
        }
    }

    func invalidate() {
        guard Qwen4ExpAffineQMV.gdn3Requested else { return }
        replaceOwner(nil)
    }

    private func replaceOwner(_ lease: Lease?) {
        lock.withLock {
            if let owner { owner.lock.withLock { owner.live = false } }
            plans.removeAll()
            owner = lease
        }
    }

    func withTarget<R>(
        _ inputs: MLXArray, capture: Bool, decode: Bool, eligible: Bool, _ body: () -> R
    ) -> R {
        guard eligible, inputs.ndim == 2, inputs.dtype == .int32,
            Self.accepts(batch: inputs.dim(0), width: inputs.dim(1), capture: capture, decode: decode),
            let plan = lock.withLock({ plans[inputs.dim(1)] })
        else { return Qwen4ExpAffineQMV.withGDN3(nil, body) }
        let cursor = Cursor(plan)
        let start = Self.trace ? DispatchTime.now().uptimeNanoseconds : 0
        let output = Qwen4ExpAffineQMV.withGDN3(cursor, body)
        let count = cursor.finish()
        if Self.trace {
            let end = DispatchTime.now().uptimeNanoseconds
            let line = "[qwen4-gdn3-v1] pid=\(ProcessInfo.processInfo.processIdentifier)"
                + " width=\(plan.width) banks=\(count) start=\(start) end=\(end)\n"
            try? FileHandle.standardError.write(contentsOf: Data(line.utf8))
        }
        return output
    }

    func prepare(
        _ layers: [Qwen4ExpDecoderLayer], _ c: Qwen4ExpTextConfiguration, exact: Bool
    ) {
        guard Qwen4ExpAffineQMV.gdn3Requested else { return }
        let lease = Lease()
        replaceOwner(lease)
        let e = Qwen4ExpEnvironment.snapshot
        var ready = [Int: Plan]()
        defer {
            let published = lock.withLock {
                guard owner === lease else { return false }
                plans = ready
                return true
            }
            if published, Self.trace {
                let text = "[qwen4-gdn3-v1] load pid=\(ProcessInfo.processInfo.processIdentifier)"
                    + " w1=\(ready[1] == nil ? 0 : 1) w2=\(ready[2] == nil ? 0 : 1)\n"
                try? FileHandle.standardError.write(contentsOf: Data(text.utf8))
            }
        }
        guard exact, Self.native(c), layers.count == 40,
            layers.allSatisfy({ $0.exactMultirow }),
            Device.defaultDevice().deviceType == .gpu, Qwen4ExpAffineQMM.isEnabled(),
            Qwen4ExpAffineQMV.isEnabled(), Qwen4ExpTileQMV.applies(modelType: c.modelType),
            Qwen4ExpStageRepeat.spec == nil, !Qwen4ExpDecodeProfile.evaluatingHooksArmed,
            Qwen4ExpDecodeProfile.dumpDirectory == nil
        else { return }
        let gpu = Qwen4ExpInexactOptIn.gpuName
        let arch = GPU.deviceInfo().architecture
        guard Self.allowed(1, e, gpu: gpu, arch: arch) else { return }
        let recurrent = layers.compactMap(\.linearAttn)
        guard recurrent.count == 30 else { return }
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        let probes = Qwen4ExpVerifyTile8.Probes()
        let valid = Qwen4ExpVerifyTile8.$probes.withValue(probes) {
            for layer in recurrent {
                let result = layer.qwen4PreCheckTiles()
                if result.failed != 0 { return false }
            }
            return true
        }
        let linears = probes.matching(k: 2048, n: 12_352)
        let banks = linears.compactMap { Bank($0) }
        guard valid, banks.count == 30, linears.count == 30,
            Set(linears.map { ObjectIdentifier($0.weight) }).count == 30
        else { return }
        for w in 1 ... 2 where Self.allowed(w, e, gpu: gpu, arch: arch) {
            guard let launch = Qwen4ExpVerifyTile8.prepareGDN3(width: w) else { continue }
            let plan = Plan(lease: lease, width: w, banks: banks, launch: launch)
            if Self.qualify(plan, linears, narrow: recurrent.map(\.qwen4NarrowTile)) { ready[w] = plan }
        }
    }

    private static func qualify(
        _ plan: Plan, _ linears: [QuantizedLinear], narrow: [Bool]
    ) -> Bool {
        let width = plan.width
        let result = try? withError { probe -> Bool in
            // Independent data for every bank. One strided view for parity
            // only, then three contiguous sets for the paired decision.
            let inputs = (0 ..< 4).map { i in
                linears.indices.map { j -> MLXArray in
                    let key = MLXRandom.key(UInt64(0x4730 + 256 * width + 32 * i + j))
                    let x = MLXRandom.normal([3, width, i == 0 ? 2049 : 2048], key: key)
                        .asType(.bfloat16)
                    return i == 0 ? x[0..., 0..., 1...] : x
                }
            }
            try checkedEval(inputs.flatMap { $0 })
            func graph(_ alternative: Bool, _ xs: [MLXArray]) throws -> [MLXArray] {
                let cursor = alternative ? Cursor(plan) : nil
                let outputs = Qwen4ExpAffineQMV.withGDN3(cursor) {
                    linears.indices.map { Qwen4ExpAffineQMM.apply(linears[$0], xs[$0], tile: true) }
                }
                if let cursor, cursor.finish() != 30 {
                    throw MLXError.caught("GDN3 incomplete calibration")
                }
                return outputs
            }
            for x in inputs {
                let stock = try graph(false, x)
                let trial = try graph(true, x)
                try probe.check()
                guard try Qwen4ExpExpertFront.matches(stock, trial) else { return false }
                for i in linears.indices {
                    let flat = x[i].reshaped([3 * width, 2048])
                    let rows = (0 ..< (3 * width)).map { j -> MLXArray in
                        let row = flat[j ..< (j + 1)].reshaped([1, 1, 2048])
                        if narrow[i], let y = Qwen4ExpNarrowProjection.apply(
                            linears[i], row, role: .inProjection)
                        {
                            return y
                        }
                        return Qwen4ExpAffineQMM.apply(linears[i], row, tile: true)
                    }
                    let expected = concatenated(rows, axis: 0).reshaped([3, width, 12_352])
                    guard try Qwen4ExpExpertFront.matches([expected], [trial[i]]) else { return false }
                }
            }
            // Rotate over every real layer in each timed graph. Include Swift
            // construction and require a clear margin before enabling a width.
            let won = try Qwen4ExpKernelChoice.preferAlternative(
                "GDN3 K2048 N12352 TC\(3 * width)", outputs: 30, trials: 10, cutoff: 0.97
            ) { alternative, index in try graph(alternative, inputs[index + 1]) }
            try probe.check()
            return won
        }
        return result == true
    }
}
