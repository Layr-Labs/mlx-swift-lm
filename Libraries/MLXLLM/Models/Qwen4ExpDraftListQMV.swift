// Copyright © 2026 Eigen Labs / Darkbloom.
// The 4-bit dot product follows MLX's affine qmv_fast_impl in quantized.h
// (Copyright © 2023-2024 Apple Inc., MIT).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Single-row projections from the assistant's existing immutable Q4 bank.
/// Supports fused single-pass QMV + argmax/online-softmax
/// (`DARKBLOOM_QWEN4_DRAFT_LIST_FUSED=0` disables) and fused single-TG Top-K +
/// exact 6-bit head rescore (`DARKBLOOM_QWEN4_DRAFT_RESCORE_FUSED=0|force`),
/// bit-checked and raced against the incumbent path at load.
struct Qwen4ExpDraftListQMV {
    typealias Low = Qwen4ExpInlineMTPAssistant.DraftHeadRows
    private typealias Projection = (prefix: MLXArray, tail: MLXArray?)
    private typealias Pick = (token: MLXArray, confidence: MLXArray?)

    static let fusedEnabled = Qwen4ExpWave6Gates.optIn("DARKBLOOM_QWEN4_DRAFT_LIST_FUSED")
    static let qmvOptEnabled = Qwen4ExpWave6Gates.optIn("DARKBLOOM_QWEN4_DRAFT_LIST_QMV_OPT")

    private static let rescoreFusedMode: String = {
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_DRAFT_RESCORE_FUSED"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }()
    static let rescoreFusedEnabled = Qwen4ExpWave6Gates.optIn("DARKBLOOM_QWEN4_DRAFT_RESCORE_FUSED")
    static let rescoreFusedForced = rescoreFusedEnabled && (rescoreFusedMode == "force")

    enum PanelMode { case off, auto, force }
    private static func switchMode(_ key: String) -> PanelMode {
        let raw = (Qwen4ExpEnvironment.snapshot[key] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["2", "force"].contains(raw) { return .force }
        return ["1", "true", "on", "yes", "auto", "race"].contains(raw) ? .auto : .off
    }
    static let rescorePanelMode: PanelMode = switchMode("DARKBLOOM_QWEN4_DRAFT_RESCORE_PANEL")
    static let rescoreFastMode: PanelMode = switchMode("DARKBLOOM_QWEN4_DRAFT_RESCORE_FAST")

    enum RescoreConfMode: String {
        case stock = "stock"
        case flipP4 = "flip_p4"
        case minP6 = "min_p6"
        case minP4P6 = "min_p4_p6"
        case nan = "nan"

        var suffix: String {
            switch self {
            case .stock: return ""
            case .flipP4: return "_fp4"
            case .minP6: return "_mp6"
            case .minP4P6: return "_mp46"
            case .nan: return "_nan"
            }
        }
        var needsP4: Bool { self == .flipP4 || self == .minP4P6 }
    }

    static let rescoreConfMode: RescoreConfMode = {
        let raw = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_RESCORE_CONF"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return RescoreConfMode(rawValue: raw)
            ?? (Qwen4ExpWave6Gates.optIn("DARKBLOOM_QWEN4_RESCORE_CONF_FLIPP4") ? .flipP4 : .stock)
    }()

    static let rescoreTilesOverride: Int = {
        let v = Int((Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_DRAFT_RESCORE_TILES"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)) ?? 0
        return [1, 2, 8].contains(v) ? v : 0
    }()

    private struct Mode: Hashable {
        let tail: Bool
        let confidence: Bool
    }

    private struct HeadBank {
        let weight, scales, biases: MLXArray
        let vocab: Int
    }

    private struct FusedPlan {
        let partial, finish: MLXFast.MLXFastKernel.Launch
        var rescore: MLXFast.MLXFastKernel.Launch?
        var fastRescore = false
        let confidence, panel: Bool
        let tiles: Int
        var selfCand: Bool { tiles < 8 }

        func run(_ x: MLXArray, bank: Bank, prefixWeight: MLXArray, factors: MLXArray?, panelArr: MLXArray?, entries: MLXArray?) -> Pick? {
            runWithCandidates(x, bank: bank, prefixWeight: prefixWeight, factors: factors, panelArr: panelArr, entries: entries)?.pick
        }

        private func runPartial(_ x: MLXArray, bank: Bank, prefixWeight: MLXArray, factors: MLXArray?, panelArr: MLXArray?, entries: MLXArray?) -> [MLXArray]? {
            let out: [MLXArray]?
            if panel {
                guard let panelArr else { return nil }
                out = try? withError { entries != nil ? partial([x, panelArr, bank.weight, bank.scales, bank.biases, entries!]) : partial([x, panelArr]) }
            } else {
                guard let factors else { return nil }
                out = try? withError { entries != nil ? partial([x, bank.weight, factors, bank.scales, bank.biases, entries!]) : partial([x, prefixWeight, factors]) }
            }
            let expected = (confidence ? 3 : 2) + (selfCand ? 0 : 2)
            guard let out, out.count == expected else { return nil }
            return out
        }

        func runWithCandidates(_ x: MLXArray, bank: Bank, prefixWeight: MLXArray, factors: MLXArray?, panelArr: MLXArray?, entries: MLXArray?) -> (pick: Pick, candidatePeak: MLXArray, candidateBest: MLXArray)? {
            guard let partialOut = runPartial(x, bank: bank, prefixWeight: prefixWeight, factors: factors, panelArr: panelArr, entries: entries) else { return nil }
            let base = confidence ? 3 : 2
            var ins = Array(partialOut.prefix(base))
            if let entries { ins.append(entries) }
            let out = try? withError { finish(ins) }
            guard let out, out.count == (confidence ? 2 : 1) else { return nil }
            return ((out[0], confidence ? out[1] : nil), selfCand ? partialOut[0] : partialOut[base], selfCand ? partialOut[1] : partialOut[base + 1])
        }

        func runRescored(_ x: MLXArray, bank: Bank, prefixWeight: MLXArray, factors: MLXArray?, panelArr: MLXArray?, entries: MLXArray?, head: HeadBank) -> Pick? {
            guard let rescore, let partialOut = runPartial(x, bank: bank, prefixWeight: prefixWeight, factors: factors, panelArr: panelArr, entries: entries) else { return nil }
            var ins: [MLXArray] = [x] + partialOut
            if selfCand { ins.append(contentsOf: [partialOut[0], partialOut[1]]) }
            ins.append(contentsOf: [head.weight, head.scales, head.biases])
            if let entries { ins.append(entries) }
            let out = try? withError { rescore(ins) }
            guard let out, out.count == (confidence ? 2 : 1) else { return nil }
            return (out[0], confidence ? out[1] : nil)
        }
    }

    private let stream: StreamOrDevice
    private let bank: Bank
    private let prefixWeight: MLXArray
    private var factors: MLXArray?
    private var panel: MLXArray?
    private let rescoreHead: HeadBank?
    private let rescoreK: Int
    private var launches = [Mode: MLXFast.MLXFastKernel.Launch]()
    private var fusedPlans = [Mode: FusedPlan]()
    private var rescorePlans = [Mode: FusedPlan]()

    func apply(_ x: MLXArray, entries: MLXArray?, confidence: Bool)
        -> (token: MLXArray, confidence: MLXArray?)?
    {
        let mode = Mode(tail: entries != nil, confidence: confidence)
        guard stream == .default,
            Device.defaultDevice().deviceType == .gpu,
            x.dtype == .bfloat16, x.ndim == 3, x.shape3 == (1, 1, 2048),
            entries == nil || (entries?.dtype == .int32 && entries?.shape == [65])
        else { return nil }
        if let fused = fusedPlans[mode] {
            return fused.run(
                x, bank: bank, prefixWeight: prefixWeight, factors: factors,
                panelArr: panel, entries: entries)
        }
        guard let launch = launches[mode], let p = project(launch, x, entries) else { return nil }
        return Qwen4ExpDraftListPick.apply(
            p.prefix, tail: p.tail, entries: entries, confidence: confidence)
    }

    /// The fused single-pass pick plus the per-SIMD-group best candidates
    /// (`candidatePeak`, `candidateBest` in the partial kernel's encoding:
    /// `0x80000000 | column` for a finite winner, the column for a NaN, and
    /// `0xffffffff` for none). Nil when the fused plan did not win at load;
    /// callers then keep the existing unfused path.
    func applyWithCandidates(_ x: MLXArray, entries: MLXArray?, confidence: Bool)
        -> (token: MLXArray, confidence: MLXArray?, candidatePeak: MLXArray, candidateBest: MLXArray)?
    {
        let mode = Mode(tail: entries != nil, confidence: confidence)
        guard stream == .default,
            Device.defaultDevice().deviceType == .gpu,
            x.dtype == .bfloat16, x.ndim == 3, x.shape3 == (1, 1, 2048),
            entries == nil || (entries?.dtype == .int32 && entries?.shape == [65]),
            let fused = fusedPlans[mode],
            let result = fused.runWithCandidates(
                x, bank: bank, prefixWeight: prefixWeight, factors: factors,
                panelArr: panel, entries: entries)
        else { return nil }
        return (
            result.pick.token, result.pick.confidence, result.candidatePeak,
            result.candidateBest
        )
    }

    /// Single-TG fused finish + Top-K + exact 6-bit pinned-head rescore.
    func applyRescored(
        _ x: MLXArray, entries: MLXArray?, confidence: Bool, k: Int
    ) -> (token: MLXArray, confidence: MLXArray?)? {
        guard k > 0, k == rescoreK, let rescoreHead, stream == .default,
            Device.defaultDevice().deviceType == .gpu,
            x.dtype == .bfloat16, x.ndim == 3, x.shape3 == (1, 1, 2048),
            entries == nil || (entries?.dtype == .int32 && entries?.shape == [65]),
            let plan = rescorePlans[Mode(tail: entries != nil, confidence: confidence)]
        else { return nil }
        return plan.runRescored(
            x, bank: bank, prefixWeight: prefixWeight, factors: factors,
            panelArr: panel, entries: entries, head: rescoreHead)
    }

    private func project(
        _ launch: MLXFast.MLXFastKernel.Launch, _ x: MLXArray, _ entries: MLXArray?
    ) -> Projection? {
        guard let factors else { return nil }
        let outputs = try? withError {
            if let entries {
                return launch([x, bank.weight, factors, bank.scales, bank.biases, entries])
            }
            return launch([x, prefixWeight, factors])
        }
        guard let outputs, outputs.count == (entries == nil ? 1 : 2),
            outputs[0].dtype == .bfloat16, outputs[0].ndim == 3,
            outputs[0].shape3 == (1, 1, 49_152),
            entries == nil
                || (outputs[1].dtype == .bfloat16 && outputs[1].ndim == 3
                    && outputs[1].shape3 == (1, 1, 64))
        else { return nil }
        return (outputs[0], entries == nil ? nil : outputs[1])
    }

    static func prepare(
        _ low: Low, confidenceGate: Bool = true,
        rescoreHead: QuantizedLinear? = nil, rescoreK: Int = 0
    ) -> Self? {
        guard Qwen4ExpDraftListPick.enabled,
            Qwen4ExpInlineMTPAssistant.enabledUnlessOff("DARKBLOOM_QWEN4_MTP_LIST_QMV"),
            Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpInlineMTPAssistant.draftHeadGroupSize == 64,
            low.bits == 4,
            low.rows == 151_680 || low.rows == Qwen4ExpInlineMTPAssistant.qwen4ControlTokenStart,
            low.weight.dtype == .uint32,
            low.weight.shape == [low.rows, 256], low.scales.dtype == .bfloat16,
            low.scales.shape == [low.rows, 32], let biases = low.biases,
            biases.dtype == .bfloat16, biases.shape == low.scales.shape
        else { return nil }

        let verifiedHead: HeadBank? = {
            guard rescoreFusedEnabled, rescoreK > 0, rescoreK <= 64,
                let h = rescoreHead, h.bias == nil, h.mode == .affine, h.bits == 6,
                h.groupSize == 64, h.weight.dtype == .uint32, h.weight.ndim == 2,
                h.weight.dim(0) > 49_152, h.weight.dim(1) == 384,
                h.scales.dtype == .bfloat16, h.scales.shape == [h.weight.dim(0), 32],
                let hb = h.biases, hb.dtype == .bfloat16, hb.shape == h.scales.shape
            else { return nil }
            return HeadBank(
                weight: h.weight, scales: h.scales, biases: hb,
                vocab: h.weight.dim(0))
        }()

        return try? withError { error -> Self? in
            let prefix = Bank(
                weight: low.weight[0 ..< 49_152], scales: low.scales[0 ..< 49_152],
                biases: biases[0 ..< 49_152])
            // One uint4 per group of four adjacent rows. Preserve both BF16 bit patterns.
            let pairs = stacked([prefix.scales, prefix.biases], axis: 2).view(dtype: .uint32)
                .reshaped(12_288, 4, 32).transposed(0, 2, 1).contiguous()
            var panelArr: MLXArray? = nil
            if fusedEnabled && rescorePanelMode != .off {
                // Coalesced 128-B panel: [12288 rowGroups, 4 k-passes, 72 uint4 (8 sb + 32 raw01 + 32 raw23), 4 u32].
                let wPanel = prefix.weight.reshaped(12_288, 2, 2, 4, 32, 2)
                    .transposed(0, 3, 1, 4, 2, 5).reshaped(12_288, 4, 64, 4)
                panelArr = concatenated([pairs.reshaped(12_288, 4, 8, 4), wPanel], axis: 2).contiguous()
            }
            try error.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            if let p = panelArr {
                try checkedEval([pairs, p])
                if p.dtype != .uint32 || p.shape != [12_288, 4, 72, 4] { panelArr = nil }
            } else {
                try checkedEval(pairs)
            }
            guard pairs.dtype == .uint32, pairs.shape == [12_288, 32, 4] else { return nil }
            let bank = Bank(weight: low.weight, scales: low.scales, biases: biases)
            var plan = Self(
                stream: .default, bank: bank, prefixWeight: prefix.weight, factors: pairs,
                panel: panelArr, rescoreHead: verifiedHead,
                rescoreK: verifiedHead != nil ? rescoreK : 0)
            for listed in [true, false] {
                let launch = makeLaunch(listed: listed, maxRow: low.rows - 1)
                try error.check()
                var probes = [Probe]()
                for (i, scale) in [Float(0.5), 4, 0.01].enumerated() {
                    let x =
                        (MLXRandom.normal(
                            [1, 1, 2048], key: MLXRandom.key(UInt64(0x5144_0000 + i)))
                        * scale).asType(.bfloat16)
                    let probe = Probe(
                        x: x, bank: bank, count: listed ? [1, 11, 64][i] : 0)
                    try error.check()
                    let stock = probe.stock(prefix)
                    try error.check()
                    guard let result = plan.project(launch, x, probe.entries),
                        try probe.check(stock, result)
                    else {
                        FileHandle.standardError.write(
                            Data("[qwen4-mtp-list-qmv] self-check failed, using stock QMV\n".utf8))
                        return nil
                    }
                    probes.append(probe)
                }

                // Both paths start with ready views and tail gathers. Include graph
                // construction, both projections, selection and the optional gate.
                for confidence in [false, true] where !confidence || confidenceGate {
                    let mode = Mode(tail: listed, confidence: confidence)
                    plan.launches[mode] = launch
                    let faster = try Qwen4ExpKernelChoice.preferAlternative(
                        "draft Q4 tail=\(listed) confidence=\(confidence)",
                        outputs: confidence ? 2 : 1
                    ) { alternative, i in
                        let probe = probes[i]
                        let pick: Pick?
                        if alternative {
                            pick = plan.apply(
                                probe.x, entries: probe.entries, confidence: confidence)
                            try error.check()
                        } else {
                            let p = probe.stock(prefix)
                            try error.check()
                            pick = Qwen4ExpDraftListPick.apply(
                                p.prefix, tail: p.tail, entries: probe.entries,
                                confidence: confidence)
                        }
                        guard let pick else { return [] }
                        return [pick.token] + [pick.confidence].compactMap { $0 }
                    }
                    try error.check()
                    if !faster { plan.launches[mode] = nil }
                }

                let stagedEnabled = Qwen4ExpInlineMTPAssistant.enabledUnlessOff(
                    "DARKBLOOM_QWEN4_MTP_LIST_QMV_STAGED")
                if stagedEnabled,
                    let staged = try? withError({ probeErr -> MLXFast.MLXFastKernel.Launch? in
                        let cand = makeStagedLaunch(listed: listed, maxRow: low.rows - 1)
                        try probeErr.check()
                        for probe in probes {
                            let stock = probe.stock(prefix)
                            try probeErr.check()
                            guard let result = plan.project(cand, probe.x, probe.entries),
                                try probe.check(stock, result)
                            else { return nil }
                        }
                        return cand
                    })
                {
                    for confidence in [false, true] where !confidence || confidenceGate {
                        let mode = Mode(tail: listed, confidence: confidence)
                        let incumbent = plan.launches[mode]
                        var trialPlan = plan
                        trialPlan.launches[mode] = staged
                        let label = "draft Q4 staged tail=\(listed) confidence=\(confidence) vs "
                            + (incumbent != nil ? "unstaged" : "stock")
                        let won = try Qwen4ExpKernelChoice.preferAlternative(
                            label, outputs: confidence ? 2 : 1
                        ) { alternative, i in
                            let probe = probes[i]
                            let pick: Pick?
                            if alternative {
                                pick = trialPlan.apply(
                                    probe.x, entries: probe.entries, confidence: confidence)
                                try error.check()
                            } else if incumbent != nil {
                                pick = plan.apply(
                                    probe.x, entries: probe.entries, confidence: confidence)
                                try error.check()
                            } else {
                                let p = probe.stock(prefix)
                                try error.check()
                                pick = Qwen4ExpDraftListPick.apply(
                                    p.prefix, tail: p.tail, entries: probe.entries,
                                    confidence: confidence)
                            }
                            guard let pick else { return [] }
                            return [pick.token] + [pick.confidence].compactMap { $0 }
                        }
                        try error.check()
                        if won { plan.launches[mode] = staged }
                    }
                }

                if fusedEnabled {
                    var edgeProbes = probes
                    edgeProbes.append(
                        Probe(
                            x: MLXArray.zeros([1, 1, 2048], dtype: .bfloat16),
                            bank: bank, count: listed ? 11 : 0))
                    var nanVals = [Float](repeating: 0, count: 2048)
                    nanVals[0] = .nan
                    edgeProbes.append(
                        Probe(
                            x: MLXArray(nanVals, [1, 1, 2048]).asType(.bfloat16),
                            bank: bank, count: listed ? 1 : 0))
                    try error.check()
                    let edgeStocks = edgeProbes.map { $0.stock(prefix) }
                    try error.check()
                    for confidence in [false, true] where !confidence || confidenceGate {
                        guard
                            let cand = try? withError({ probeErr -> FusedPlan? in
                                let built = makeFusedPlan(
                                    listed: listed, confidence: confidence, maxRow: low.rows - 1)
                                try probeErr.check()
                                for (probe, stock) in zip(edgeProbes, edgeStocks) {
                                    guard
                                        let alt = built.run(
                                            probe.x, bank: bank, prefixWeight: prefix.weight,
                                            factors: pairs, panelArr: nil, entries: probe.entries),
                                        try probe.checkFused(stock, alt: alt, confidence: confidence)
                                    else { return nil }
                                }
                                return built
                            })
                        else {
                            FileHandle.standardError.write(
                                Data(
                                    "[qwen4-draft-list-fused] self-check failed tail=\(listed) confidence=\(confidence), keeping incumbent\n"
                                        .utf8))
                            continue
                        }
                        let mode = Mode(tail: listed, confidence: confidence)
                        let incumbent = plan.launches[mode]
                        var trialPlan = plan
                        trialPlan.fusedPlans[mode] = cand
                        let label = "draft Q4 fused tail=\(listed) confidence=\(confidence) vs "
                            + (incumbent != nil ? "custom" : "stock")
                        let won = try Qwen4ExpKernelChoice.preferAlternative(
                            label, outputs: confidence ? 2 : 1
                        ) { alternative, i in
                            let probe = probes[i]
                            let pick: Pick?
                            if alternative {
                                pick = trialPlan.apply(
                                    probe.x, entries: probe.entries, confidence: confidence)
                                try error.check()
                            } else if incumbent != nil {
                                pick = plan.apply(
                                    probe.x, entries: probe.entries, confidence: confidence)
                                try error.check()
                            } else {
                                let p = probe.stock(prefix)
                                try error.check()
                                pick = Qwen4ExpDraftListPick.apply(
                                    p.prefix, tail: p.tail, entries: probe.entries,
                                    confidence: confidence)
                            }
                            guard let pick else { return [] }
                            return [pick.token] + [pick.confidence].compactMap { $0 }
                        }
                        try error.check()
                        if won { plan.fusedPlans[mode] = cand }
                        if rescoreK == 0, let pArr = panelArr,
                            let pCand = try? withError({ probeErr -> FusedPlan? in
                                let built = makeFusedPlan(listed: listed, confidence: confidence, maxRow: low.rows - 1, tiles: 1, panel: true)
                                try probeErr.check()
                                for (probe, stock) in zip(edgeProbes, edgeStocks) {
                                    guard let alt = built.run(probe.x, bank: bank, prefixWeight: prefix.weight, factors: pairs, panelArr: pArr, entries: probe.entries),
                                        try probe.checkFused(stock, alt: alt, confidence: confidence)
                                    else { return nil }
                                }
                                return built
                            })
                        {
                            var pTrial = plan; pTrial.fusedPlans[mode] = pCand
                            let pWon = try (rescorePanelMode == .force) || Qwen4ExpKernelChoice.preferAlternative(
                                "draft Q4 fused panel t1 tail=\(listed) confidence=\(confidence)",
                                outputs: confidence ? 2 : 1, trials: 16, cutoff: 0.985) { alt, i in
                                let probe = probes[i]; let pick: Pick?
                                if alt { pick = pTrial.apply(probe.x, entries: probe.entries, confidence: confidence); try error.check() }
                                else if plan.fusedPlans[mode] != nil || plan.launches[mode] != nil { pick = plan.apply(probe.x, entries: probe.entries, confidence: confidence); try error.check() }
                                else { let p = probe.stock(prefix); try error.check(); pick = Qwen4ExpDraftListPick.apply(p.prefix, tail: p.tail, entries: probe.entries, confidence: confidence) }
                                guard let pick else { return [] }
                                return [pick.token] + [pick.confidence].compactMap { $0 }
                            }
                            try error.check()
                            if pWon { plan.fusedPlans[mode] = pCand }
                        }
                        if let headBank = verifiedHead, rescoreK > 0,
                            let rescorePlan = try prepareRescoreBest(
                                cand8: cand, listed: listed, confidence: confidence,
                                maxRow: low.rows - 1, k: rescoreK, bank: bank, prefix: prefix,
                                factors: pairs, panelArr: panelArr, head: headBank, probes: probes,
                                edgeProbes: edgeProbes, edgeStocks: edgeStocks)
                        {
                            try error.check()
                            plan.rescorePlans[mode] = rescorePlan
                        }
                    }
                }
            }
            let usesPanel = plan.fusedPlans.values.contains(where: \.panel) || plan.rescorePlans.values.contains(where: \.panel)
            let usesFactors = !plan.launches.isEmpty || plan.fusedPlans.values.contains(where: { !$0.panel }) || plan.rescorePlans.values.contains(where: { !$0.panel })
            if !usesPanel { plan.panel = nil }
            if !usesFactors { plan.factors = nil }
            return (plan.launches.isEmpty && plan.fusedPlans.isEmpty && plan.rescorePlans.isEmpty) ? nil : plan
        }
    }

    private struct Bank {
        let weight, scales, biases: MLXArray
        func project(_ x: MLXArray) -> MLXArray {
            quantizedMM(x, weight, scales: scales, biases: biases, transpose: true, groupSize: 64, bits: 4, mode: .affine)
        }
    }

    private struct Probe {
        let x: MLXArray
        let entries: MLXArray?
        let tail: Bank?

        init(x: MLXArray, bank: Bank, count: Int) {
            self.x = x
            guard count > 0 else {
                entries = nil
                tail = nil
                return
            }
            var ids = [Int32]()
            ids.reserveCapacity(64)
            let span = bank.weight.dim(0) - 49_153
            let denom = max(1, count - 1)
            for i in 0 ..< 64 {
                ids.append(Int32(49_152 + min(i, count - 1) * span / denom))
            }
            let values = MLXArray([Int32(count)] + ids)
            let index = values[1...]
            entries = values
            tail = Bank(
                weight: take(bank.weight, index, axis: 0),
                scales: take(bank.scales, index, axis: 0),
                biases: take(bank.biases, index, axis: 0))
        }

        func stock(_ prefix: Bank) -> Projection {
            (prefix.project(x), tail?.project(x))
        }

        func checkFused(_ stock: Projection, alt: Pick, confidence: Bool) throws -> Bool {
            guard
                let ref = Qwen4ExpDraftListPick.apply(
                    stock.prefix, tail: stock.tail, entries: entries, confidence: confidence)
            else { return false }
            let toEval = [ref.token, alt.token] + [ref.confidence, alt.confidence].compactMap { $0 }
            try checkedEval(toEval)
            guard ref.token.item(Int32.self) == alt.token.item(Int32.self) else { return false }
            if confidence {
                guard let refP = ref.confidence?.item(Float.self),
                    let altP = alt.confidence?.item(Float.self)
                else { return false }
                if refP.isNaN || altP.isNaN {
                    guard refP.isNaN && altP.isNaN else { return false }
                } else {
                    let tol = max(Float(1e-8), 1e-5 * max(abs(refP), abs(altP)))
                    guard refP.isFinite && altP.isFinite && abs(refP - altP) <= tol else {
                        return false
                    }
                }
            }
            return true
        }

        func check(_ a: Projection, _ b: Projection) throws -> Bool {
            let lhs = [a.prefix] + [a.tail].compactMap { $0 }
            let rhs = [b.prefix] + [b.tail].compactMap { $0 }
            guard lhs.count == rhs.count else { return false }
            for (p, q) in zip(lhs, rhs) {
                guard p.shape == q.shape, p.dtype == q.dtype else { return false }
                let same = all(p.view(dtype: .uint16) .== q.view(dtype: .uint16))
                try checkedEval(same)
                guard same.item(Bool.self) else { return false }
            }
            for gate in [false, true] {
                guard
                    let ref = Qwen4ExpDraftListPick.apply(
                        a.prefix, tail: a.tail, entries: entries, confidence: gate),
                    let alt = Qwen4ExpDraftListPick.apply(
                        b.prefix, tail: b.tail, entries: entries, confidence: gate)
                else { return false }
                let scores = [ref.confidence, alt.confidence].compactMap { $0 }
                guard scores.count == (gate ? 2 : 0) else { return false }
                try checkedEval([ref.token, alt.token] + scores)
                guard ref.token.item(Int32.self) == alt.token.item(Int32.self),
                    ref.confidence?.item(Float.self).bitPattern
                        == alt.confidence?.item(Float.self).bitPattern
                else { return false }
            }
            return true
        }
    }

    private static func fusedParts(listed: Bool, tiles: Int) -> Int {
        49_152 / (tiles * 32) + (listed ? (tiles == 1 ? 2 : 1) : 0)
    }

    private static func makeFusedPlan(
        listed: Bool, confidence: Bool, maxRow: Int, tiles: Int = 8, panel: Bool = false
    ) -> FusedPlan {
        let parts = fusedParts(listed: listed, tiles: tiles), selfCand = tiles < 8
        let magic = Qwen4ExpMagicDecodeExt.draftList
        let body = Qwen4ExpMagicDecodeExt.draftListText(
            fusedPartialSource(listed: listed, confidence: confidence, tiles: tiles, panel: panel),
            on: magic)
        let sfx = (panel ? "_panel" : "") + (tiles == 8 ? "" : "_t\(tiles)")
            + (listed ? "_tail" : "") + (confidence ? "_gate" : "")
        let inNames = panel
            ? (["x", "panel"] + (listed ? ["w", "scales", "biases", "entries"] : []))
            : (["x", "w", "pairs"] + (listed ? ["scales", "biases", "entries"] : []))
        let outNames = (confidence ? ["out_peak", "out_best", "out_sum"] : ["out_peak", "out_best"])
            + (selfCand ? [] : ["cand_peak", "cand_best"])
        let outShapes = (confidence ? [[parts], [parts], [parts]] : [[parts], [parts]])
            + (selfCand ? [] : [[parts * 8], [parts * 8]])
        let outDTypes: [DType] = (confidence ? [.float32, .uint32, .float32] : [.float32, .uint32])
            + (selfCand ? [] : [.float32, .uint32])
        let partial = MLXFast.metalKernel(
            name: "qwen4_draft_list_q4_fused\(sfx)",
            inputNames: inNames,
            outputNames: outNames, source: body,
            header: magic ? Qwen4ExpMagicDecodeExt.function : "", ensureRowContiguous: true
        ).prepare(
            template: [("T", DType.bfloat16), ("MAX_ROW", maxRow), ("PREFIX", 49_152), ("TILES_PER_TG", tiles)],
            grid: (32, 8, parts), threadGroup: (32, 8, 1),
            outputShapes: outShapes, outputDTypes: outDTypes)
        let finishSfx = (tiles == 8 ? "" : "_t\(tiles)") + (listed ? "_tail" : "") + (confidence ? "_gate" : "")
        let finish = MLXFast.metalKernel(
            name: "qwen4_draft_list_fused_finish\(finishSfx)",
            inputNames: ["out_peak", "out_best"] + (confidence ? ["out_sum"] : []) + (listed ? ["entries"] : []),
            outputNames: confidence ? ["token", "probability"] : ["token"],
            source: fusedFinishSource(listed: listed, confidence: confidence)
        ).prepare(
            template: listed ? [("PARTS", parts), ("PREFIX", 49_152)] : [("PARTS", parts)],
            grid: (32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: confidence ? [[1], [1]] : [[1]],
            outputDTypes: confidence ? [.int32, .float32] : [.int32])
        return FusedPlan(
            partial: partial, finish: finish, rescore: nil, confidence: confidence,
            panel: panel, tiles: tiles)
    }

    private static func prepareRescoreBest(
        cand8: FusedPlan, listed: Bool, confidence: Bool, maxRow: Int, k: Int,
        bank: Bank, prefix: Bank, factors: MLXArray, panelArr: MLXArray?, head: HeadBank,
        probes: [Probe], edgeProbes: [Probe], edgeStocks: [Projection]
    ) throws -> FusedPlan? {
        let confMode = confidence ? rescoreConfMode : .stock
        let candidates: [(Int, Bool)]
        if rescorePanelMode == .force, panelArr != nil {
            candidates = [(rescoreTilesOverride == 2 ? 2 : 1, true)]
        } else if rescoreTilesOverride > 0 {
            candidates = [(rescoreTilesOverride, false)]
                + (rescorePanelMode != .off && panelArr != nil && rescoreTilesOverride < 8 ? [(rescoreTilesOverride, true)] : [])
        } else {
            candidates = [(8, false), (1, false)] + (rescorePanelMode != .off && panelArr != nil ? [(1, true)] : [])
        }
        func checkRescore(_ trial: FusedPlan, base: FusedPlan) throws -> Bool {
            for p in edgeProbes {
                guard let ref = referenceRescore(x: p.x, fused: base, bank: bank, prefixWeight: prefix.weight, factors: factors, panelArr: panelArr, entries: p.entries, head: head, k: k),
                    let alt = trial.runRescored(p.x, bank: bank, prefixWeight: prefix.weight, factors: factors, panelArr: panelArr, entries: p.entries, head: head)
                else { return false }
                try checkedEval([ref.token, ref.fusedToken, alt.token] + [ref.confidence, alt.confidence].compactMap { $0 })
                let refTok = ref.token.item(Int32.self)
                if refTok != alt.token.item(Int32.self) { return false }
                if confidence {
                    guard let rp = ref.confidence?.item(Float.self), let ap = alt.confidence?.item(Float.self) else { return false }
                    let flipped = refTok != ref.fusedToken.item(Int32.self)
                    let close = (rp.isNaN && ap.isNaN) || (!rp.isNaN && !ap.isNaN && (
                        !base.selfCand ? rp.bitPattern == ap.bitPattern
                        : (rp.isFinite && ap.isFinite && abs(rp - ap) <= max(Float(1e-8), 1e-5 * max(abs(rp), abs(ap))))))
                    let cOk: Bool
                    switch confMode {
                    case .stock: cOk = close
                    case .flipP4: cOk = (!flipped || rp.isNaN) ? close : (ap.isFinite && ap >= 0 && ap <= 0.5 + 1e-5 && ap <= rp + 1e-5)
                    case .minP6: cOk = rp.isNaN ? ap.isNaN : (ap.isFinite && ap >= 0 && ap <= rp + 1e-5)
                    case .minP4P6: cOk = rp.isNaN ? ap.isNaN : (ap.isFinite && ap >= 0 && ap <= rp + 1e-5 && (!flipped || ap <= 0.5 + 1e-5))
                    case .nan: cOk = flipped ? ap.isNaN : close
                    }
                    if !cOk { return false }
                }
            }
            return true
        }
        var best: FusedPlan? = nil
        var rescoreLaunches = [Int: MLXFast.MLXFastKernel.Launch]()
        for (tiles, usePanel) in candidates {
            var baseCand = cand8
            if tiles != 8 || usePanel {
                let built = makeFusedPlan(listed: listed, confidence: confidence, maxRow: maxRow, tiles: tiles, panel: usePanel)
                var baseOk = true
                for (probe, stock) in zip(edgeProbes, edgeStocks) where baseOk {
                    guard let alt = built.run(probe.x, bank: bank, prefixWeight: prefix.weight, factors: factors, panelArr: panelArr, entries: probe.entries),
                        try probe.checkFused(stock, alt: alt, confidence: confidence)
                    else { baseOk = false; break }
                }
                guard baseOk else {
                    FileHandle.standardError.write(Data("[qwen4-draft-rescore-fused] base self-check failed tail=\(listed) confidence=\(confidence) tiles=\(tiles) panel=\(usePanel)\n".utf8))
                    continue
                }
                baseCand = built
            }
            let launch = rescoreLaunches[tiles] ?? {
                let b = makeRescoreLaunch(listed: listed, confidence: confidence, vocab: head.vocab, k: k, tiles: tiles, confMode: confMode, fast: false)
                rescoreLaunches[tiles] = b; return b
            }()
            var trial = baseCand; trial.rescore = launch
            guard try checkRescore(trial, base: baseCand) else {
                FileHandle.standardError.write(Data("[qwen4-draft-rescore-fused] self-check failed tail=\(listed) confidence=\(confidence) k=\(k) tiles=\(tiles) panel=\(usePanel) conf=\(confMode.rawValue)\n".utf8))
                continue
            }
            let inc = best
            let label = "draft Q4 rescore fused \(usePanel ? "panel_t" : "t")\(tiles)\(inc.map { " vs \($0.panel ? "panel_t" : "t")\($0.tiles)" } ?? "") tail=\(listed) confidence=\(confidence) k=\(k)"
            let forceWin = (rescorePanelMode == .force && usePanel) || (rescoreFusedForced && inc == nil)
            let won = try forceWin || Qwen4ExpKernelChoice.preferAlternative(label, outputs: confidence ? 2 : 1, trials: 16, cutoff: usePanel ? 0.985 : 0.99) { alt, i in
                let p = probes[i]; let pick: Pick?
                if alt { pick = trial.runRescored(p.x, bank: bank, prefixWeight: prefix.weight, factors: factors, panelArr: panelArr, entries: p.entries, head: head) }
                else if let inc { pick = inc.runRescored(p.x, bank: bank, prefixWeight: prefix.weight, factors: factors, panelArr: panelArr, entries: p.entries, head: head) }
                else if let r = referenceRescore(x: p.x, fused: cand8, bank: bank, prefixWeight: prefix.weight, factors: factors, panelArr: nil, entries: p.entries, head: head, k: k) { pick = (r.token, r.confidence) }
                else { pick = nil }
                guard let pick else { return [] }
                return pick.confidence != nil ? [pick.token, pick.confidence!] : [pick.token]
            }
            if won { best = trial }
        }
        if let cur = best, rescoreFastMode != .off, k <= (qmvOptEnabled ? 64 : 16) {
            var fastTrial = cur
            fastTrial.rescore = makeRescoreLaunch(
                listed: listed, confidence: confidence, vocab: head.vocab,
                k: k, tiles: cur.tiles, confMode: confMode, fast: true)
            fastTrial.fastRescore = true
            if try checkRescore(fastTrial, base: cur) {
                let fLabel = "draft Q4 rescore v2 \(cur.panel ? "panel_t" : "t")\(cur.tiles) tail=\(listed) confidence=\(confidence) k=\(k)"
                let fWon = try (rescoreFastMode == .force) || Qwen4ExpKernelChoice.preferAlternative(
                    fLabel, outputs: confidence ? 2 : 1, trials: 16, cutoff: 0.99) { alt, i in
                    let p = probes[i]
                    let pick = (alt ? fastTrial : cur).runRescored(
                        p.x, bank: bank, prefixWeight: prefix.weight, factors: factors,
                        panelArr: panelArr, entries: p.entries, head: head)
                    guard let pick else { return [] }
                    return pick.confidence != nil ? [pick.token, pick.confidence!] : [pick.token]
                }
                if fWon { best = fastTrial }
            } else {
                FileHandle.standardError.write(Data("[qwen4-draft-rescore-fused] v2 self-check failed tail=\(listed) confidence=\(confidence) k=\(k) tiles=\(cur.tiles)\n".utf8))
            }
        }
        if let w = best {
            FileHandle.standardError.write(
                Data("[qwen4-draft-rescore-fused] active tail=\(listed) confidence=\(confidence) k=\(k) tiles=\(w.tiles) panel=\(w.panel) fast=\(w.fastRescore) conf=\(confMode.rawValue)\n".utf8))
        }
        return best
    }

    private static func referenceRescore(
        x: MLXArray, fused: FusedPlan, bank: Bank, prefixWeight: MLXArray, factors: MLXArray,
        panelArr: MLXArray?, entries: MLXArray?, head: HeadBank, k: Int
    ) -> (token: MLXArray, confidence: MLXArray?, fusedToken: MLXArray)? {
        guard
            let r = fused.runWithCandidates(
                x, bank: bank, prefixWeight: prefixWeight, factors: factors,
                panelArr: panelArr, entries: entries)
        else { return nil }
        let n = r.candidatePeak.size
        guard n > 0, k > 0, r.candidateBest.size == n else { return nil }
        let peaks = MLX.where(r.candidateBest .!= MLXArray(UInt32.max), r.candidatePeak, MLXArray(-Float.infinity))
        let tk = min(k, n)
        let cols = take(r.candidateBest, argPartition(-peaks, kth: tk - 1)[0 ..< tk]) & MLXArray(UInt32(0x7fff_ffff))
        let topIDs: MLXArray
        if let entries {
            let isP = cols .< MLXArray(UInt32(49_152))
            let ti = MLX.where(isP, MLXArray(UInt32(0)), cols - UInt32(49_152) + UInt32(1))
            let st = MLX.where(ti .< MLXArray(UInt32(entries.size)), ti, MLXArray(UInt32(0)))
            topIDs = MLX.where(isP, cols, take(entries, st.asType(.int32))).asType(.int32)
        } else {
            topIDs = cols.asType(.int32)
        }
        let ids = concatenated([r.pick.token.reshaped([1]).asType(.int32), topIDs], axis: 0)
        let exact = quantizedMM(
            x.reshaped([1, -1]), take(head.weight, ids, axis: 0),
            scales: take(head.scales, ids, axis: 0), biases: take(head.biases, ids, axis: 0),
            transpose: true, groupSize: 64, bits: 6, mode: .affine)
        return (
            take(ids, argMax(exact.reshaped([-1]), axis: 0)).reshaped([1]),
            r.pick.confidence, r.pick.token
        )
    }

    private static func makeRescoreLaunch(
        listed: Bool, confidence: Bool, vocab: Int, k: Int, tiles: Int,
        confMode: RescoreConfMode, fast: Bool = false
    ) -> MLXFast.MLXFastKernel.Launch {
        let parts = fusedParts(listed: listed, tiles: tiles), selfCand = tiles < 8
        let sfx = (fast ? "_v2" : "") + (tiles == 8 ? "" : "_t\(tiles)")
            + (listed ? "_tail" : "") + (confidence ? "_gate" + confMode.suffix : "")
        let ins = ["x", "out_peak", "out_best"] + (confidence ? ["out_sum"] : [])
            + ["cand_peak", "cand_best", "head_w", "head_s", "head_b"] + (listed ? ["entries"] : [])
        return MLXFast.metalKernel(
            name: "qwen4_draft_rescore_fused\(sfx)", inputNames: ins,
            outputNames: confidence ? ["token", "probability"] : ["token"],
            source: fast
                ? rescoreFusedFastSource(listed: listed, confidence: confidence, confMode: confMode, selfCand: selfCand)
                : rescoreFusedSource(listed: listed, confidence: confidence, confMode: confMode, selfCand: selfCand),
            header: fast ? Qwen4ExpMagicDecodeExt.function : "",
            ensureRowContiguous: true
        ).prepare(
            template: [("T", DType.bfloat16), ("PARTS", parts), ("N_CAND", selfCand ? parts : parts * 8),
                       ("PREFIX", 49_152), ("VOCAB", vocab), ("K", k)],
            grid: (32, 8, 1), threadGroup: (32, 8, 1),
            outputShapes: confidence ? [[1], [1]] : [[1]],
            outputDTypes: confidence ? [.int32, .float32] : [.int32])
    }

    private static func mapColExpr(_ col: String, dest: String, listed: Bool) -> String {
        listed
            ? "const uint ti = 1u + \(col) - uint(PREFIX); \(dest) = \(col) < uint(PREFIX) ? int(\(col)) : (ti < 65u ? entries[ti] : entries[0]);"
            : "\(dest) = int(\(col));"
    }

    private static func probFinalExpr(saveState: Bool, savePeak0: Bool) -> String {
        let write = saveState
            ? "tg_peak = peak; tg_lse = lse; tg_win_enc = winner; tg_p4 = metal::precise::exp(rowMax - lse);"
                + (savePeak0 ? " cand_p4[0] = peak;" : "")
            : "probability[0] = metal::precise::exp(rowMax - lse);"
        return "if (lane == 0u) { const float lse = metal::isinf(peak) ? peak : metal::log(sum) + peak; const float rowMax = winner < 0x80000000u ? metal::numeric_limits<float>::quiet_NaN() : (peak == -metal::numeric_limits<float>::max() ? -metal::numeric_limits<float>::infinity() : peak); \(write) }"
    }

    private static func rescoreProbTail(_ confMode: RescoreConfMode, customConf: Bool) -> String {
        guard customConf else { return "" }
        let p4Flip = """
          if (bi > 0u && tg_win_enc >= 0x80000000u && tg_peak > -metal::numeric_limits<float>::max()
              && !metal::isinf(tg_peak) && metal::isfinite(tg_lse)) {
            prob = metal::precise::exp(uniq_p4[bi] - tg_lse);
          }
        """
        let p6Bound = """
          if (!metal::isnan(bv) && tg_win_enc >= 0x80000000u) {
            float l6s = 0.0f;
            for (uint i = 0u; i < nu; ++i) {
              const float v = cand_scores[i];
              l6s += (v == bv) ? 1.0f : metal::precise::exp(v - bv);
            }
            prob = metal::min(prob, 1.0f / l6s);
          }
        """
        switch confMode {
        case .stock: return ""
        case .flipP4: return "  float prob = tg_p4;\n\(p4Flip)  probability[0] = prob;"
        case .minP6: return "  float prob = tg_p4;\n\(p6Bound)  probability[0] = prob;"
        case .minP4P6: return "  float prob = tg_p4;\n\(p4Flip)\(p6Bound)  probability[0] = prob;"
        case .nan: return "  probability[0] = bi == 0u ? tg_p4 : metal::numeric_limits<float>::quiet_NaN();"
        }
    }

    /// 2-stage low-barrier rescore (`3` barriers for `!confidence` or `!selfCand`,
    /// `4` for `selfCand && confidence` vs `19-21` in v1) + 3 coalesced 128-bit
    /// `uint4` burst loads per SG into SG-private TGP + `qwen4_magic_u` 6-bit dot.
    private static func rescoreFusedFastSource(
        listed: Bool, confidence: Bool, confMode: RescoreConfMode, selfCand: Bool
    ) -> String {
        qmvOptEnabled
            ? rescoreFusedFastSourceOpt(
                listed: listed, confidence: confidence, confMode: confMode, selfCand: selfCand)
            : rescoreFusedFastSourceStock(
                listed: listed, confidence: confidence, confMode: confMode, selfCand: selfCand)
    }

    private static func rescoreFusedFastSourceStock(
        listed: Bool, confidence: Bool, confMode: RescoreConfMode, selfCand: Bool
    ) -> String {
        let customConf = confidence && confMode != .stock
        let trackP4 = customConf && confMode.needsP4
        let map0 = mapColExpr("c", dest: "cand_ids[0]", listed: listed)
        let mapK = mapColExpr("col", dest: "cand_ids[1u + iter]", listed: listed)
        let extraTG =
            (selfCand && confidence ? "alignas(16) threadgroup float tg_rs[8];\n" : "")
            + (customConf ? "alignas(16) threadgroup float tg_peak; alignas(16) threadgroup float tg_lse; alignas(16) threadgroup float tg_p4; alignas(16) threadgroup uint tg_win_enc;\n" : "")
            + (trackP4 ? "alignas(16) threadgroup float cand_p4[K + 1]; alignas(16) threadgroup float uniq_p4[K + 1];\n" : "")
        let saveP4K = trackP4 ? "cand_p4[1u + iter] = tv;" : ""
        let saveP4FB = trackP4 ? "cand_p4[1u + iter] = tg_peak;" : ""
        let copyP4 = trackP4 ? "uniq_p4[nu] = cand_p4[i];" : ""
        let probTail = rescoreProbTail(confMode, customConf: customConf)
        let preBarrier1: String
        let midFinish: String
        let sg0Finish: String
        if selfCand && !confidence {
            preBarrier1 = """
pk0 = simd_max(pk0);
uint win0 = 0xffffffffu;
_Pragma("clang loop unroll(full)")
for (uint e = 0u; e < MAX_E; ++e) {
  const uint b = lbest[e];
  if (b < 0x80000000u || (b != 0xffffffffu && lpk[e] == pk0)) win0 = metal::min(win0, b);
}
win0 = simd_min(win0);
if (lane == 0u) { tg_rv[sg] = pk0; tg_ri[sg] = win0; }
"""
            midFinish = ""
            sg0Finish = """
  const float p = lane < 8u ? tg_rv[lane] : -metal::numeric_limits<float>::max();
  const float peak = simd_max(p);
  uint c0 = 0xffffffffu;
  if (lane < 8u) { const uint b = tg_ri[lane]; if (b < 0x80000000u || (b != 0xffffffffu && p == peak)) c0 = b; }
  const uint winner = simd_min(c0);
  if (lane == 0u) { const uint c = winner & 0x7fffffffu; \(map0) }
"""
        } else if selfCand {
            preBarrier1 = "pk0 = simd_max(pk0); if (lane == 0u) tg_rv[sg] = pk0;"
            midFinish = """
const float peak = simd_max(lane < 8u ? tg_rv[lane] : -metal::numeric_limits<float>::max());
uint win0 = 0xffffffffu; float sm0 = 0.0f;
_Pragma("clang loop unroll(full)")
for (uint e = 0u; e < MAX_E; ++e) {
  const uint b = lbest[e];
  if (b < 0x80000000u || (b != 0xffffffffu && lpk[e] == peak)) win0 = metal::min(win0, b);
  const uint idx = tid + e * 256u;
  if (idx < uint(PARTS)) { const float s = out_sum[idx]; if (s > 0.0f) { const float p = lpk[e]; sm0 += p == peak ? s : s * metal::fast::exp(p - peak); } }
}
win0 = simd_min(win0); if (lane == 0u) tg_ri[sg] = win0;
sm0 = simd_sum(sm0); if (lane == 0u) tg_rs[sg] = sm0;
threadgroup_barrier(mem_flags::mem_threadgroup);
"""
            sg0Finish = """
  const uint winner = simd_min(lane < 8u ? tg_ri[lane] : 0xffffffffu);
  if (lane == 0u) { const uint c = winner & 0x7fffffffu; \(map0) }
  const float sum = simd_sum(lane < 8u ? tg_rs[lane] : 0.0f);
  \(probFinalExpr(saveState: customConf, savePeak0: trackP4))
"""
        } else {
            preBarrier1 = ""
            midFinish = ""
            sg0Finish = fusedFinishBody(
                dest: "cand_ids[0]", listed: listed, confidence: confidence,
                saveState: customConf, savePeak0: trackP4)
        }
        return """
constexpr uint MAX_E = (uint(N_CAND) + 255u) / 256u, SG_TK = 8u * uint(K), M_E = (SG_TK + 31u) / 32u;
alignas(16) threadgroup float tg_xt[8][8][32];
alignas(16) threadgroup float tg_sum[8][32];
alignas(16) threadgroup float tg_rv[8];
alignas(16) threadgroup float cand_scores[K + 1];
alignas(16) threadgroup float tg_tk_v[SG_TK];
alignas(16) threadgroup uint tg_tk_i[SG_TK];
alignas(16) threadgroup uint tg_tk_b[SG_TK];
alignas(16) threadgroup uint tg_ri[8];
alignas(16) threadgroup uint tg_nu;
alignas(16) threadgroup int cand_ids[K + 1];
alignas(16) threadgroup int uniq_ids[K + 1];
alignas(16) threadgroup uint4 tg_w[8][96];
alignas(16) threadgroup T tg_s[8][32];
alignas(16) threadgroup T tg_b[8][32];
\(extraTG)const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = sg * 32u + lane;
{
  const device T* xp = x + sg * 256u + lane * 8u;
  float sum = 0.0f, xt[8];
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 8; i += 4) {
    const float x0 = float(xp[i]), x1 = float(xp[i+1]), x2 = float(xp[i+2]), x3 = float(xp[i+3]);
    sum += x0 + x1 + x2 + x3;
    xt[i] = x0; xt[i+1] = x1 / 64.0f; xt[i+2] = x2 / 16.0f; xt[i+3] = x3 / 4.0f;
  }
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 8; ++i) tg_xt[sg][i][lane] = xt[i];
  tg_sum[sg][lane] = sum;
}
float lpk[MAX_E]; uint lbest[MAX_E], amask = 0u;\(selfCand ? " float pk0 = -metal::numeric_limits<float>::max();" : "")
_Pragma("clang loop unroll(full)")
for (uint e = 0u; e < MAX_E; ++e) {
  const uint idx = tid + e * 256u, b = idx < uint(N_CAND) ? cand_best[idx] : 0xffffffffu;
  const float pv = b != 0xffffffffu ? cand_peak[idx] : -INFINITY;
  lbest[e] = b; lpk[e] = pv;
  if (b != 0xffffffffu) { amask |= (1u << e);\(selfCand ? " pk0 = metal::max(pk0, pv);" : "") }
}
\(preBarrier1)
_Pragma("clang loop unroll(disable)")
for (uint iter = 0u; iter < uint(K); ++iter) {
  float tv = -INFINITY; uint ti = 0xffffffffu, tb = 0xffffffffu, ts = MAX_E;
  _Pragma("clang loop unroll(full)")
  for (uint e = 0u; e < MAX_E; ++e) {
    if ((amask & (1u << e)) != 0u) {
      const float v = lpk[e]; const uint idx = tid + e * 256u;
      if (ti == 0xffffffffu || v > tv || (v == tv && idx < ti)) { tv = v; ti = idx; tb = lbest[e]; ts = e; }
    }
  }
  const float smx = simd_max(tv);
  const uint si = simd_min((ti != 0xffffffffu && tv == smx) ? ti : 0xffffffffu);
  if (ti == si && si != 0xffffffffu) {
    tg_tk_v[sg * uint(K) + iter] = tv; tg_tk_i[sg * uint(K) + iter] = si; tg_tk_b[sg * uint(K) + iter] = tb;
    amask &= ~(1u << ts);
  } else if (lane == 0u && si == 0xffffffffu) {
    tg_tk_v[sg * uint(K) + iter] = -INFINITY; tg_tk_i[sg * uint(K) + iter] = 0xffffffffu; tg_tk_b[sg * uint(K) + iter] = 0xffffffffu;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
\(midFinish)
if (sg == 0u) {
\(sg0Finish)
  float mv[M_E]; uint mi[M_E], mb[M_E], mmask = 0u;
  _Pragma("clang loop unroll(full)")
  for (uint e = 0u; e < M_E; ++e) {
    const uint pos = lane + e * 32u;
    const uint idx = pos < SG_TK ? tg_tk_i[pos] : 0xffffffffu;
    mv[e] = idx != 0xffffffffu ? tg_tk_v[pos] : -INFINITY;
    mi[e] = idx; mb[e] = idx != 0xffffffffu ? tg_tk_b[pos] : 0xffffffffu;
    if (idx != 0xffffffffu) mmask |= (1u << e);
  }
  _Pragma("clang loop unroll(disable)")
  for (uint iter = 0u; iter < uint(K); ++iter) {
    float tv = -INFINITY; uint ti = 0xffffffffu, tb = 0xffffffffu, ts = M_E;
    _Pragma("clang loop unroll(full)")
    for (uint e = 0u; e < M_E; ++e) {
      if ((mmask & (1u << e)) != 0u) {
        const float v = mv[e]; const uint idx = mi[e];
        if (ti == 0xffffffffu || v > tv || (v == tv && idx < ti)) { tv = v; ti = idx; tb = mb[e]; ts = e; }
      }
    }
    const float gmx = simd_max(tv);
    const uint gi = simd_min((ti != 0xffffffffu && tv == gmx) ? ti : 0xffffffffu);
    if (ti == gi && gi != 0xffffffffu) {
      const uint col = tb & 0x7fffffffu; \(mapK) \(saveP4K) mmask &= ~(1u << ts);
    } else if (lane == 0u && gi == 0xffffffffu) { cand_ids[1u + iter] = cand_ids[0]; \(saveP4FB) }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0u) {
    uint nu = 0u;
    for (uint i = 0u; i <= uint(K); ++i) {
      const int id = cand_ids[i]; bool dup = false;
      for (uint j = 0u; j < nu; ++j) if (uniq_ids[j] == id) { dup = true; break; }
      if (!dup) { \(copyP4) uniq_ids[nu++] = id; }
    }
    tg_nu = nu;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint nu = tg_nu;
for (uint ci = sg; ci < nu; ci += 8u) {
  const uint row = metal::min(uint(uniq_ids[ci]), uint(VOCAB) - 1u);
  const device uint4* wp = ((const device uint4*)head_w) + size_t(row) * 96u;
  const uint4 w0 = wp[lane], w1 = wp[32u + lane], w2 = wp[64u + lane];
  if (ci >= 8u) simdgroup_barrier(mem_flags::mem_threadgroup);
  tg_w[sg][lane] = w0; tg_w[sg][32u + lane] = w1; tg_w[sg][64u + lane] = w2;
  tg_s[sg][lane] = head_s[size_t(row) * 32u + lane];
  tg_b[sg][lane] = head_b[size_t(row) * 32u + lane];
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const threadgroup uint8_t* ws = ((const threadgroup uint8_t*)tg_w[sg]) + lane * 6u;
  const uint sidx = lane >> 3;
  float acc = 0.0f;
  _Pragma("clang loop unroll(disable)")
  for (uint k = 0u; k < 8u; ++k) {
    const threadgroup uint16_t* p = (const threadgroup uint16_t*)(ws + k * 192u);
    const uint a = p[0], b = p[1], c = p[2];
    const float x0 = tg_xt[k][0][lane], x1 = tg_xt[k][1][lane], x2 = tg_xt[k][2][lane], x3 = tg_xt[k][3][lane];
    const float x4 = tg_xt[k][4][lane], x5 = tg_xt[k][5][lane], x6 = tg_xt[k][6][lane], x7 = tg_xt[k][7][lane];
    float accum = 0.0f;
    accum += qwen4_magic_u(a & 0x3fu) * x0; accum += qwen4_magic_u(a & 0xc0u) * x1; accum += qwen4_magic_u((a >> 8) & 0x0fu) * (x1 * 256.0f);
    accum += qwen4_magic_u((a >> 8) & 0xf0u) * x2; accum += qwen4_magic_u(b & 0x03u) * (x2 * 256.0f); accum += qwen4_magic_u(b & 0xfcu) * x3;
    accum += qwen4_magic_u((b >> 8) & 0x3fu) * x4; accum += qwen4_magic_u((b >> 8) & 0xc0u) * x5; accum += qwen4_magic_u(c & 0x0fu) * (x5 * 256.0f);
    accum += qwen4_magic_u(c & 0xf0u) * x6; accum += qwen4_magic_u((c >> 8) & 0x03u) * (x6 * 256.0f); accum += qwen4_magic_u((c >> 8) & 0xfcu) * x7;
    acc += float(tg_s[sg][k * 4u + sidx]) * accum + tg_sum[k][lane] * float(tg_b[sg][k * 4u + sidx]);
  }
  const float score = float(T(simd_sum(acc)));
  if (lane == 0u) cand_scores[ci] = score;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u && lane == 0u) {
  float bv = cand_scores[0]; uint bi = 0u;
  for (uint i = 1u; i < nu; ++i) {
    const float v = cand_scores[i];
    if ((!metal::isnan(bv) && metal::isnan(v)) || v > bv) { bv = v; bi = i; }
  }
  token[0] = uniq_ids[bi];
\(probTail)
}
\(KernelScratch.clear("tg_xt tg_sum tg_rv cand_scores tg_tk_v tg_tk_i tg_tk_b tg_ri tg_nu cand_ids uniq_ids tg_w tg_s tg_b" + (selfCand && confidence ? " tg_rs" : "") + (customConf ? " tg_peak tg_lse tg_p4 tg_win_enc" : "") + (trackP4 ? " cand_p4 uniq_p4" : "")))
"""
    }

    private static func rescoreFusedFastSourceOpt(
        listed: Bool, confidence: Bool, confMode: RescoreConfMode, selfCand: Bool
    ) -> String {
        let customConf = confidence && confMode != .stock
        let trackP4 = customConf && confMode.needsP4
        let map0 = mapColExpr("c", dest: "cand_ids[0]", listed: listed)
        let mapK = mapColExpr("col", dest: "cand_ids[1u + iter]", listed: listed)
        let extraTG =
            (selfCand && confidence ? "alignas(16) threadgroup float tg_rs[8];\n" : "")
            + (customConf ? "alignas(16) threadgroup float tg_peak; alignas(16) threadgroup float tg_lse; alignas(16) threadgroup float tg_p4; alignas(16) threadgroup uint tg_win_enc;\n" : "")
            + (trackP4 ? "alignas(16) threadgroup float cand_p4[K + 1]; alignas(16) threadgroup float uniq_p4[K + 1];\n" : "")
        let saveP4K = trackP4 ? "cand_p4[1u + iter] = tv;" : ""
        let saveP4FB = trackP4 ? "cand_p4[1u + iter] = tg_peak;" : ""
        let copyP4 = trackP4 ? "uniq_p4[nu] = cand_p4[i];" : ""
        let probTail = rescoreProbTail(confMode, customConf: customConf)
        let preBarrier1: String
        let midFinish: String
        let sg0Finish: String
        if selfCand && !confidence {
            preBarrier1 = """
pk0 = simd_max(pk0);
uint win0 = 0xffffffffu;
_Pragma("clang loop unroll(full)")
for (uint e = 0u; e < MAX_E; ++e) {
  const uint b = lbest[e];
  if (b < 0x80000000u || (b != 0xffffffffu && lpk[e] == pk0)) win0 = metal::min(win0, b);
}
win0 = simd_min(win0);
if (lane == 0u) { tg_rv[sg] = pk0; tg_ri[sg] = win0; }
"""
            midFinish = ""
            sg0Finish = """
  const float p = lane < 8u ? tg_rv[lane] : -metal::numeric_limits<float>::max();
  const float peak = simd_max(p);
  uint c0 = 0xffffffffu;
  if (lane < 8u) { const uint b = tg_ri[lane]; if (b < 0x80000000u || (b != 0xffffffffu && p == peak)) c0 = b; }
  const uint winner = simd_min(c0);
  if (lane == 0u) { const uint c = winner & 0x7fffffffu; \(map0) }
"""
        } else if selfCand {
            preBarrier1 = "pk0 = simd_max(pk0); if (lane == 0u) tg_rv[sg] = pk0;"
            midFinish = """
const float peak = simd_max(lane < 8u ? tg_rv[lane] : -metal::numeric_limits<float>::max());
uint win0 = 0xffffffffu; float sm0 = 0.0f;
_Pragma("clang loop unroll(full)")
for (uint e = 0u; e < MAX_E; ++e) {
  const uint b = lbest[e];
  if (b < 0x80000000u || (b != 0xffffffffu && lpk[e] == peak)) win0 = metal::min(win0, b);
  const uint idx = tid + e * 256u;
  if (idx < uint(PARTS)) { const float s = out_sum[idx]; if (s > 0.0f) { const float p = lpk[e]; sm0 += p == peak ? s : s * metal::fast::exp(p - peak); } }
}
win0 = simd_min(win0); if (lane == 0u) tg_ri[sg] = win0;
sm0 = simd_sum(sm0); if (lane == 0u) tg_rs[sg] = sm0;
threadgroup_barrier(mem_flags::mem_threadgroup);
"""
            sg0Finish = """
  const uint winner = simd_min(lane < 8u ? tg_ri[lane] : 0xffffffffu);
  if (lane == 0u) { const uint c = winner & 0x7fffffffu; \(map0) }
  const float sum = simd_sum(lane < 8u ? tg_rs[lane] : 0.0f);
  \(probFinalExpr(saveState: customConf, savePeak0: trackP4))
"""
        } else {
            preBarrier1 = ""
            midFinish = ""
            sg0Finish = fusedFinishBody(
                dest: "cand_ids[0]", listed: listed, confidence: confidence,
                saveState: customConf, savePeak0: trackP4)
        }
        return """
constexpr uint MAX_E = (uint(N_CAND) + 255u) / 256u, SG_TK = 8u * uint(K);
static_assert(3u * SG_TK <= 8u * 96u * 4u, "tg_tk alias fits in tg_w (K <= 64)");
alignas(16) threadgroup float tg_xt[8][8][32];
alignas(16) threadgroup float tg_sum[8][32];
alignas(16) threadgroup float tg_rv[8];
alignas(16) threadgroup float cand_scores[K + 1];
alignas(16) threadgroup uint tg_ri[8];
alignas(16) threadgroup uint tg_nu;
alignas(16) threadgroup int cand_ids[K + 1];
alignas(16) threadgroup int uniq_ids[K + 1];
alignas(16) threadgroup uint4 tg_w[8][96];
alignas(16) threadgroup T tg_s[8][32];
alignas(16) threadgroup T tg_b[8][32];
\(extraTG)threadgroup float* tg_tk_v = (threadgroup float*)tg_w;
threadgroup uint* tg_tk_i = ((threadgroup uint*)tg_w) + SG_TK;
threadgroup uint* tg_tk_b = ((threadgroup uint*)tg_w) + 2u * SG_TK;
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = sg * 32u + lane;
{
  const device T* xp = x + sg * 256u + lane * 8u;
  float sum = 0.0f, xt[8];
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 8; i += 4) {
    const float x0 = float(xp[i]), x1 = float(xp[i+1]), x2 = float(xp[i+2]), x3 = float(xp[i+3]);
    sum += x0 + x1 + x2 + x3;
    xt[i] = x0; xt[i+1] = x1 / 64.0f; xt[i+2] = x2 / 16.0f; xt[i+3] = x3 / 4.0f;
  }
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 8; ++i) tg_xt[sg][i][lane] = xt[i];
  tg_sum[sg][lane] = sum;
}
float lpk[MAX_E]; uint lbest[MAX_E], amask = 0u;\(selfCand ? " float pk0 = -metal::numeric_limits<float>::max();" : "")
_Pragma("clang loop unroll(full)")
for (uint e = 0u; e < MAX_E; ++e) {
  const uint idx = tid + e * 256u, b = idx < uint(N_CAND) ? cand_best[idx] : 0xffffffffu;
  const float pv = b != 0xffffffffu ? cand_peak[idx] : -INFINITY;
  lbest[e] = b; lpk[e] = pv;
  if (b != 0xffffffffu) { amask |= (1u << e);\(selfCand ? " pk0 = metal::max(pk0, pv);" : "") }
}
\(preBarrier1)
_Pragma("clang loop unroll(disable)")
for (uint iter = 0u; iter < uint(K); ++iter) {
  float tv = -INFINITY; uint ti = 0xffffffffu, tb = 0xffffffffu, ts = MAX_E;
  _Pragma("clang loop unroll(full)")
  for (uint e = 0u; e < MAX_E; ++e) {
    if ((amask & (1u << e)) != 0u) {
      const float v = lpk[e]; const uint idx = tid + e * 256u;
      if (ti == 0xffffffffu || v > tv || (v == tv && idx < ti)) { tv = v; ti = idx; tb = lbest[e]; ts = e; }
    }
  }
  const float smx = simd_max(tv);
  const uint si = simd_min((ti != 0xffffffffu && tv == smx) ? ti : 0xffffffffu);
  if (ti == si && si != 0xffffffffu) {
    tg_tk_v[sg * uint(K) + iter] = tv; tg_tk_i[sg * uint(K) + iter] = si; tg_tk_b[sg * uint(K) + iter] = tb;
    amask &= ~(1u << ts);
  } else if (lane == 0u && si == 0xffffffffu) {
    tg_tk_v[sg * uint(K) + iter] = -INFINITY; tg_tk_i[sg * uint(K) + iter] = 0xffffffffu; tg_tk_b[sg * uint(K) + iter] = 0xffffffffu;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
\(midFinish)
if (sg == 0u) {
\(sg0Finish)
  // 8-way merge of the 8 per-SG sorted top-K lists (O(K), 4 scalar regs vs O(K*M_E) & 48 regs).
  uint ptr = 0u;
  float tv = -INFINITY;
  uint cur_i = 0xffffffffu, cur_b = 0xffffffffu;
  if (lane < 8u) {
    const uint pos = lane * uint(K);
    cur_i = tg_tk_i[pos];
    if (cur_i != 0xffffffffu) { tv = tg_tk_v[pos]; cur_b = tg_tk_b[pos]; }
  }
  _Pragma("clang loop unroll(disable)")
  for (uint iter = 0u; iter < uint(K); ++iter) {
    const float gmx = simd_max(tv);
    const uint gi = simd_min((cur_i != 0xffffffffu && tv == gmx) ? cur_i : 0xffffffffu);
    if (lane < 8u && cur_i == gi && gi != 0xffffffffu) {
      const uint col = cur_b & 0x7fffffffu; \(mapK) \(saveP4K)
      ptr += 1u;
      if (ptr < uint(K)) {
        const uint pos = lane * uint(K) + ptr;
        cur_i = tg_tk_i[pos];
        tv = cur_i != 0xffffffffu ? tg_tk_v[pos] : -INFINITY;
        cur_b = cur_i != 0xffffffffu ? tg_tk_b[pos] : 0xffffffffu;
      } else {
        tv = -INFINITY; cur_i = 0xffffffffu; cur_b = 0xffffffffu;
      }
    } else if (lane == 0u && gi == 0xffffffffu) { cand_ids[1u + iter] = cand_ids[0]; \(saveP4FB) }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  {
    uint nu = 0u;
    for (uint i = 0u; i <= uint(K); ++i) {
      const int id = cand_ids[i];
      uint hit = 0u;
      for (uint j = lane; j < nu; j += 32u) { if (uniq_ids[j] == id) hit = 1u; }
      if (simd_or(hit) == 0u) {
        if (lane == 0u) { \(copyP4) uniq_ids[nu] = id; }
        nu += 1u;
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    if (lane == 0u) tg_nu = nu;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint nu = tg_nu;
if (sg < nu) {
  const uint row0 = metal::min(uint(uniq_ids[sg]), uint(VOCAB) - 1u);
  const device uint4* wp0 = ((const device uint4*)head_w) + size_t(row0) * 96u;
  uint4 w0 = wp0[lane], w1 = wp0[32u + lane], w2 = wp0[64u + lane];
  T s_cur = head_s[size_t(row0) * 32u + lane];
  T b_cur = head_b[size_t(row0) * 32u + lane];
  for (uint ci = sg; ci < nu; ci += 8u) {
    tg_w[sg][lane] = w0; tg_w[sg][32u + lane] = w1; tg_w[sg][64u + lane] = w2;
    tg_s[sg][lane] = s_cur; tg_b[sg][lane] = b_cur;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const bool has_next = (ci + 8u < nu);
    if (has_next) {
      const uint nrow = metal::min(uint(uniq_ids[ci + 8u]), uint(VOCAB) - 1u);
      const device uint4* nwp = ((const device uint4*)head_w) + size_t(nrow) * 96u;
      w0 = nwp[lane]; w1 = nwp[32u + lane]; w2 = nwp[64u + lane];
      s_cur = head_s[size_t(nrow) * 32u + lane];
      b_cur = head_b[size_t(nrow) * 32u + lane];
    }
    const threadgroup uint8_t* ws = ((const threadgroup uint8_t*)tg_w[sg]) + lane * 6u;
    const uint sidx = lane >> 3;
    float acc = 0.0f;
    _Pragma("clang loop unroll(disable)")
    for (uint k = 0u; k < 8u; ++k) {
      const threadgroup uint16_t* p = (const threadgroup uint16_t*)(ws + k * 192u);
      const uint a = p[0], b = p[1], c = p[2];
      const float x0 = tg_xt[k][0][lane], x1 = tg_xt[k][1][lane], x2 = tg_xt[k][2][lane], x3 = tg_xt[k][3][lane];
      const float x4 = tg_xt[k][4][lane], x5 = tg_xt[k][5][lane], x6 = tg_xt[k][6][lane], x7 = tg_xt[k][7][lane];
      float accum = 0.0f;
      accum += qwen4_magic_u(a & 0x3fu) * x0; accum += qwen4_magic_u(a & 0xc0u) * x1; accum += qwen4_magic_u((a >> 8) & 0x0fu) * (x1 * 256.0f);
      accum += qwen4_magic_u((a >> 8) & 0xf0u) * x2; accum += qwen4_magic_u(b & 0x03u) * (x2 * 256.0f); accum += qwen4_magic_u(b & 0xfcu) * x3;
      accum += qwen4_magic_u((b >> 8) & 0x3fu) * x4; accum += qwen4_magic_u((b >> 8) & 0xc0u) * x5; accum += qwen4_magic_u(c & 0x0fu) * (x5 * 256.0f);
      accum += qwen4_magic_u(c & 0xf0u) * x6; accum += qwen4_magic_u((c >> 8) & 0x03u) * (x6 * 256.0f); accum += qwen4_magic_u((c >> 8) & 0xfcu) * x7;
      acc += float(tg_s[sg][k * 4u + sidx]) * accum + tg_sum[k][lane] * float(tg_b[sg][k * 4u + sidx]);
    }
    const float score = float(T(simd_sum(acc)));
    if (lane == 0u) cand_scores[ci] = score;
    if (has_next) simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u && lane == 0u) {
  float bv = cand_scores[0]; uint bi = 0u;
  for (uint i = 1u; i < nu; ++i) {
    const float v = cand_scores[i];
    if ((!metal::isnan(bv) && metal::isnan(v)) || v > bv) { bv = v; bi = i; }
  }
  token[0] = uniq_ids[bi];
\(probTail)
}
\(KernelScratch.clear("tg_xt tg_sum tg_rv cand_scores tg_ri tg_nu cand_ids uniq_ids tg_w tg_s tg_b" + (selfCand && confidence ? " tg_rs" : "") + (customConf ? " tg_peak tg_lse tg_p4 tg_win_enc" : "") + (trackP4 ? " cand_p4 uniq_p4" : "")))
"""
    }

    private static func rescoreFusedSource(
        listed: Bool, confidence: Bool, confMode: RescoreConfMode, selfCand: Bool
    ) -> String {
        let customConf = confidence && confMode != .stock
        let trackP4 = customConf && confMode.needsP4
        let map0 = mapColExpr("c", dest: "cand_ids[0]", listed: listed)
        let mapK = mapColExpr("col", dest: "cand_ids[1u + iter]", listed: listed)
        let finishBlock: String
        if selfCand {
            let sLoop = confidence
                ? "const uint idx = tid + e * 256u; if (idx < uint(PARTS)) { const float s = out_sum[idx]; if (s > 0.0f) { const float p = lpk[e]; sm0 += p == peak ? s : s * metal::fast::exp(p - peak); } }"
                : ""
            let sTail = confidence
                ? "const float sum = simd_sum(lane < 8u ? tg_rs[lane] : 0.0f);\n"
                    + probFinalExpr(saveState: customConf, savePeak0: trackP4) + "\n"
                : ""
            finishBlock = """
pk0 = simd_max(pk0); if (lane == 0u) tg_rv[sg] = pk0;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float peak = simd_max(lane < 8u ? tg_rv[lane] : -metal::numeric_limits<float>::max());
uint win0 = 0xffffffffu;\(confidence ? " float sm0 = 0.0f;" : "")
_Pragma("clang loop unroll(full)")
for (uint e = 0u; e < MAX_E; ++e) {
  const uint b = lbest[e];
  if (b < 0x80000000u || (b != 0xffffffffu && lpk[e] == peak)) win0 = metal::min(win0, b);
  \(sLoop)
}
win0 = simd_min(win0); if (lane == 0u) tg_ri[sg] = win0;
\(confidence ? "sm0 = simd_sum(sm0); if (lane == 0u) tg_rs[sg] = sm0;" : "")
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u) {
  const uint winner = simd_min(lane < 8u ? tg_ri[lane] : 0xffffffffu);
  if (lane == 0u) { const uint c = winner & 0x7fffffffu; \(map0) }
\(sTail)}
threadgroup_barrier(mem_flags::mem_threadgroup);
"""
        } else {
            let f0 = fusedFinishBody(
                dest: "cand_ids[0]", listed: listed, confidence: confidence,
                saveState: customConf, savePeak0: trackP4)
            finishBlock = "if (sg == 0u) {\n\(f0)\n}"
        }
        let loadCand = """
float lpk[MAX_E]; uint lbest[MAX_E], amask = 0u;\(selfCand ? " float pk0 = -metal::numeric_limits<float>::max();" : "")
_Pragma("clang loop unroll(full)")
for (uint e = 0u; e < MAX_E; ++e) {
  const uint idx = tid + e * 256u, b = idx < uint(N_CAND) ? cand_best[idx] : 0xffffffffu;
  const float pv = b != 0xffffffffu ? cand_peak[idx] : -INFINITY;
  lbest[e] = b; lpk[e] = pv;
  if (b != 0xffffffffu) { amask |= (1u << e);\(selfCand ? " pk0 = metal::max(pk0, pv);" : "") }
}
"""
        let finishAndLoad = loadCand + finishBlock
        let extraTG =
            (selfCand && confidence ? "alignas(16) threadgroup float tg_rs[8];\n" : "")
            + (customConf ? "alignas(16) threadgroup float tg_peak; alignas(16) threadgroup float tg_lse; alignas(16) threadgroup float tg_p4; alignas(16) threadgroup uint tg_win_enc;\n" : "")
            + (trackP4 ? "alignas(16) threadgroup float cand_p4[K + 1]; alignas(16) threadgroup float uniq_p4[K + 1];\n" : "")
        let saveP4K = trackP4 ? "cand_p4[1u + iter] = v;" : ""
        let saveP4FB = trackP4 ? "cand_p4[1u + iter] = tg_peak;" : ""
        let copyP4 = trackP4 ? "uniq_p4[nu] = cand_p4[i];" : ""
        let probTail = rescoreProbTail(confMode, customConf: customConf)
        return """
constexpr uint MAX_E = (uint(N_CAND) + 255u) / 256u;
alignas(16) threadgroup float tg_xt[8][8][32];
alignas(16) threadgroup float tg_sum[8][32];
alignas(16) threadgroup float tg_rv[8];
alignas(16) threadgroup float cand_scores[K + 1];
alignas(16) threadgroup uint tg_ri[8];
alignas(16) threadgroup uint tg_rb[8];
alignas(16) threadgroup uint tg_win;
alignas(16) threadgroup uint tg_nu;
alignas(16) threadgroup int cand_ids[K + 1];
alignas(16) threadgroup int uniq_ids[K + 1];
\(extraTG)const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = sg * 32u + lane;
{
  const device T* xp = x + sg * 256u + lane * 8u;
  float sum = 0.0f, xt[8];
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 8; i += 4) {
    const float x0 = float(xp[i]), x1 = float(xp[i+1]), x2 = float(xp[i+2]), x3 = float(xp[i+3]);
    sum += x0 + x1 + x2 + x3;
    xt[i] = x0; xt[i+1] = x1 / 64.0f; xt[i+2] = x2 / 16.0f; xt[i+3] = x3 / 4.0f;
  }
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 8; ++i) tg_xt[sg][i][lane] = xt[i];
  tg_sum[sg][lane] = sum;
}
\(finishAndLoad)
_Pragma("clang loop unroll(disable)")
for (uint iter = 0u; iter < uint(K); ++iter) {
  float tv = -INFINITY; uint ti = 0xffffffffu, tb = 0xffffffffu, ts = MAX_E;
  _Pragma("clang loop unroll(full)")
  for (uint e = 0u; e < MAX_E; ++e) {
    if ((amask & (1u << e)) != 0u) {
      const float v = lpk[e]; const uint idx = tid + e * 256u;
      if (ti == 0xffffffffu || v > tv || (v == tv && idx < ti)) { tv = v; ti = idx; tb = lbest[e]; ts = e; }
    }
  }
  const float smx = simd_max(tv);
  const uint si = simd_min((ti != 0xffffffffu && tv == smx) ? ti : 0xffffffffu);
  if (ti == si && si != 0xffffffffu) { tg_rv[sg] = tv; tg_ri[sg] = si; tg_rb[sg] = tb; }
  else if (lane == 0u && si == 0xffffffffu) { tg_rv[sg] = -INFINITY; tg_ri[sg] = 0xffffffffu; tg_rb[sg] = 0xffffffffu; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float v = lane < 8u ? tg_rv[lane] : -INFINITY;
    const uint idx = lane < 8u ? tg_ri[lane] : 0xffffffffu;
    const float gmx = simd_max(v);
    const uint gi = simd_min((idx != 0xffffffffu && v == gmx) ? idx : 0xffffffffu);
    if (lane < 8u && idx == gi && gi != 0xffffffffu) {
      const uint col = tg_rb[lane] & 0x7fffffffu; \(mapK) \(saveP4K) tg_win = gi;
    } else if (lane == 0u && gi == 0xffffffffu) { cand_ids[1u + iter] = cand_ids[0]; \(saveP4FB) tg_win = 0xffffffffu; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (ti == tg_win && ts < MAX_E) amask &= ~(1u << ts);
}
if (sg == 0u && lane == 0u) {
  uint nu = 0u;
  for (uint i = 0u; i <= uint(K); ++i) {
    const int id = cand_ids[i]; bool dup = false;
    for (uint j = 0u; j < nu; ++j) if (uniq_ids[j] == id) { dup = true; break; }
    if (!dup) { \(copyP4) uniq_ids[nu++] = id; }
  }
  tg_nu = nu;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint nu = tg_nu;
for (uint ci = sg; ci < nu; ci += 8u) {
  const uint row = metal::min(uint(uniq_ids[ci]), uint(VOCAB) - 1u);
  const device uint8_t* ws = ((const device uint8_t*)head_w) + size_t(row) * 1536u + lane * 6u;
  const device T* sl = head_s + size_t(row) * 32u + (lane >> 3);
  const device T* bl = head_b + size_t(row) * 32u + (lane >> 3);
  float acc = 0.0f;
  _Pragma("clang loop unroll(disable)")
  for (uint k = 0u; k < 8u; ++k) {
    const device uint16_t* p = (const device uint16_t*)(ws + k * 192u);
    const int a = p[0], b = p[1], c = p[2];
    const float x0 = tg_xt[k][0][lane], x1 = tg_xt[k][1][lane], x2 = tg_xt[k][2][lane], x3 = tg_xt[k][3][lane];
    const float x4 = tg_xt[k][4][lane], x5 = tg_xt[k][5][lane], x6 = tg_xt[k][6][lane], x7 = tg_xt[k][7][lane];
    float accum = 0.0f;
    accum += (a & 0x3f) * x0; accum += (a & 0xc0) * x1; accum += ((a >> 8) & 0x0f) * (x1 * 256.0f);
    accum += ((a >> 8) & 0xf0) * x2; accum += (b & 0x03) * (x2 * 256.0f); accum += (b & 0xfc) * x3;
    accum += ((b >> 8) & 0x3f) * x4; accum += ((b >> 8) & 0xc0) * x5; accum += (c & 0x0f) * (x5 * 256.0f);
    accum += (c & 0xf0) * x6; accum += ((c >> 8) & 0x03) * (x6 * 256.0f); accum += ((c >> 8) & 0xfc) * x7;
    acc += float(sl[k * 4u]) * accum + tg_sum[k][lane] * float(bl[k * 4u]);
  }
  const float score = float(T(simd_sum(acc)));
  if (lane == 0u) cand_scores[ci] = score;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u && lane == 0u) {
  float bv = cand_scores[0]; uint bi = 0u;
  for (uint i = 1u; i < nu; ++i) {
    const float v = cand_scores[i];
    if ((!metal::isnan(bv) && metal::isnan(v)) || v > bv) { bv = v; bi = i; }
  }
  token[0] = uniq_ids[bi];
\(probTail)
}
\(KernelScratch.clear("tg_xt tg_sum tg_rv cand_scores tg_ri tg_rb tg_win tg_nu cand_ids uniq_ids" + (selfCand && confidence ? " tg_rs" : "") + (customConf ? " tg_peak tg_lse tg_p4 tg_win_enc" : "") + (trackP4 ? " cand_p4 uniq_p4" : "")))
"""
    }

    private static let fusedDot4 = """
        float accum = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; ++i)
          accum += (xt[4*i] * (ws[i] & 0x000f) + xt[4*i+1] * (ws[i] & 0x00f0)
                + xt[4*i+2] * (ws[i] & 0x0f00) + xt[4*i+3] * (ws[i] & 0xf000));
        result[r] += s * accum + sum * b;
        """

    private static func fusedTileReduce(tailGuard: Bool, confidence: Bool) -> String {
        let g = tailGuard ? "if (off + r < cnt) " : ""
        let gate = confidence
            ? """
            if (sm > 0.0f && prev != pk) sm *= metal::fast::exp(prev - pk);
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < 4; ++r) { \(g)sm += metal::fast::exp(vals[r] - pk); }
            """ : ""
        return """
        float vals[4];
        _Pragma("clang loop unroll(full)")
        for (uint r = 0; r < 4; ++r) vals[r] = float(T(simd_sum(result[r])));
        if (lane == 0) {
          const float prev = pk;
          _Pragma("clang loop unroll(full)")
          for (uint r = 0; r < 4; ++r) {
            \(g){
              const float v = vals[r]; const uint c = base + r;
              if (col == 0xffffffffu) col = c;
              if (metal::isnan(v)) nanC = metal::min(nanC, c);
              if (pk < v) { pk = v; col = c; }
            }
          }
          \(gate)
        }
        """
    }

    private static func fusedPartialSource(
        listed: Bool, confidence: Bool, tiles: Int = 8, panel: Bool = false
    ) -> String {
        let tailLoopHead = tiles == 1
            ? "const uint off = (tgBase - uint(PREFIX)) + simd * 4u;\n          if (off < cnt) {"
            : "for (uint tile = 0; tile < 2u; ++tile) {\n            const uint off = tile * 32u + simd * 4u;\n            if (off >= cnt) break;"
        let tail = listed ? """
        } else {
          const uint cnt = uint(entries[0]);
          \(tailLoopHead)
            const uint base = uint(PREFIX) + off;
            uint4 rows;
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < 4; ++r) rows[r] = metal::min(uint(entries[1u + off + r]), uint(MAX_ROW));
            float result[4] = {};
            _Pragma("clang loop unroll(disable)")
            for (uint k = 0; k < 4; ++k) {
              const uint grp = k * 8u + lane / 4u;
              const float sum = tg_x[k][16][lane];
              float xt[16];
              _Pragma("clang loop unroll(full)")
              for (int i = 0; i < 16; ++i) xt[i] = tg_x[k][i][lane];
              _Pragma("clang loop unroll(disable)")
              for (uint r = 0; r < 4; ++r) {
                const ushort4 ws = as_type<ushort4>(uint2(*(const device packed_uint2*)(w + rows[r] * 256u + k * 64u + lane * 2u)));
                const uint idx = rows[r] * 32u + grp;
                const float s = float(scales[idx]), b = float(biases[idx]);
                \(fusedDot4)
              }
            }
            \(fusedTileReduce(tailGuard: true, confidence: confidence))
          }
        }
        """ : "}"
        let prefixCore = panel ? """
const device uint4* pBase = ((const device uint4*)panel) + size_t(base >> 2) * 288u;
float result[4] = {};
_Pragma("clang loop unroll(disable)")
for (uint k = 0; k < 4; ++k) {
  const device uint4* pK = pBase + k * 72u;
  const uint4 sb = pK[lane >> 2], raw01 = pK[8u + lane], raw23 = pK[40u + lane];
  const float sum = tg_x[k][16][lane]; float xt[16];
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 16; ++i) xt[i] = tg_x[k][i][lane];
  const uint2 raws[4] = { raw01.xy, raw01.zw, raw23.xy, raw23.zw };
  _Pragma("clang loop unroll(disable)")
  for (uint r = 0; r < 4; ++r) {
    const ushort4 ws = as_type<ushort4>(raws[r]);
    const ushort2 pair = as_type<ushort2>(sb[r]);
    const float s = float(as_type<T>(pair.x)), b = float(as_type<T>(pair.y));
    \(fusedDot4)
  }
}
""" : """
const device uint* wTile = w + base * 256u + lane * 2u;
const device uint4* pTile = ((const device uint4*)pairs) + (base / 4u) * 32u + (lane / 4u);
float result[4] = {};
_Pragma("clang loop unroll(disable)")
for (uint k = 0; k < 4; ++k) {
  const uint4 sb = pTile[k * 8u];
  const float sum = tg_x[k][16][lane]; float xt[16];
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 16; ++i) xt[i] = tg_x[k][i][lane];
  uint2 raw[4];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < 4; ++r) raw[r] = uint2(*(const device packed_uint2*)(wTile + r * 256u + k * 64u));
  _Pragma("clang loop unroll(disable)")
  for (uint r = 0; r < 4; ++r) {
    const ushort4 ws = as_type<ushort4>(raw[r]);
    const ushort2 pair = as_type<ushort2>(sb[r]);
    const float s = float(as_type<T>(pair.x)), b = float(as_type<T>(pair.y));
    \(fusedDot4)
  }
}
"""
        let prefixBody = tiles == 1
            ? "const uint base = tgBase + simd * 4u;\n\(prefixCore)\n\(fusedTileReduce(tailGuard: false, confidence: confidence))"
            : "for (uint tile = 0; tile < uint(TILES_PER_TG); ++tile) {\nconst uint base = tgBase + tile * 32u + simd * 4u;\n\(prefixCore)\n\(fusedTileReduce(tailGuard: false, confidence: confidence))\n}"
        let writeCand = tiles == 8
            ? "cand_peak[tgIdx * 8u + simd] = pk;\n          cand_best[tgIdx * 8u + simd] = best;"
            : ""
        let rSum = confidence
            ? "const float s = lane < 8u ? tg_sum[lane] : 0.0f;\nconst float tgSum = simd_sum(s > 0.0f ? (p == tgPeak ? s : s * metal::fast::exp(p - tgPeak)) : 0.0f);"
            : ""
        return """
        alignas(16) threadgroup float tg_x[4][17][32];
        alignas(16) threadgroup float tg_peak[8];
        alignas(16) threadgroup uint tg_best[8];
        \(confidence ? "alignas(16) threadgroup float tg_sum[8];" : "")
        const uint lane = thread_index_in_simdgroup, simd = simdgroup_index_in_threadgroup;
        if (simd < 4u) {
          const device T* v = x + simd * 512u + lane * 16u;
          float sum = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 16; i += 4) {
            sum += float(v[i]) + float(v[i+1]) + float(v[i+2]) + float(v[i+3]);
            tg_x[simd][i][lane] = float(v[i]); tg_x[simd][i+1][lane] = float(v[i+1]) / 16.0f;
            tg_x[simd][i+2][lane] = float(v[i+2]) / 256.0f; tg_x[simd][i+3][lane] = float(v[i+3]) / 4096.0f;
          }
          tg_x[simd][16][lane] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint tgIdx = threadgroup_position_in_grid.z, tgBase = tgIdx * (uint(TILES_PER_TG) * 32u);
        float pk = -metal::numeric_limits<float>::max();
        uint col = 0xffffffffu, nanC = 0xffffffffu;
        \(confidence ? "float sm = 0.0f;" : "")
        \(listed ? "if (tgBase < uint(PREFIX)) {" : "{")
          \(prefixBody)
        \(tail)
        if (lane == 0) {
          const uint best = metal::min(nanC, col != 0xffffffffu ? (0x80000000u | col) : 0xffffffffu);
          tg_peak[simd] = pk;
          tg_best[simd] = best;
          \(writeCand)
          \(confidence ? "tg_sum[simd] = sm;" : "")
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0) {
          const float p = lane < 8u ? tg_peak[lane] : -metal::numeric_limits<float>::max();
          const float tgPeak = simd_max(p);
          uint cand = 0xffffffffu;
          if (lane < 8u) {
            const uint b = tg_best[lane];
            if (b < 0x80000000u || (b != 0xffffffffu && p == tgPeak)) cand = b;
          }
          const uint tgBest = simd_min(cand);
          \(rSum)
          if (lane == 0) {
            out_peak[tgIdx] = tgPeak; out_best[tgIdx] = tgBest;
            \(confidence ? "out_sum[tgIdx] = tgSum;" : "")
          }
        }
        \(KernelScratch.clear("tg_x tg_peak tg_best" + (confidence ? " tg_sum" : "")))
        """
    }

    private static func fusedFinishBody(
        dest: String, listed: Bool, confidence: Bool,
        saveState: Bool = false, savePeak0: Bool = false
    ) -> String {
        let tok = mapColExpr("c", dest: dest, listed: listed)
        let conf = confidence ? """
        float sum = 0.0f;
        for (uint i = lane; i < uint(PARTS); i += 32u) {
          const float s = out_sum[i];
          if (s > 0.0f) { const float p = out_peak[i]; sum += p == peak ? s : s * metal::fast::exp(p - peak); }
        }
        sum = simd_sum(sum);
        \(probFinalExpr(saveState: saveState, savePeak0: savePeak0))
        """ : ""
        return """
        float peak = -metal::numeric_limits<float>::max();
        for (uint i = lane; i < uint(PARTS); i += 32u) peak = metal::max(peak, out_peak[i]);
        peak = simd_max(peak);
        uint winner = 0xffffffffu;
        for (uint i = lane; i < uint(PARTS); i += 32u) {
          const uint b = out_best[i];
          if (b < 0x80000000u || (b != 0xffffffffu && out_peak[i] == peak)) winner = metal::min(winner, b);
        }
        winner = simd_min(winner);
        if (lane == 0) { const uint c = winner & 0x7fffffffu; \(tok) }
        \(conf)
        """
    }

    private static func fusedFinishSource(listed: Bool, confidence: Bool) -> String {
        "const uint lane = thread_index_in_simdgroup;\n"
            + fusedFinishBody(dest: "token[0]", listed: listed, confidence: confidence)
    }

    private static func makeLaunch(listed: Bool, maxRow: Int) -> MLXFast.MLXFastKernel.Launch {
        let magic = Qwen4ExpMagicDecodeExt.draftList
        let source = Qwen4ExpMagicDecodeExt.draftListText([
            setup, listed ? selectRows : "", loop, listed ? listedFactors : prefixFactors, dot,
        ].joined(separator: "\n"), on: magic)
        let kernel = MLXFast.metalKernel(
            name: listed ? "qwen4_draft_list_q4_tail" : "qwen4_draft_list_q4",
            inputNames: ["x", "w", "pairs"] + (listed ? ["scales", "biases", "entries"] : []),
            outputNames: listed ? ["prefix", "tail"] : ["prefix"],
            source: source, header: magic ? Qwen4ExpMagicDecodeExt.function : "",
            ensureRowContiguous: true)
        return kernel.prepare(
            template: [("T", DType.bfloat16), ("MAX_ROW", maxRow)],
            grid: (32, 2, listed ? 6152 : 6144),
            threadGroup: (32, 2, 1),
            outputShapes: listed ? [[1, 1, 49_152], [1, 1, 64]] : [[1, 1, 49_152]],
            outputDTypes: listed ? [.bfloat16, .bfloat16] : [.bfloat16])
    }

    private static func makeStagedLaunch(listed: Bool, maxRow: Int) -> MLXFast.MLXFastKernel.Launch {
        let magic = Qwen4ExpMagicDecodeExt.draftList
        let source = Qwen4ExpMagicDecodeExt.draftListText([
            stagedSetup, listed ? selectRows : "", stagedLoop,
            listed ? listedFactors : prefixFactors, stagedDot,
        ].joined(separator: "\n"), on: magic)
        let kernel = MLXFast.metalKernel(
            name: listed ? "qwen4_draft_list_q4_tail_staged" : "qwen4_draft_list_q4_staged",
            inputNames: ["x", "w", "pairs"] + (listed ? ["scales", "biases", "entries"] : []),
            outputNames: listed ? ["prefix", "tail"] : ["prefix"],
            source: source, header: magic ? Qwen4ExpMagicDecodeExt.function : "",
            ensureRowContiguous: true)
        return kernel.prepare(
            template: [("T", DType.bfloat16), ("MAX_ROW", maxRow)],
            grid: (32, 8, listed ? 1538 : 1536),
            threadGroup: (32, 8, 1),
            outputShapes: listed ? [[1, 1, 49_152], [1, 1, 64]] : [[1, 1, 49_152]],
            outputDTypes: listed ? [.bfloat16, .bfloat16] : [.bfloat16])
    }

    private static let stagedSetup = """
        alignas(16) threadgroup float tg_x[4][17][32];
        const uint lane = thread_index_in_simdgroup;
        const uint simd = simdgroup_index_in_threadgroup;
        if (simd < 4u) {
          const device T* v = x + simd * 512 + lane * 16;
          float sum = 0;
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 16; i += 4) {
            sum += float(v[i]) + float(v[i + 1]) + float(v[i + 2]) + float(v[i + 3]);
            tg_x[simd][i][lane] = v[i];
            tg_x[simd][i + 1][lane] = v[i + 1] / 16.0f;
            tg_x[simd][i + 2][lane] = v[i + 2] / 256.0f;
            tg_x[simd][i + 3][lane] = v[i + 3] / 4096.0f;
          }
          tg_x[simd][16][lane] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint first = threadgroup_position_in_grid.z * 32 + simd * 4;
        uint4 rows = uint4(first, first + 1, first + 2, first + 3);
        device T* dst = prefix;
        uint offset = first;
        """

    private static let stagedLoop = """
        float result[4] = {};
        for (uint k = 0; k < 4; ++k) {
          const uint group = k * 8 + lane / 4;
        """

    private static let stagedDot = """
          const float sum = tg_x[k][16][lane];
          _Pragma("clang loop unroll(full)")
          for (uint r = 0; r < 4; ++r) {
            const uint wi = rows[r] * 256 + k * 64 + lane * 2;
            const ushort4 ws = as_type<ushort4>(uint2(*(const device packed_uint2*)(w + wi)));
            const ushort2 pair = as_type<ushort2>(sb[r]);
            const float s = float(as_type<T>(pair.x));
            const float b = float(as_type<T>(pair.y));
            float accum = 0;
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 4; ++i) {
              accum += (tg_x[k][4*i][lane] * (ws[i] & 0x000f)
                    + tg_x[k][4*i+1][lane] * (ws[i] & 0x00f0)
                    + tg_x[k][4*i+2][lane] * (ws[i] & 0x0f00)
                    + tg_x[k][4*i+3][lane] * (ws[i] & 0xf000));
            }
            result[r] += s * accum + sum * b;
          }
        }
        _Pragma("clang loop unroll(full)")
        for (uint r = 0; r < 4; ++r) {
          const float value = simd_sum(result[r]);
          if (lane == 0) dst[offset + r] = T(value);
        }
        \(KernelScratch.clear("tg_x"))
        """

    private static let setup = """
        const uint lane = thread_index_in_simdgroup;
        const uint first = threadgroup_position_in_grid.z * 8 + simdgroup_index_in_threadgroup * 4;
        uint4 rows = uint4(first, first + 1, first + 2, first + 3);
        device T* dst = prefix;
        uint offset = first;
        """

    private static let selectRows = """
        if (first >= 49152u) {
          dst = tail;
          offset -= 49152u;
          for (uint r = 0; r < 4; ++r) {
            rows[r] = metal::min(uint(entries[1 + offset + r]), uint(MAX_ROW));
          }
        }
        """

    private static let loop = """
        float result[4] = {};
        for (uint k = 0; k < 4; ++k) {
          const uint group = k * 8 + lane / 4;
        """

    private static let prefixFactors = """
          const uint4 sb = ((const device uint4*)pairs)[first / 4 * 32 + group];
        """

    private static let listedFactors = """
          uint4 sb;
          if (first < 49152u) {
            sb = ((const device uint4*)pairs)[first / 4 * 32 + group];
          } else {
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < 4; ++r) {
              const uint i = rows[r] * 32 + group;
              sb[r] = as_type<uint>(ushort2(as_type<ushort>(scales[i]), as_type<ushort>(biases[i])));
            }
          }
        """

    private static let dot = """
          const device T* v = x + k * 512 + lane * 16;
          float xt[16];
          float sum = 0;
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 16; i += 4) {
            sum += float(v[i]) + float(v[i + 1]) + float(v[i + 2]) + float(v[i + 3]);
            xt[i] = v[i];
            xt[i + 1] = v[i + 1] / 16.0f;
            xt[i + 2] = v[i + 2] / 256.0f;
            xt[i + 3] = v[i + 3] / 4096.0f;
          }
          _Pragma("clang loop unroll(full)")
          for (uint r = 0; r < 4; ++r) {
            const uint wi = rows[r] * 256 + k * 64 + lane * 2;
            const ushort4 ws = as_type<ushort4>(uint2(*(const device packed_uint2*)(w + wi)));
            const ushort2 pair = as_type<ushort2>(sb[r]);
            const float s = float(as_type<T>(pair.x));
            const float b = float(as_type<T>(pair.y));
            float accum = 0;
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 4; ++i) {
              accum += (xt[4*i] * (ws[i] & 0x000f) + xt[4*i+1] * (ws[i] & 0x00f0)
                    + xt[4*i+2] * (ws[i] & 0x0f00) + xt[4*i+3] * (ws[i] & 0xf000));
            }
            result[r] += s * accum + sum * b;
          }
        }
        _Pragma("clang loop unroll(full)")
        for (uint r = 0; r < 4; ++r) {
          const float value = simd_sum(result[r]);
          if (lane == 0) dst[offset + r] = T(value);
        }
        """
}
