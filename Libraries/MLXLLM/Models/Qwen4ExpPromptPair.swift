// Copyright © 2026 Eigen Labs.
//
// The last two pieces of a Qwen4 prompt read in one step
// (`DARKBLOOM_QWEN4_PROMPT_PAIR`, off by default). Reading a layer's 256 expert
// matrices costs the same for 200 rows as for 2,048, so a prompt of 2,049 to
// 4,096 tokens pays it twice. Here both pieces go through the model layer by
// layer: everything but the routed experts runs once a piece, with the launches
// that piece has alone, and the routed experts run once over the rows of both
// (`Qwen4ExpSparseMoePrefill.applyPair`). The recurrent state between the two
// pieces exists as in two steps, so its prefix checkpoint stays.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpPromptPair {
    static let flag = "DARKBLOOM_QWEN4_PROMPT_PAIR"
    static func requested(_ environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        environment[flag] == "1"
    }

    /// Set on models whose load check passed.
    final class Qualification: @unchecked Sendable {
        private let lock = NSLock()
        private var stream: StreamOrDevice?
        var passed: Bool { lock.withLock { stream == StreamOrDevice.default } }
        func set(_ ok: Bool) { lock.withLock { stream = ok ? StreamOrDevice.default : nil } }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var counts = (pairs: 0, joint: 0, apart: 0)
    /// Prompt pairs read, and their layers whose experts ran once and twice.
    static func snapshot() -> (pairs: Int, joint: Int, apart: Int) { lock.withLock { counts } }

    /// Logs the 1st, 2nd, 4th, 8th ... pair, so a server log shows it at work.
    static func record(rows: (Int, Int), joint: Int, apart: Int) {
        let count = lock.withLock { () -> Int in
            counts.pairs += 1
            counts.joint += joint
            counts.apart += apart
            return counts.pairs
        }
        guard count & (count - 1) == 0 else { return }
        log("\(count) prompt pairs, last \(rows.0) + \(rows.1) rows, experts once in \(joint) layers, twice in \(apart)")
    }

    private static func log(_ message: String) {
        FileHandle.standardError.write(Data("[qwen4-prompt-pair] \(message)\n".utf8))
    }

    /// A whole piece and second pieces from the shortest one served to a whole
    /// one, on the experts of the first, middle and last joint layer: both
    /// outputs against the block's own output for each piece, bit for bit.
    static func preCheck(_ layers: [Qwen4ExpDecoderLayer], into qualification: Qualification) {
        qualification.set(false)
        guard requested() else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        var checked = 0
        let ok =
            (try? withError { fault -> Bool in
                guard layers.count > 2, Device.defaultDevice().deviceType == .gpu else {
                    return false
                }
                let grid = CBv2PromptPieces.gridTokens
                for (index, layer) in [layers[0], layers[layers.count / 2], layers[layers.count - 2]]
                    .enumerated()
                {
                    for (step, rows) in [CBv2PromptPieces.minimumLastTokens, 407, 1025, grid]
                        .enumerated()
                    {
                        let key = UInt64(0x5050_0000 + index * 16 + step * 2)
                        let hidden = layer.mlpHyperConnection.hiddenSize
                        // The first half of the rows shares a direction, so some
                        // experts take many rows and most of the others few.
                        func window(_ rows: Int, _ key: UInt64) -> MLXArray {
                            let noise = MLXRandom.normal([1, rows, hidden], key: MLXRandom.key(key))
                            let common = MLXRandom.normal([1, 1, hidden], key: MLXRandom.key(7))
                            let share = (MLXArray(0 ..< rows) .< rows / 2).asType(.float32)
                                .reshaped([1, rows, 1])
                            return (noise * 0.7 + common * share).asType(.bfloat16)
                        }
                        let (first, second) = (window(grid, key), window(rows, key + 1))
                        guard
                            let pair = Qwen4ExpSparseMoePrefill.applyPair(
                                layer.mlp, first, second, panels: layer.promptPanels)
                        else { return false }
                        try fault.check()
                        guard
                            try Qwen4ExpGDNPrefill.sameBits(
                                [pair.first, pair.second],
                                [layer.routedMLP(first), layer.routedMLP(second)])
                        else { return false }
                        try fault.check()
                        checked += 1
                    }
                }
                return true
            }) ?? false
        qualification.set(ok)
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        log(
            "load-time self-check: \(ok ? "ok" : "off"), \(checked) pairs, "
                + String(format: "%.0f ms", ms))
    }
}

extension Qwen4ExpTextModelInner {
    /// `cbv2ForwardResidual` for two neighbouring windows of one request's
    /// prompt: the residuals and cache effects of `first`, then `second`.
    /// `leading` carries the first window's recurrent state and `state` the
    /// second's (`CBv2RecurrentStateEvaluation.makeLeadingWindow`).
    func cbv2ForwardPromptPair(
        _ first: MLXArray, _ second: MLXArray, caches: [any CBv2AttendingLayerCache],
        leading: CBv2RecurrentStateEvaluation, state: CBv2RecurrentStateEvaluation,
        historyTailRows: (first: Int, second: Int)
    ) -> (first: MLXArray, second: MLXArray, firstPooledIndexBlocks: Int) {
        typealias Held = Qwen4ExpPairExperts.Held
        cpuPreramp?.forwardBegan()
        defer { cpuPreramp?.forwardEnded() }
        batchingPolicy.sealOnForward { currentBatchedQSAPolicy }
        for window in [first, second] {
            CBv2ForwardShapeObservation.beginTarget(
                liveBatchRows: window.dim(0), sequenceWidth: window.dim(1))?.end()
        }
        let layers = self.layers
        precondition(caches.count == layers.lazy.filter { !$0.isLinear }.count)
        var a = Qwen4ExpDecoderLayer.Residual.hidden(embedAndTile(first))
        var b = Qwen4ExpDecoderLayer.Residual.hidden(embedAndTile(second))
        var attentionIndex = 0
        var joint = 0
        var pooledBlocks = 0
        // As for one window: the GPU starts on the first layers while the host
        // builds the rest.
        let submitsFirstMixer =
            Qwen4ExpPrefillHeadStart.enabled && Qwen4ExpPrefillLayerSubmit.earlyLayers > 0
            && layers.first.map { $0.isLinear && !$0.hasPLE } == true
            && CBv2DeferredHostFill.current == nil && Device.defaultDevice().deviceType == .gpu
        for (index, layer) in layers.enumerated() {
            var cache: (any CBv2AttendingLayerCache)?
            if !layer.isLinear {
                cache = caches[attentionIndex]
                precondition(
                    cache!.kind.modelLayerIndex == nil || cache!.kind.modelLayerIndex == index,
                    "Qwen4 CBv2 attention cache mapped to the wrong model layer")
                attentionIndex += 1
            }
            // The last layer's experts read each window's kept rows only.
            let last = index == layers.count - 1
            let held: (Held, Held)? = last ? nil : (Held(), Held())
            func run(
                _ input: Qwen4ExpDecoderLayer.Residual, _ ids: MLXArray,
                _ recurrent: CBv2RecurrentStateEvaluation, _ tail: Int, _ held: Held?,
                _ submit: ((MLXArray) -> Void)? = nil
            ) -> Qwen4ExpDecoderLayer.Residual {
                layer.cbv2ForwardDeferred(
                    input, inputIds: ids, modelLayerIndex: index, attentionCache: cache,
                    recurrentState: [recurrent], positionIds: nil,
                    historyTailRows: last ? tail : 0, submitFirstMixer: submit,
                    expertsInput: held)
            }
            a = run(
                a, first, leading, historyTailRows.first, held?.0,
                index == 0 && submitsFirstMixer
                    ? { CBv2LayerSubmission.modelBoundary([$0]) } : nil)
            if let gathered = cache as? any CBv2Qwen4GatheredCache {
                pooledBlocks = gathered.qwen4PooledIndexBlocks
            }
            if layer.isLinear { state.takeInput(index, from: leading) }
            if layer.hasPLE {
                state.takeInput(
                    Qwen4ExpNGramGeometry.recurrentLayerIndex(index), from: leading)
            }
            b = run(b, second, state, historyTailRows.second, held?.1)
            switch (held?.0.rows, held?.1.rows) {
            case let (rows?, next?):
                let out = layer.promptPairMLP(rows, next)
                a = a.replacingBranch(out.first)
                b = b.replacingBranch(out.second)
                if out.joint { joint += 1 }
            // Both windows set their rows aside or neither does. Should one do
            // it alone, its branch still holds the experts' input.
            case let (rows?, nil): a = a.replacingBranch(layer.routedMLP(rows))
            case let (nil, next?): b = b.replacingBranch(layer.routedMLP(next))
            case (nil, nil): break
            }
            if index < Qwen4ExpPrefillLayerSubmit.earlyLayers,
                case .pending(let left, _, _) = a, case .pending(let right, _, _) = b
            {
                CBv2LayerSubmission.modelBoundary([left, right])
            }
        }
        Qwen4ExpPromptPair.record(
            rows: (first.dim(1), second.dim(1)), joint: joint, apart: layers.count - joint)
        let final = layers[layers.count - 1]
        return (final.materialize(a), final.materialize(b), pooledBlocks)
    }
}

extension Qwen4ExpDecoderLayer {
    /// Both windows' sparse blocks, the routed experts read once where
    /// `Qwen4ExpSparseMoePrefill.applyPair` covers them.
    fileprivate func promptPairMLP(_ first: MLXArray, _ second: MLXArray)
        -> (first: MLXArray, second: MLXArray, joint: Bool)
    {
        if let out = Qwen4ExpSparseMoePrefill.applyPair(mlp, first, second, panels: promptPanels) {
            return (out.first, out.second, true)
        }
        return (routedMLP(first), routedMLP(second), false)
    }
}

extension Qwen4ExpTextModel: CBv2PromptPiecesForwardable {
    public var cbv2ReadsPromptPiecesTogether: Bool { promptPair.passed }

    public func cbv2ForwardPromptPieces(
        _ first: MLXArray, _ second: MLXArray, caches: [KVCache],
        leading: CBv2RecurrentStateEvaluation, recurrentState: CBv2RecurrentStateEvaluation,
        requirement: CBv2PrefillRequirement
    ) -> CBv2PromptPiecesOutput {
        let attending = caches.map { cache -> any CBv2AttendingLayerCache in
            guard let attending = cache as? any CBv2AttendingLayerCache else {
                preconditionFailure("Qwen4 CBv2 MTP target received a legacy KV cache")
            }
            return attending
        }
        let tails = [first, second].map { window -> Int in
            let rows = Qwen4ExpHistoryTail.active(
                width: window.dim(1), batch: window.dim(0), history: mtpHistory.rows)
            if rows > 0 { Qwen4ExpHistoryTail.record(width: window.dim(1), kept: rows) }
            return rows
        }
        let residual = Qwen4ExpPrefillMirror.withAhead(rows: first.dim(1)) {
            model.cbv2ForwardPromptPair(
                first, second, caches: attending, leading: leading, state: recurrentState,
                historyTailRows: (tails[0], tails[1]))
        }
        let mixed = model.hyperConnectionMixer.mix(residual.second)
        let last = mixed[0..., (mixed.dim(1) - 1)..., 0...]
        let logits =
            switch requirement {
            case .evaluationOnly: last[0..., 0..., 0 ..< 1]
            case .lastPositionLogits: headLogits(last)
            }
        return .init(
            logits: logits, firstHidden: residual.first, lastHidden: residual.second,
            firstPooledIndexBlocks: residual.firstPooledIndexBlocks)
    }
}

extension Qwen4ExpModel: CBv2PromptPiecesForwardable {
    public var cbv2ReadsPromptPiecesTogether: Bool { languageModel.cbv2ReadsPromptPiecesTogether }

    public func cbv2ForwardPromptPieces(
        _ first: MLXArray, _ second: MLXArray, caches: [KVCache],
        leading: CBv2RecurrentStateEvaluation, recurrentState: CBv2RecurrentStateEvaluation,
        requirement: CBv2PrefillRequirement
    ) -> CBv2PromptPiecesOutput {
        languageModel.cbv2ForwardPromptPieces(
            first, second, caches: caches, leading: leading, recurrentState: recurrentState,
            requirement: requirement)
    }
}
