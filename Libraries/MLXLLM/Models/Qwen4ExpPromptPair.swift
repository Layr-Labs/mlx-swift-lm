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
//
// By itself the switch covers a text request that is alone. Two more widen it,
// both off by default: `DARKBLOOM_QWEN4_PROMPT_PAIR_IMAGES` to requests with
// images, `DARKBLOOM_QWEN4_PROMPT_PAIR_BESIDE` to prompts read while others write.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpPromptPair {
    static let flag = "DARKBLOOM_QWEN4_PROMPT_PAIR"
    static func requested(_ environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        environment[flag] == "1"
    }
    static let imagesFlag = "DARKBLOOM_QWEN4_PROMPT_PAIR_IMAGES"
    /// The longest last piece joined beside writing requests, in tokens.
    static let besideFlag = "DARKBLOOM_QWEN4_PROMPT_PAIR_BESIDE"
    static func reach(
        _ environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> CBv2PromptPiecesReach {
        let beside = environment[besideFlag].flatMap { Int($0) } ?? 0
        return .init(
            images: environment[imagesFlag] == "1",
            lastTokensBesideWriters: (0 ... CBv2PromptPieces.gridTokens).contains(beside)
                ? beside : 0)
    }

    /// Set on models whose load check passed.
    final class Qualification: @unchecked Sendable {
        private let lock = NSLock()
        private var stream: StreamOrDevice?
        private var allowed = Qwen4ExpPromptPair.reach()
        /// The environment's choice; tests set their own.
        var reach: CBv2PromptPiecesReach {
            get { lock.withLock { allowed } }
            set { lock.withLock { allowed = newValue } }
        }
        var passed: Bool { lock.withLock { stream == StreamOrDevice.default } }
        func set(_ ok: Bool) { lock.withLock { stream = ok ? StreamOrDevice.default : nil } }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var counts = (pairs: 0, joint: 0, apart: 0, images: 0)
    /// Prompt pairs read, their layers whose experts ran once and twice, and the
    /// pairs of requests with images.
    static func snapshot() -> (pairs: Int, joint: Int, apart: Int, images: Int) {
        lock.withLock { counts }
    }

    /// Logs the 1st, 2nd, 4th, 8th ... pair, so a server log shows it at work.
    static func record(rows: (Int, Int), joint: Int, apart: Int, images: Bool = false) {
        let (count, withImages) = lock.withLock { () -> (Int, Int) in
            counts.pairs += 1
            counts.joint += joint
            counts.apart += apart
            counts.images += images ? 1 : 0
            return (counts.pairs, counts.images)
        }
        guard count & (count - 1) == 0 else { return }
        log(
            "\(count) prompt pairs (\(withImages) with images), last \(rows.0) + \(rows.1) rows, "
                + "experts once in \(joint) layers, twice in \(apart)")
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
                for (index, layer) in [
                    layers[0], layers[layers.count / 2], layers[layers.count - 2],
                ]
                .enumerated() {
                    for (step, rows) in [CBv2PromptPieces.minimumLastTokens, 407, 1025, grid]
                        .enumerated()
                    {
                        let key = UInt64(0x5050_0000 + index * 16 + step * 2)
                        let hidden = layer.mlpHyperConnection.hiddenSize
                        // The first half of the rows shares a direction, so some
                        // experts take many rows and most of the others few.
                        func window(_ rows: Int, _ key: UInt64) -> MLXArray {
                            let noise = MLXRandom.normal(
                                [1, rows, hidden], key: MLXRandom.key(key))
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

/// One window of a prompt pair, with what `cbv2ForwardResidual` takes for it.
struct Qwen4ExpPromptWindow {
    let piece: CBv2PromptPiece
    var historyTailRows = 0
    var lastLayerTailRows = 0
    var tokens: MLXArray { piece.tokens }
}

extension Qwen4ExpTextModelInner {
    /// `cbv2ForwardResidual` for two neighbouring windows of one request's
    /// prompt: the residuals and cache effects of `first`, then `second`.
    /// `leading` carries the first window's recurrent state and `state` the
    /// second's (`CBv2RecurrentStateEvaluation.makeLeadingWindow`).
    func cbv2ForwardPromptPair(
        _ first: Qwen4ExpPromptWindow, _ second: Qwen4ExpPromptWindow,
        caches: [any CBv2AttendingLayerCache],
        leading: CBv2RecurrentStateEvaluation, state: CBv2RecurrentStateEvaluation,
        images: Bool = false
    ) -> (first: MLXArray, second: MLXArray, firstPooledIndexBlocks: Int) {
        typealias Held = Qwen4ExpPairExperts.Held
        cpuPreramp?.forwardBegan()
        defer { cpuPreramp?.forwardEnded() }
        batchingPolicy.sealOnForward { currentBatchedQSAPolicy }
        for window in [first, second] {
            CBv2ForwardShapeObservation.beginTarget(
                liveBatchRows: window.tokens.dim(0), sequenceWidth: window.tokens.dim(1))?.end()
        }
        let layers = self.layers
        precondition(caches.count == layers.lazy.filter { !$0.isLinear }.count)
        var a = Qwen4ExpDecoderLayer.Residual.hidden(
            embedAndTile(first.tokens, inputEmbeddings: first.piece.embeddings))
        var b = Qwen4ExpDecoderLayer.Residual.hidden(
            embedAndTile(second.tokens, inputEmbeddings: second.piece.embeddings))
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
                _ input: Qwen4ExpDecoderLayer.Residual, _ window: Qwen4ExpPromptWindow,
                _ recurrent: CBv2RecurrentStateEvaluation, _ held: Held?,
                _ submit: ((MLXArray) -> Void)? = nil
            ) -> Qwen4ExpDecoderLayer.Residual {
                func forward() -> Qwen4ExpDecoderLayer.Residual {
                    layer.cbv2ForwardDeferred(
                        input, inputIds: window.tokens, modelLayerIndex: index,
                        attentionCache: cache, recurrentState: [recurrent],
                        positionIds: window.piece.positionIds,
                        moeTailRows: last ? window.lastLayerTailRows : 0,
                        promptTail: window.lastLayerTailRows > 0
                            && window.piece.embeddings == nil,
                        historyTailRows: last ? window.historyTailRows : 0,
                        submitFirstMixer: submit, expertsInput: held)
                }
                guard window.piece.positionIds != nil else { return forward() }
                return CBv2Qwen4PositionTextScope.$current.withValue(
                    window.piece.textPositions, operation: forward)
            }
            let submit: ((MLXArray) -> Void)? =
                index == 0 && submitsFirstMixer
                ? { CBv2LayerSubmission.modelBoundary([$0]) } : nil
            // In its own step an image prompt's first piece samples nothing, so
            // it never runs under the offer of a certified token.
            a =
                images
                ? CBv2CertifiedTokenRequest.$current.withValue(nil) {
                    run(a, first, leading, held?.0, submit)
                } : run(a, first, leading, held?.0, submit)
            if let gathered = cache as? any CBv2Qwen4GatheredCache {
                pooledBlocks = gathered.qwen4PooledIndexBlocks
            }
            if layer.isLinear { state.takeInput(index, from: leading) }
            if layer.hasPLE {
                state.takeInput(
                    Qwen4ExpNGramGeometry.recurrentLayerIndex(index), from: leading)
            }
            b = run(b, second, state, held?.1)
            switch (held?.0.rows, held?.1.rows) {
            case (let rows?, let next?):
                let out = layer.promptPairMLP(rows, next)
                a = a.replacingBranch(out.first)
                b = b.replacingBranch(out.second)
                if out.joint { joint += 1 }
            // Both windows set their rows aside or neither does. Should one do
            // it alone, its branch still holds the experts' input.
            case (let rows?, nil): a = a.replacingBranch(layer.routedMLP(rows))
            case (nil, let next?): b = b.replacingBranch(layer.routedMLP(next))
            case (nil, nil): break
            }
            if index < Qwen4ExpPrefillLayerSubmit.earlyLayers,
                case .pending(let left, _, _) = a, case .pending(let right, _, _) = b
            {
                CBv2LayerSubmission.modelBoundary([left, right])
            }
        }
        Qwen4ExpPromptPair.record(
            rows: (first.tokens.dim(1), second.tokens.dim(1)), joint: joint,
            apart: layers.count - joint, images: images)
        let final = layers[layers.count - 1]
        func stream(
            _ residual: Qwen4ExpDecoderLayer.Residual, _ window: Qwen4ExpPromptWindow
        ) -> MLXArray {
            final.materializeTail(residual, rows: window.lastLayerTailRows)
                ?? final.materialize(residual)
        }
        return (stream(a, first), stream(b, second), pooledBlocks)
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
        let windows = [first, second].map { window -> Qwen4ExpPromptWindow in
            let rows = Qwen4ExpHistoryTail.active(
                width: window.dim(1), batch: window.dim(0), history: mtpHistory.rows)
            if rows > 0 { Qwen4ExpHistoryTail.record(width: window.dim(1), kept: rows) }
            return .init(piece: .init(tokens: window), historyTailRows: rows)
        }
        let residual = Qwen4ExpPrefillMirror.withAhead(rows: first.dim(1)) {
            model.cbv2ForwardPromptPair(
                windows[0], windows[1], caches: Self.attending(caches), leading: leading,
                state: recurrentState)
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

    public var cbv2PromptPiecesReach: CBv2PromptPiecesReach { promptPair.reach }

    public func cbv2PrefillPromptPieces(
        _ first: CBv2PromptPiece, _ second: CBv2PromptPiece, caches: [KVCache],
        leading: CBv2RecurrentStateEvaluation, recurrentState: CBv2RecurrentStateEvaluation,
        requirement: CBv2PrefillRequirement
    ) -> (output: MLXArray, firstPooledIndexBlocks: Int) {
        Qwen4ExpEnvironment.$modelSnapshot.withValue(kernelEnvironment) {
            func window(_ piece: CBv2PromptPiece) -> Qwen4ExpPromptWindow {
                .init(
                    piece: piece,
                    lastLayerTailRows: Qwen4ExpLastLayerTail.rows(
                        width: piece.tokens.dim(1), batch: piece.tokens.dim(0)))
            }
            let front = CBv2CertifiedTokenRequest.$current.withValue(nil) { window(first) }
            let back = window(second)
            // The first window's stream has no reader: only its caches and its
            // recurrent state go on.
            let residual = Qwen4ExpPrefillMirror.withAhead(rows: first.tokens.dim(1)) {
                model.cbv2ForwardPromptPair(
                    front, back, caches: Self.attending(caches), leading: leading,
                    state: recurrentState, images: true)
            }
            let hidden = model.mixPrefillTail(residual.second, rows: back.lastLayerTailRows)
            return (
                prefillResult(hidden, requirement: requirement), residual.firstPooledIndexBlocks
            )
        }
    }

    private static func attending(_ caches: [KVCache]) -> [any CBv2AttendingLayerCache] {
        caches.map { cache in
            guard let attending = cache as? any CBv2AttendingLayerCache else {
                preconditionFailure("Qwen4 CBv2 MTP target received a legacy KV cache")
            }
            return attending
        }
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

    public var cbv2PromptPiecesReach: CBv2PromptPiecesReach { languageModel.cbv2PromptPiecesReach }

    public func cbv2PrefillPromptPieces(
        _ first: CBv2PromptPiece, _ second: CBv2PromptPiece, caches: [KVCache],
        leading: CBv2RecurrentStateEvaluation, recurrentState: CBv2RecurrentStateEvaluation,
        requirement: CBv2PrefillRequirement
    ) -> (output: MLXArray, firstPooledIndexBlocks: Int) {
        languageModel.cbv2PrefillPromptPieces(
            first, second, caches: caches, leading: leading, recurrentState: recurrentState,
            requirement: requirement)
    }
}
