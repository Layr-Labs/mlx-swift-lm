// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// `DARKBLOOM_QWEN4_DECODE_TEXT_POSITIONS` (`EngineLoopV2.decodeStepPositionIds`):
/// a Qwen4 target's decode steps take a request's positions in the
/// canonical text form `[B, 1]` instead of the same values broadcast to
/// three planes. A decode row's planes are equal by construction (its cache
/// offset plus its request's one decode delta), so the model sees the same
/// positions: the form is value-equal to every plane of the broadcast one,
/// M-RoPE rotates by the same bits, the batched path hands each row the same
/// values, and an engine decoding text rows, rows with positions (a
/// non-zero delta, and a prompt whose planes diverge as an earlier image's
/// do) and mixed batches of 1, 2 and 3 rows emits the same tokens with
/// bit-identical logprobs either way, over several decode steps.
@Suite("Qwen4 decode text positions", .serialized)
struct Qwen4DecodeTextPositionsTests {

    /// `[3, 1, prompt]` prompt positions: a text ramp on every plane, except
    /// `image`, whose height and width planes run a 2 x n grid from its
    /// start as a vision span's do (so the planes diverge there). The
    /// request's one decode delta is `delta`.
    static func state(prompt: Int, delta: Int32, image: Range<Int>? = nil)
        -> CBv2PositionState
    {
        var t = (0 ..< prompt).map { Int32($0) }
        var h = t
        var w = t
        if let image {
            for (index, position) in image.enumerated() {
                t[position] = Int32(image.lowerBound)
                h[position] = Int32(image.lowerBound + index / 2)
                w[position] = Int32(image.lowerBound + index % 2)
            }
        }
        let ids = MLXArray(t + h + w).reshaped([3, 1, prompt])
        eval(ids)
        return CBv2PositionState(promptPositionIds: ids, decodeDeltas: [delta])
    }

    // MARK: - The positions

    @Test func theTextFormIsEveryPlaneOfTheBroadcastForm() throws {
        let cases: [([CBv2PositionState?], [Int])] = [
            ([Self.state(prompt: 8, delta: -37, image: 2 ..< 6)], [100]),
            ([Self.state(prompt: 8, delta: 5), nil], [10, 20]),
            (
                [
                    nil, Self.state(prompt: 8, delta: -2, image: 1 ..< 5),
                    Self.state(prompt: 8, delta: 1000),
                ], [0, 7, 3]
            ),
        ]
        for (states, offsets) in cases {
            for length in [1, 3] {
                let planes = try #require(
                    CBv2PositionState.decodePositionIds(
                        states: states, cacheOffsets: offsets, length: length))
                let text = try #require(
                    CBv2PositionState.decodeTextPositionIds(
                        states: states, cacheOffsets: offsets, length: length))
                #expect(text.shape == [states.count, length])
                #expect(text.dtype == .int32)
                #expect(planes.shape == [3, states.count, length])
                let values = text.asArray(Int32.self)
                // Every plane equals the text form: the components are equal.
                for plane in 0 ..< 3 {
                    #expect(planes[plane].asArray(Int32.self) == values, "plane \(plane)")
                }
                // Each row counts from its offset plus its delta (0 without positions).
                var expected: [Int32] = []
                for (state, offset) in zip(states, offsets) {
                    let start = Int32(offset) + (state?.decodeDeltas[0] ?? 0)
                    expected += (0 ..< length).map { start + Int32($0) }
                }
                #expect(values == expected)
            }
        }
    }

    @Test func noRowWithPositionsGivesNoPositions() {
        #expect(
            CBv2PositionState.decodeTextPositionIds(states: [nil, nil], cacheOffsets: [3, 4])
                == nil)
        #expect(
            CBv2PositionState.decodePositionIds(states: [nil, nil], cacheOffsets: [3, 4]) == nil
        )
    }

    /// OFF is today's path: an engine takes the process switch, which is
    /// off unless the environment says an on word, so it keeps the
    /// broadcast planes.
    @Test func offByDefaultKeepsTheBroadcastForm() async throws {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_DECODE_TEXT_POSITIONS"]
        #expect(
            EngineLoopV2.qwen4DecodeTextPositions
                == EngineLoopV2.qwen4DecodeTextPositionsSwitch(raw))
        if raw == nil { #expect(!EngineLoopV2.qwen4DecodeTextPositions) }
        let engine = try Self.makeEngine(textPositions: nil)
        #expect(
            engine.loopForTesting.qwen4DecodeTextPositionsActive
                == EngineLoopV2.qwen4DecodeTextPositions)
        await engine.shutdown()
    }

    /// OFF is today's positions exactly: the decision with the text form
    /// off equals `decodePositionIds` (`[3, B, 1]`); on, the text form; and
    /// only a Qwen4 target (a QSA indexer layer) takes it.
    @Test func offGivesTodaysBroadcastPlanes() throws {
        let states: [CBv2PositionState?] = [
            nil, Self.state(prompt: 8, delta: -3, image: 2 ..< 6),
            Self.state(prompt: 8, delta: 9),
        ]
        let offsets = [11, 22, 33]
        let today = try #require(
            CBv2PositionState.decodePositionIds(states: states, cacheOffsets: offsets))
        let off = try #require(
            EngineLoopV2.decodeStepPositionIds(
                states: states, cacheOffsets: offsets, textForm: false))
        #expect(off.shape == [3, 3, 1])
        #expect(off.asArray(Int32.self) == today.asArray(Int32.self))
        let on = try #require(
            EngineLoopV2.decodeStepPositionIds(
                states: states, cacheOffsets: offsets, textForm: true))
        #expect(on.shape == [3, 1])
        #expect(on.asArray(Int32.self) == today[0].asArray(Int32.self))
        let qsa = CBv2LayerKind(
            attention: .full, headDim: 64, kvHeads: 1, queryHeads: 2,
            qwen4IndexerCompressRatio: 4)
        let plain = CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 2)
        #expect(EngineLoopV2.isQwen4Target([plain, qsa]))
        #expect(!EngineLoopV2.isQwen4Target([plain]))
    }

    @Test func theSwitchIsOffUnlessAnOnWord() {
        for value in [nil, "", "0", "off", "false", "no", "2", "maybe"] as [String?] {
            #expect(
                !EngineLoopV2.qwen4DecodeTextPositionsSwitch(value),
                "\(String(describing: value))")
        }
        for value in ["1", "on", " TRUE ", "yes"] {
            #expect(EngineLoopV2.qwen4DecodeTextPositionsSwitch(value), "\(value)")
        }
    }

    /// The plane-equality check returns the 2-D form as it is (no planes
    /// to compare), with the values it returns for the broadcast form.
    @Test func theTextCheckSeesTheSameValues() throws {
        let states = [Self.state(prompt: 8, delta: -12, image: 0 ..< 4)]
        let planes = try #require(
            CBv2PositionState.decodePositionIds(states: states, cacheOffsets: [40]))
        let text = try #require(
            CBv2PositionState.decodeTextPositionIds(states: states, cacheOffsets: [40]))
        let fromPlanes = try #require(Qwen4ExpTextPositions.canonicalText(planes, length: 1))
        let fromText = try #require(Qwen4ExpTextPositions.canonicalText(text, length: 1))
        #expect(fromText.asArray(Int32.self) == fromPlanes.asArray(Int32.self))
        #expect(fromText.shape == [1, 1])
        #expect(fromText.asArray(Int32.self) == [28])
    }

    /// A batched step hands each explicit row the same values in either
    /// form, and every text row none.
    @Test func batchedRowsReadTheSameValues() throws {
        let states: [CBv2PositionState?] = [
            nil, Self.state(prompt: 8, delta: -3, image: 2 ..< 6),
            Self.state(prompt: 8, delta: 9),
        ]
        let offsets = [11, 22, 33]
        let planes = try #require(
            CBv2PositionState.decodePositionIds(states: states, cacheOffsets: offsets))
        let text = try #require(
            CBv2PositionState.decodeTextPositionIds(states: states, cacheOffsets: offsets))
        try CBv2Qwen4PositionScope.withExplicitRows([false, true, true]) {
            #expect(Qwen4ExpBatchedQSA.positions(planes, row: 0, batch: 3, length: 1) == nil)
            #expect(Qwen4ExpBatchedQSA.positions(text, row: 0, batch: 3, length: 1) == nil)
            for row in [1, 2] {
                let a = try #require(
                    Qwen4ExpBatchedQSA.positions(planes, row: row, batch: 3, length: 1))
                let b = try #require(
                    Qwen4ExpBatchedQSA.positions(text, row: row, batch: 3, length: 1))
                #expect(b.shape == [1, 1])
                for plane in 0 ..< 3 {
                    #expect(
                        a[plane].asArray(Int32.self) == b.asArray(Int32.self),
                        "row \(row) plane \(plane)")
                }
            }
        }
    }

    /// M-RoPE broadcasts the 2-D form to the same planes, so it rotates
    /// queries and keys by the same bits.
    @Test func mropeRotatesByTheSameBits() throws {
        let rotaryDim = 16
        let rope = initializeRope(
            dims: rotaryDim, base: 10_000, traditional: false,
            scalingConfig: nil, maxPositionEmbeddings: 4096)
        let mrope = Qwen35MRoPE(
            rope: rope, dim: rotaryDim, base: 10_000, scalingConfig: nil, sections: [2, 1, 1])
        for dtype in [DType.bfloat16, .float32] {
            let queries = MLXRandom.normal([1, 2, 1, 64], key: MLXRandom.key(7)).asType(dtype)
            let keys = MLXRandom.normal([1, 1, 1, 64], key: MLXRandom.key(8)).asType(dtype)
            let states = [Self.state(prompt: 8, delta: -21, image: 1 ..< 7)]
            let planes = try #require(
                CBv2PositionState.decodePositionIds(states: states, cacheOffsets: [4093]))
            let text = try #require(
                CBv2PositionState.decodeTextPositionIds(states: states, cacheOffsets: [4093]))
            let (q3, k3) = mrope.apply(queries: queries, keys: keys, positionIds: planes)
            let (q2, k2) = mrope.apply(queries: queries, keys: keys, positionIds: text)
            #expect(Self.bits(q2) == Self.bits(q3), "\(dtype) queries")
            #expect(Self.bits(k2) == Self.bits(k3), "\(dtype) keys")
        }
    }

    static func bits(_ x: MLXArray) -> [UInt32] {
        x.asType(.float32).asArray(Float.self).map(\.bitPattern)
    }

    // MARK: - The engine, either form

    /// A tiny Qwen4 target (the grammar-MTP suite's shape) on a paged
    /// backend, up to three rows, no drafter; `textPositions` sets the
    /// engine's form before any submission (nil keeps the process switch's).
    static func makeEngine(textPositions: Bool?) throws -> EngineV2 {
        try makeTinyEngine(textPositions: textPositions).engine
    }

    /// `makeEngine` and its target, whose embeddings fill a row's media span.
    static func makeTinyEngine(textPositions: Bool?) throws
        -> (engine: EngineV2, target: Qwen4ExpTextModel)
    {
        var config = Qwen4ExpTextConfiguration()
        config.hiddenSize = 64
        config.hiddenLayers = 2
        config.attentionHeads = 2
        config.kvHeads = 1
        config.headDim = 64
        config.linearNumValueHeads = 2
        config.linearNumKeyHeads = 1
        config.linearKeyHeadDim = 64
        config.linearValueHeadDim = 64
        config.vocabularySize = 64
        config.maxPositionEmbeddings = 512
        config.fullAttentionInterval = 2
        config.layerTypes = ["linear_attention", "qwen_sparse_attention"]
        config.hcCount = 2
        config.hcLowrank = 8
        config.pleLayerIds = []
        config.pleEmbedDim = 64
        config.indexerNHeads = 2
        config.indexerKVHeads = 1
        config.indexerHeadDim = 32
        config.indexerBudget = 16
        config.indexerCompressRatio = 4
        config.numExperts = 1
        config.numExpertsPerTok = 1
        config.sharedExpertIntermediateSize = 32
        config.moeIntermediateSize = 32
        config.mropeSection = [2, 1, 1]
        config.partialRotaryFactor = 0.25
        MLXRandom.seed(8301)
        let target = Qwen4ExpTextModel(config)
        target.update(
            parameters: ModuleParameters.unflattened(
                target.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
        eval(target)
        // Up to three rows decode together: install batched QSA before the
        // engine exists, as the production factory does
        // (`cbv2InstallQwen4BatchedAttention`); the tiny target admits 4 rows.
        try target.cbv2ConfigureQwen4BatchedAttention(enabled: true)
        let adapter = CBv2SteppableLanguageModelAdapter(target)
        let kinds = target.cbv2LayerKinds
        let observed = try CBv2NativeKVTypeProbe.run(
            model: adapter, layerKinds: kinds,
            caches: target.newCacheV2 { CBv2LayerCache(layerIndex: $0, kind: $1) })
        let chunk = max(32, CBv2AttentionV1.queryBlockSize)
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 256 << 20, maxPrefillChunk: chunk, nominalMaxSequenceLength: 512,
                segmentSizeBytes: 64 << 10, layerDTypes: observed.layerDTypes))
        let engine = EngineV2(
            model: adapter, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
            sampler: CBv2DefaultSampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 3, maxBatchedTokensPerStep: chunk,
                prefillChunkSize: chunk, maxWaiting: 4),
            admissionConfig: .init(watermarkFraction: 0))
        if let textPositions {
            engine.loopForTesting.qwen4DecodeTextPositionsActive = textPositions
        }
        return (engine, target)
    }

    /// Tokens and the bit patterns of every token's logprob and its top
    /// logprobs, per request.
    struct Run: Equatable {
        var tokens: [Int] = []
        var logprobBits: [UInt32] = []
        var topBits: [[UInt32]] = []
        var finished = false
    }

    static func collect(_ stream: AsyncStream<CBv2Event>) async -> Run {
        var run = Run()
        for await event in stream {
            switch event {
            case .delta(_, let tokens, let logprobs):
                run.tokens += tokens
                for entry in logprobs ?? [] {
                    run.logprobBits.append(entry.logprob.bitPattern)
                    run.topBits.append(
                        entry.topLogprobs.map { UInt32($0.token) << 16 ^ $0.logprob.bitPattern }
                    )
                }
            case .finished:
                run.finished = true
                return run
            }
        }
        return run
    }

    /// The engine admits request-owned positions only beside a media input
    /// (`EngineV2` submit), as a served image row carries: one causal span,
    /// here over the row's own token embeddings, with the row's positions.
    static func media(
        _ tokens: [Int], span: Range<Int>, positions: CBv2PositionState,
        target: Qwen4ExpTextModel
    ) -> CBv2MultimodalInput {
        let ids = MLXArray(tokens[span].map { Int32($0) }).reshaped([1, span.count])
        let embedding = target.scaledInputEmbeddings(ids)
        eval(embedding)
        return CBv2MultimodalInput(
            spans: [CBv2ImageSpan(tokenOffset: span.lowerBound, length: span.count)],
            attention: .causal, positionState: positions
        ) { [embedding] }
    }

    /// Row 0: a turn whose prompt still carries an earlier image (the
    /// history case): its span is the image's positions, delta -5. Row 1: a
    /// plain text row (no positions, no media). Row 2: a 2-token span whose
    /// planes stay a text ramp, with a positive delta, +7.
    static func requests(rows: Int, target: Qwen4ExpTextModel) -> [CBv2Request] {
        let sampling = CBv2SamplingParams(temperature: 0, topLogprobs: 4)
        let history = [1, 3, 6, 10, 15, 21, 28, 36, 45, 55]
        let historyState = state(prompt: 10, delta: -5, image: 2 ..< 8)
        let positive = [5, 7, 11, 13, 17, 19, 23]
        let positiveState = state(prompt: 7, delta: 7)
        let all: [CBv2Request] = [
            CBv2Request(
                id: .init(9101), promptTokens: history,
                sampling: sampling, maxTokens: 12, prefixCacheEnabled: false,
                multimodal: media(
                    history, span: 2 ..< 8, positions: historyState, target: target),
                positionState: historyState),
            CBv2Request(
                id: .init(9102), promptTokens: [2, 4, 8, 16, 32, 1, 3, 9],
                sampling: sampling, maxTokens: 12, prefixCacheEnabled: false),
            CBv2Request(
                id: .init(9103), promptTokens: positive,
                sampling: sampling, maxTokens: 12, prefixCacheEnabled: false,
                multimodal: media(
                    positive, span: 1 ..< 3, positions: positiveState, target: target),
                positionState: positiveState),
        ]
        return Array(all.prefix(rows))
    }

    static func decode(textPositions: Bool, rows: Int) async throws -> [Run] {
        let (engine, target) = try makeTinyEngine(textPositions: textPositions)
        let streams = try requests(rows: rows, target: target).map { try engine.submit($0) }
        var runs: [Run] = []
        await withTaskGroup(of: (Int, Run).self) { group in
            for (index, stream) in streams.enumerated() {
                group.addTask { (index, await collect(stream)) }
            }
            var byIndex: [Int: Run] = [:]
            for await (index, run) in group { byIndex[index] = run }
            runs = (0 ..< streams.count).map { byIndex[$0] ?? Run() }
        }
        await engine.shutdown()
        return runs
    }

    /// Bit-identical decoding at 1, 2 and 3 rows: the history case, a
    /// non-zero delta of each sign, and a plain text row in the same batch.
    @Test func anEngineDecodesTheSameBitsInEitherForm() async throws {
        for rows in [1, 2, 3] {
            let broadcast = try await Self.decode(textPositions: false, rows: rows)
            let text = try await Self.decode(textPositions: true, rows: rows)
            #expect(broadcast.count == rows)
            for (index, (a, b)) in zip(broadcast, text).enumerated() {
                #expect(a.finished && b.finished, "rows \(rows) request \(index)")
                #expect(a.tokens.count == 12, "rows \(rows) request \(index)")
                #expect(a.logprobBits.count == a.tokens.count, "rows \(rows) request \(index)")
                #expect(a == b, "rows \(rows) request \(index)")
            }
        }
    }

    // MARK: - Per-forward classification

    @Test func classificationCoversOnlyBatchOneShapes() throws {
        let row = MLXArray([Int32(4), 5, 6], [1, 3])
        let text = try #require(CBv2Qwen4PositionTextScope.classify(row))
        #expect(text.length == 3)
        #expect(text.isText)

        let equalPlanes = MLXArray(
            [Int32(4), 5, 6, 4, 5, 6, 4, 5, 6], [3, 1, 3])
        let equal = try #require(CBv2Qwen4PositionTextScope.classify(equalPlanes))
        #expect(equal.length == 3)
        #expect(equal.isText)

        let divergingPlanes = MLXArray(
            [Int32(4), 5, 6, 4, 7, 6, 4, 5, 8], [3, 1, 3])
        let diverging = try #require(CBv2Qwen4PositionTextScope.classify(divergingPlanes))
        #expect(diverging.length == 3)
        #expect(!diverging.isText)
        #expect(Qwen4ExpTextPositions.canonicalText(divergingPlanes, length: 3) == nil)

        // 2D [3, L] is a B=3 text batch, not a three-plane B=1 tensor.
        let threeRowText = MLXArray([Int32(1), 2, 3, 4, 5, 6], [3, 2])
        #expect(CBv2Qwen4PositionTextScope.classify(threeRowText) == nil)
    }

    /// Media-history MTP rectangular verify at depth 1 and 3 with the switch
    /// off: `decodePositionIds` returns `[3, B, L]` with `B == L`. The engine
    /// scope must not classify or reshape it, and each row slice keeps the
    /// parent plane-equality result.
    @Test func rectangularVerifyPositionsWithEqualBatchAndLengthStaySafe() throws {
        for rows in [2, 4] {
            let states: [CBv2PositionState?] = (0 ..< rows).map { index -> CBv2PositionState? in
                Self.state(prompt: 8, delta: Int32(index) - 2, image: 2 ..< 6)
            }
            let offsets = (0 ..< rows).map { 10 + $0 * 3 }
            let planes = try #require(
                CBv2PositionState.decodePositionIds(
                    states: states, cacheOffsets: offsets, length: rows))
            #expect(planes.shape == [3, rows, rows])
            #expect(CBv2Qwen4PositionTextScope.classify(planes) == nil)
            #expect(Qwen4ExpTextPositions.canonicalText(planes, length: rows) == nil)
            for index in 0 ..< rows {
                let slice = planes[0..., index ..< index + 1, 0...]
                let single: [CBv2PositionState?] = [states[index]]
                let expected = try #require(
                    CBv2PositionState.decodeTextPositionIds(
                        states: single, cacheOffsets: [offsets[index]], length: rows))
                let text = try #require(
                    Qwen4ExpTextPositions.canonicalText(slice, length: rows))
                #expect(text.asArray(Int32.self) == expected.asArray(Int32.self))
            }
        }
    }

    /// A B=3 text verify batch `[3, L]` is not classified as three multimodal
    /// planes; each row slice still resolves as canonical text.
    @Test func threeRowTextVerifyIsNotThreePlaneMultimodal() throws {
        let states: [CBv2PositionState?] = [
            nil,
            Self.state(prompt: 8, delta: -3, image: 2 ..< 6),
            Self.state(prompt: 8, delta: 9),
        ]
        let offsets = [10, 20, 30]
        let text = try #require(
            CBv2PositionState.decodeTextPositionIds(
                states: states, cacheOffsets: offsets, length: 2))
        #expect(text.shape == [3, 2])
        #expect(CBv2Qwen4PositionTextScope.classify(text) == nil)
        #expect(Qwen4ExpTextPositions.canonicalText(text, length: 2) == nil)
        for index in 0 ..< 3 {
            let slice = text[index ..< index + 1, 0...]
            let rowText = try #require(
                Qwen4ExpTextPositions.canonicalText(slice, length: 2))
            #expect(rowText.shape == [1, 2])
            let single: [CBv2PositionState?] = [states[index]]
            let expected = try #require(
                CBv2PositionState.decodeTextPositionIds(
                    states: single, cacheOffsets: [offsets[index]], length: 2))
            #expect(rowText.asArray(Int32.self) == expected.asArray(Int32.self))
        }
    }

    /// With the switch off the engine binds no text scope and the parent
    /// per-layer check decides; with it on the same batch-one planes classify
    /// once and `canonicalText` returns the same row.
    @Test func positionScopeBindsOnlyWithTheSwitchOn() async throws {
        let equalPlanes = MLXArray(
            [Int32(4), 5, 6, 4, 5, 6, 4, 5, 6], [3, 1, 3])
        let parentText = try #require(
            Qwen4ExpTextPositions.canonicalText(equalPlanes, length: 3))
        let rectangularStates: [CBv2PositionState?] = [
            Self.state(prompt: 8, delta: -5, image: 2 ..< 6),
            Self.state(prompt: 8, delta: 3, image: 1 ..< 5),
        ]
        let rectangular = try #require(
            CBv2PositionState.decodePositionIds(
                states: rectangularStates, cacheOffsets: [3, 5], length: 2))

        let off = try Self.makeEngine(textPositions: false)
        let offScope = off.loopForTesting.withQwen4PositionScope(
            ids: [], positionIds: equalPlanes
        ) {
            CBv2Qwen4PositionTextScope.current
        }
        #expect(offScope == nil)
        let offRectangular = off.loopForTesting.withQwen4PositionScope(
            ids: [], positionIds: rectangular
        ) {
            CBv2Qwen4PositionTextScope.current
        }
        #expect(offRectangular == nil)
        await off.shutdown()

        let on = try Self.makeEngine(textPositions: true)
        let onResult = on.loopForTesting.withQwen4PositionScope(
            ids: [], positionIds: equalPlanes
        ) { () -> (CBv2Qwen4PositionTextScope.Classification?, [Int32]) in
            let scope = CBv2Qwen4PositionTextScope.current
            let canonical = Qwen4ExpTextPositions.canonicalText(equalPlanes, length: 3)
            let row = canonical.map { $0.asArray(Int32.self) } ?? []
            return (scope, row)
        }
        #expect(onResult.0?.length == 3)
        #expect(onResult.0?.isText == true)
        #expect(onResult.1 == parentText.asArray(Int32.self))
        let onRectangular = on.loopForTesting.withQwen4PositionScope(
            ids: [], positionIds: rectangular
        ) {
            CBv2Qwen4PositionTextScope.current
        }
        #expect(onRectangular == nil)
        await on.shutdown()
    }
}
