import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing

// A real native Gemma forward with a hand-specified output language. Tokens
// 9...22 form a protected span; the target prefers 10 but the grammar requires 20.
private final class SpanConstraint: CBv2FreeSpanTokenConstraint, @unchecked Sendable {
    let mode = CBv2TokenConstraintMode.auto
    let initialState = 0
    let maxTokens = 20
    let fallbackTokenID = 255

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        guard remainingTokens > 0 else { return [] }
        switch state {
        case 0, 4: return Array(0 ..< 255)
        case 1: return [20]
        case 2: return [21]
        case 3: return [22]
        default: return []
        }
    }

    func nextState(state: Int, tokenID: Int) -> Int? {
        switch (state, tokenID) {
        case (0, 9): return 1
        case (1, 20): return 2
        case (2, 21): return 3
        case (3, 22): return 4
        case (0, 0 ..< 255), (4, 0 ..< 255): return state
        default: return nil
        }
    }

    func isFreeSpan(state: Int) -> Bool { state == 0 || state == 4 }
    func isFreeSpanContinuation(state: Int, tokenID: Int) -> Bool {
        isFreeSpan(state: state) && tokenID != 9 && (0 ..< 255).contains(tokenID)
    }
}

private final class SpanDrafter: CBv2MTPDrafter {
    let mtpTargetIdentity: ObjectIdentifier?
    private(set) var starts: [Int] = []
    private let tokens: [Int]

    init(target: Gemma4TextModel, tokens: [Int]) {
        mtpTargetIdentity = ObjectIdentifier(target)
        self.tokens = tokens
    }

    func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture {
        let offsets = rows.map { $0.anchor - 3 + 1 }
        starts += offsets
        return CBv2ParityScriptCursor(baseIndices: offsets)
    }

    func draftStep(tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture)
        -> (tokens: MLXArray, hidden: MLXArray)
    {
        let cursor = prepared as! CBv2ParityScriptCursor
        let proposed = cursor.baseIndices.map { offset in
            Int32(self.tokens[min(offset + cursor.step, self.tokens.count - 1)])
        }
        cursor.step += 1
        return (MLXArray(proposed), hidden)
    }
}

@Suite("CBv2 free-span drafting", .serialized, .tags(.integration))
struct CBv2FreeSpanTests {
    @Test(arguments: [
        CBv2MTPVerificationMode.serialTarget, .rectangular, .rectangularExact, .automatic,
    ])
    func protectedSpanReturnsToDraftingInTheSameResponse(mode: CBv2MTPVerificationMode) async throws
    {
        let json = #"""
            {"model_type":"gemma4_text","hidden_size":64,"num_hidden_layers":6,
             "intermediate_size":128,"num_attention_heads":2,"head_dim":32,
             "global_head_dim":32,"num_key_value_heads":1,"num_kv_shared_layers":2,
             "layer_types":["sliding_attention","full_attention","full_attention",
                            "sliding_attention","sliding_attention","full_attention"],
             "sliding_window":16,"final_logit_softcapping":30.0,
             "tie_word_embeddings":false,"vocab_size":256,"vocab_size_per_layer_input":256,
             "rms_norm_eps":1e-6,"hidden_size_per_layer_input":0,"use_double_wide_mlp":false}
            """#
        let target = Gemma4TextModel(
            try JSONDecoder().decode(
                Gemma4TextConfiguration.self, from: Data(json.utf8)))
        stabilizeCBv2MTPGreedyCycleTarget(target)
        eval(target)
        let expected = [4, 5, 6, 7, 8, 9, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33]
        for enabled in [false, true] {
            let drafter = SpanDrafter(target: target, tokens: expected)
            let kinds = target.cbv2LayerKinds
            let engine = EngineV2(
                model: CBv2SteppableLanguageModelAdapter(target), layerKinds: kinds,
                backend: CBv2ContiguousKVBackend(config: .init(bytesCapacity: 1 << 26)),
                cacheProvider: CBv2LayerCacheBank(layerKinds: kinds),
                mtpDrafter: drafter,
                mtpConfig: .init(
                    enabled: true, maxDraftTokens: 3, fixedDraftTokens: 3,
                    verificationMode: mode, maxAutomaticRectangularTokens: 4,
                    freeSpanSpeculation: enabled))
            let result = await cbv2SchedCollect(
                try engine.submit(
                    .init(
                        id: .init(1), promptTokens: [1, 2, 3], sampling: .init(temperature: 0),
                        maxTokens: 20, stopTokens: [255], tokenConstraint: SpanConstraint())))
            let metrics = try #require(engine.mtpMetricsSnapshot())
            await engine.shutdown()
            #expect(result.tokens == expected)
            #expect(result.finishReason == .length)
            if enabled {
                #expect(metrics.acceptedTokens > 0)
                if mode != .serialTarget { #expect(metrics.rectangularVerificationRounds > 0) }
                #expect(drafter.starts.contains { $0 < 5 })
                #expect(drafter.starts.contains { $0 >= 9 })
                #expect(!drafter.starts.contains { (6 ..< 9).contains($0) })
            } else {
                #expect(metrics.rounds == 0 && drafter.starts.isEmpty)
            }
        }
    }
}

private final class SingletonFreeConstraint: CBv2FreeSpanTokenConstraint, @unchecked Sendable {
    let mode = CBv2TokenConstraintMode.auto
    let initialState = 0
    let maxTokens = 20
    let fallbackTokenID = 255
    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        state == 0 && remainingTokens > 0 ? [20] : []
    }
    func nextState(state: Int, tokenID: Int) -> Int? {
        state == 0 && tokenID == 20 ? 0 : nil
    }
    func isFreeSpan(state: Int) -> Bool { state == 0 }
    func isFreeSpanContinuation(state: Int, tokenID: Int) -> Bool {
        state == 0 && tokenID == 20
    }
}

extension CBv2FreeSpanTests {
    @Test(arguments: [
        CBv2MTPVerificationMode.serialTarget, .rectangular, .rectangularExact, .automatic,
    ])
    func greedyVerificationMasksEveryDraftAndBonus(mode: CBv2MTPVerificationMode) async throws {
        let json = #"""
            {"model_type":"gemma4_text","hidden_size":64,"num_hidden_layers":6,
             "intermediate_size":128,"num_attention_heads":2,"head_dim":32,
             "global_head_dim":32,"num_key_value_heads":1,"num_kv_shared_layers":2,
             "layer_types":["sliding_attention","full_attention","full_attention",
                            "sliding_attention","sliding_attention","full_attention"],
             "sliding_window":16,"final_logit_softcapping":30.0,
             "tie_word_embeddings":false,"vocab_size":256,"vocab_size_per_layer_input":256,
             "rms_norm_eps":1e-6,"hidden_size_per_layer_input":0,"use_double_wide_mlp":false}
            """#
        let target = Gemma4TextModel(
            try JSONDecoder().decode(
                Gemma4TextConfiguration.self, from: Data(json.utf8)))
        stabilizeCBv2MTPGreedyCycleTarget(target)
        eval(target)
        // The raw successor is 21. The sole legal token is always 20, including
        // every accepted proposal and the bonus; no target-only oracle is needed.
        let expected = Array(repeating: 20, count: 20)
        for enabled in [false, true] {
            let drafter = SpanDrafter(target: target, tokens: expected)
            let kinds = target.cbv2LayerKinds
            let engine = EngineV2(
                model: CBv2SteppableLanguageModelAdapter(target), layerKinds: kinds,
                backend: CBv2ContiguousKVBackend(config: .init(bytesCapacity: 1 << 26)),
                cacheProvider: CBv2LayerCacheBank(layerKinds: kinds),
                mtpDrafter: drafter,
                mtpConfig: .init(
                    enabled: true, maxDraftTokens: 3, fixedDraftTokens: 3,
                    verificationMode: mode, maxAutomaticRectangularTokens: 4,
                    freeSpanSpeculation: enabled))
            let result = await cbv2SchedCollect(
                try engine.submit(
                    .init(
                        id: .init(2), promptTokens: [1, 2, 3], sampling: .init(temperature: 0),
                        maxTokens: 20, stopTokens: [255], tokenConstraint: SingletonFreeConstraint()
                    )))
            let metrics = try #require(engine.mtpMetricsSnapshot())
            await engine.shutdown()
            #expect(result.tokens == expected)
            #expect(result.finishReason == .length)
            if enabled {
                #expect(metrics.acceptedTokens > 0)
                if mode != .serialTarget { #expect(metrics.rectangularVerificationRounds > 0) }
            } else {
                #expect(metrics.rounds == 0 && drafter.starts.isEmpty)
            }
        }
    }
}

// Composition of #409 (grammar verification) and #413 (free spans): a row in a
// free span takes the pure preview, a protected-span row takes grammar
// verification, and no row takes both in one round (a doubly confirmed token
// would advance the grammar twice and fail the protected span).
extension CBv2FreeSpanTests {
    private func makeSpanTarget() throws -> Gemma4TextModel {
        let json = #"""
            {"model_type":"gemma4_text","hidden_size":64,"num_hidden_layers":6,
             "intermediate_size":128,"num_attention_heads":2,"head_dim":32,
             "global_head_dim":32,"num_key_value_heads":1,"num_kv_shared_layers":2,
             "layer_types":["sliding_attention","full_attention","full_attention",
                            "sliding_attention","sliding_attention","full_attention"],
             "sliding_window":16,"final_logit_softcapping":30.0,
             "tie_word_embeddings":false,"vocab_size":256,"vocab_size_per_layer_input":256,
             "rms_norm_eps":1e-6,"hidden_size_per_layer_input":0,"use_double_wide_mlp":false}
            """#
        let target = Gemma4TextModel(
            try JSONDecoder().decode(
                Gemma4TextConfiguration.self, from: Data(json.utf8)))
        stabilizeCBv2MTPGreedyCycleTarget(target)
        eval(target)
        return target
    }

    private func makeSpanEngine(
        target: Gemma4TextModel, drafter: (any CBv2MTPDrafter)?,
        mode: CBv2MTPVerificationMode, grammar: Bool, spans: Bool, drafts: Int = 3
    ) -> EngineV2 {
        let kinds = target.cbv2LayerKinds
        return EngineV2(
            model: CBv2SteppableLanguageModelAdapter(target), layerKinds: kinds,
            backend: CBv2ContiguousKVBackend(config: .init(bytesCapacity: 1 << 26)),
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds),
            mtpDrafter: drafter,
            mtpConfig: .init(
                enabled: drafter != nil, maxDraftTokens: 3, fixedDraftTokens: drafts,
                verificationMode: mode, maxAutomaticRectangularTokens: 8,
                constrainedSpeculation: grammar, freeSpanSpeculation: spans))
    }

    @Test(arguments: [
        CBv2MTPVerificationMode.serialTarget, .rectangular, .rectangularExact, .automatic,
    ])
    func grammarVerificationAndFreeSpansComposeExactly(mode: CBv2MTPVerificationMode)
        async throws
    {
        let target = try makeSpanTarget()
        let expected = [4, 5, 6, 7, 8, 9, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33]
        for (grammar, spans) in [(true, false), (false, true), (true, true)] {
            let drafter = SpanDrafter(target: target, tokens: expected)
            let engine = makeSpanEngine(
                target: target, drafter: drafter, mode: mode, grammar: grammar, spans: spans)
            let result = await cbv2SchedCollect(
                try engine.submit(
                    .init(
                        id: .init(3), promptTokens: [1, 2, 3], sampling: .init(temperature: 0),
                        maxTokens: 20, stopTokens: [255], tokenConstraint: SpanConstraint())))
            let metrics = try #require(engine.mtpMetricsSnapshot())
            await engine.shutdown()
            #expect(result.tokens == expected, "grammar \(grammar) spans \(spans)")
            #expect(result.finishReason == .length, "grammar \(grammar) spans \(spans)")
            #expect(metrics.acceptedTokens > 0, "grammar \(grammar) spans \(spans)")
        }
    }

    @Test(arguments: [
        CBv2MTPVerificationMode.serialTarget, .rectangular, .rectangularExact, .automatic,
    ])
    func composedOptInsKeepMixedBatchRowsExact(mode: CBv2MTPVerificationMode) async throws {
        let target = try makeSpanTarget()
        let constrainedPath = [
            4, 5, 6, 7, 8, 9, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
        ]
        func constrained() -> CBv2Request {
            .init(
                id: .init(4), promptTokens: [1, 2, 3], sampling: .init(temperature: 0),
                maxTokens: 20, stopTokens: [255], tokenConstraint: SpanConstraint())
        }
        func ordinary() -> CBv2Request {
            .init(
                id: .init(5), promptTokens: [1, 2, 3, 4], sampling: .init(temperature: 0),
                maxTokens: 20, stopTokens: [255])
        }
        let oracle = makeSpanEngine(
            target: target, drafter: nil, mode: mode, grammar: false, spans: false)
        let expectedConstrained = await cbv2SchedCollect(try oracle.submit(constrained()))
        let expectedOrdinary = await cbv2SchedCollect(try oracle.submit(ordinary()))
        await oracle.shutdown()
        #expect(expectedConstrained.tokens == constrainedPath)

        let engine = makeSpanEngine(
            target: target, drafter: SpanDrafter(target: target, tokens: constrainedPath),
            mode: mode, grammar: true, spans: true)
        let constrainedStream = try engine.submit(constrained())
        let ordinaryStream = try engine.submit(ordinary())
        let actualConstrained = await cbv2SchedCollect(constrainedStream)
        let actualOrdinary = await cbv2SchedCollect(ordinaryStream)
        let metrics = try #require(engine.mtpMetricsSnapshot())
        await engine.shutdown()

        #expect(actualConstrained.tokens == expectedConstrained.tokens)
        #expect(actualConstrained.finishReason == expectedConstrained.finishReason)
        #expect(actualOrdinary.tokens == expectedOrdinary.tokens)
        #expect(actualOrdinary.finishReason == expectedOrdinary.finishReason)
        #expect(metrics.rounds > 0)
    }
}

/// A thought that must leave `reserve` output tokens for its answer, as a JSON
/// answer after thinking does: free until then, `close` alone from there on.
private final class ReservedThoughtConstraint: CBv2FreeSpanTokenConstraint, @unchecked Sendable {
    static let close = 100
    let mode = CBv2TokenConstraintMode.auto
    let initialState = 0
    let maxTokens = 24
    let fallbackTokenID = 255
    let reserve: Int

    init(reserve: Int) { self.reserve = reserve }

    private func mustEnd(_ state: Int, _ remainingTokens: Int) -> Bool {
        state == 0 && remainingTokens <= reserve
    }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        guard remainingTokens > 0 else { return [] }
        return mustEnd(state, remainingTokens) ? [Self.close] : Array(0 ..< 255)
    }

    func maskCacheKey(state: Int, remainingTokens: Int) -> Int? {
        guard remainingTokens > 0 else { return nil }
        return mustEnd(state, remainingTokens) ? -1 : state
    }

    func nextState(state: Int, tokenID: Int) -> Int? {
        guard (0 ..< 255).contains(tokenID) else { return nil }
        return state == 0 && tokenID == Self.close ? 1 : state
    }

    func isFreeSpan(state: Int) -> Bool { state == 0 }
    func isFreeSpanContinuation(state: Int, tokenID: Int) -> Bool {
        state == 0 && tokenID != Self.close && (0 ..< 255).contains(tokenID)
    }
}

extension CBv2FreeSpanTests {
    /// The thought ends at the same token with 0, 1, 2 and 3 drafts, wherever
    /// in a step its limit falls, alone and beside other rows.
    @Test(arguments: [
        CBv2MTPVerificationMode.serialTarget, .rectangular, .rectangularExact, .automatic,
    ])
    func aThoughtEndsAtItsLimitAtEveryDraftDepth(mode: CBv2MTPVerificationMode) async throws {
        let target = try makeSpanTarget()
        // The target counts up by one, and the script drafts exactly that.
        let script = Array(4 ..< 40)
        func thought(_ id: UInt64, prompt: [Int], reserve: Int) -> CBv2Request {
            .init(
                id: .init(id), promptTokens: prompt, sampling: .init(temperature: 0),
                maxTokens: 24, stopTokens: [255],
                tokenConstraint: ReservedThoughtConstraint(reserve: reserve))
        }
        func output(prompt: Int, reserve: Int) -> [Int] {
            let free = 24 - reserve
            return Array((prompt + 1) ..< (prompt + 1 + free))
                + (0 ..< reserve).map { ReservedThoughtConstraint.close + $0 }
        }
        for drafts in 0 ... 3 {
            for reserve in 6 ... 9 {
                for company in [false, true] {
                    let engine = makeSpanEngine(
                        target: target,
                        drafter: drafts == 0 ? nil : SpanDrafter(target: target, tokens: script),
                        mode: mode, grammar: false, spans: true, drafts: max(1, drafts))
                    let first = try engine.submit(
                        thought(6, prompt: [1, 2, 3], reserve: reserve))
                    var neighbours: [(AsyncStream<CBv2Event>, [Int])] = []
                    if company {
                        neighbours = [
                            (
                                try engine.submit(
                                    .init(
                                        id: .init(7), promptTokens: [1, 2, 3, 4],
                                        sampling: .init(temperature: 0), maxTokens: 24,
                                        stopTokens: [255])), Array(5 ..< 29)
                            ),
                            (
                                try engine.submit(
                                    thought(8, prompt: [1, 2, 3, 4, 5], reserve: reserve + 1)),
                                output(prompt: 5, reserve: reserve + 1)
                            ),
                        ]
                    }
                    let label: Comment = "drafts \(drafts) reserve \(reserve) company \(company)"
                    let result = await cbv2SchedCollect(first)
                    #expect(result.tokens == output(prompt: 3, reserve: reserve), label)
                    #expect(result.finishReason == .length, label)
                    for (stream, expected) in neighbours {
                        #expect(await cbv2SchedCollect(stream).tokens == expected, label)
                    }
                    let metrics = engine.mtpMetricsSnapshot()
                    await engine.shutdown()
                    if drafts > 0 { #expect(try #require(metrics).acceptedTokens > 0, label) }
                }
            }
        }
    }
}
