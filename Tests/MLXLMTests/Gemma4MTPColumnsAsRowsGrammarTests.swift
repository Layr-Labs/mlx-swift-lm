// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXRandom
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// Grammar bridge with two allowed tokens per state, so the sampled token
/// depends on the masked target logits and exercises grammar-mask composition
/// rather than a fixed path.
private final class Gemma4ColumnsBranchConstraint: CBv2TokenConstraint, @unchecked Sendable {
    let mode: CBv2TokenConstraintMode = .required
    let initialState = 0
    let fallbackTokenID = 0
    let maxTokens: Int
    private let lock = NSLock()
    private var maskBuilds = 0
    private var transitions = 0

    init(maxTokens: Int) {
        self.maxTokens = maxTokens
    }

    var maskBuildCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return maskBuilds
    }

    var transitionCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return transitions
    }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        lock.lock()
        defer { lock.unlock() }
        maskBuilds += 1
        guard remainingTokens > 0 else { return [] }
        let base = 9 + state * 7
        return [base, base + 1]
    }

    func nextState(state: Int, tokenID: Int) -> Int? {
        lock.lock()
        defer { lock.unlock() }
        transitions += 1
        guard state < maxTokens else { return nil }
        let base = 9 + state * 7
        return tokenID == base || tokenID == base + 1 ? state + 1 : nil
    }
}

/// Forwards a scripted drafter with the Gemma 4 column-batching choice, which
/// the plain scripted drafter does not expose.
private final class Gemma4ColumnsDrafterOverride: CBv2MTPDrafter {
    private let base: any CBv2MTPDrafter
    let batchesVerifyColumnsAsDecodeRows: Bool

    init(base: any CBv2MTPDrafter, batchesVerifyColumnsAsDecodeRows: Bool) {
        self.base = base
        self.batchesVerifyColumnsAsDecodeRows = batchesVerifyColumnsAsDecodeRows
    }

    var mtpTargetIdentity: ObjectIdentifier? { base.mtpTargetIdentity }
    var supportsTargetPrefixAcceptance: Bool { base.supportsTargetPrefixAcceptance }
    var supportsEarlyDraftSubmission: Bool { base.supportsEarlyDraftSubmission }

    func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture {
        base.prepare(rows: rows)
    }

    func draftStep(
        tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        base.draftStep(tokens: tokens, hidden: hidden, prepared: prepared)
    }
}

/// `DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS`: Gemma 4 CBv2 rectangular MTP
/// verification attends each `(row, column)` pair through one segmented decode
/// dispatch per KV-owning paged layer. Grammar-constrained rows still compose
/// their per-column masks through the ordinary sampler on those logits. Both
/// paths must emit the oracle's tokens, keep grammar internment to committed
/// transitions, and leave the default-off path untouched.
@Suite("Gemma 4 MTP columns-as-rows grammar composition", .serialized)
struct Gemma4MTPColumnsAsRowsGrammarTests {
    private let vocabSize = 256
    private let k = 2

    private func targetConfig() throws -> Gemma4TextConfiguration {
        let json = """
            {
                "model_type": "gemma4_text",
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 2,
                "head_dim": 64,
                "global_head_dim": 64,
                "num_key_value_heads": 1,
                "num_kv_shared_layers": 0,
                "layer_types": ["sliding_attention", "full_attention",
                                "sliding_attention", "full_attention"],
                "sliding_window": 16,
                "final_logit_softcapping": 30.0,
                "tie_word_embeddings": true,
                "vocab_size": \(vocabSize),
                "vocab_size_per_layer_input": \(vocabSize),
                "rms_norm_eps": 1e-6,
                "hidden_size_per_layer_input": 0,
                "use_double_wide_mlp": false
            }
            """
        return try JSONDecoder.json5().decode(
            Gemma4TextConfiguration.self, from: Data(json.utf8))
    }

    private func drafterConfig() throws -> Gemma4AssistantConfiguration {
        let json = """
            {
                "model_type": "gemma4_assistant",
                "backbone_hidden_size": 64,
                "use_ordered_embeddings": false,
                "num_centroids": 16,
                "centroid_intermediate_top_k": 4,
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 32,
                    "num_hidden_layers": 2,
                    "intermediate_size": 64,
                    "num_attention_heads": 2,
                    "head_dim": 64,
                    "global_head_dim": 64,
                    "num_key_value_heads": 1,
                    "num_kv_shared_layers": 2,
                    "layer_types": ["sliding_attention", "full_attention"],
                    "sliding_window": 16,
                    "final_logit_softcapping": null,
                    "tie_word_embeddings": true,
                    "vocab_size": \(vocabSize),
                    "vocab_size_per_layer_input": \(vocabSize),
                    "rms_norm_eps": 1e-6,
                    "hidden_size_per_layer_input": 0,
                    "use_double_wide_mlp": false
                }
            }
            """
        return try JSONDecoder.json5().decode(
            Gemma4AssistantConfiguration.self, from: Data(json.utf8))
    }

    /// Production-shaped target: GQA (4 query, 2 KV heads), six alternating
    /// sliding/full layers with two KV-shared layers.
    private func kvSharedTargetConfig() throws -> Gemma4TextConfiguration {
        let json = """
            {
                "model_type": "gemma4_text",
                "hidden_size": 64,
                "num_hidden_layers": 6,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "head_dim": 64,
                "global_head_dim": 64,
                "num_key_value_heads": 2,
                "num_kv_shared_layers": 2,
                "layer_types": ["sliding_attention", "full_attention",
                                "sliding_attention", "full_attention",
                                "sliding_attention", "full_attention"],
                "sliding_window": 16,
                "final_logit_softcapping": 30.0,
                "tie_word_embeddings": true,
                "vocab_size": \(vocabSize),
                "vocab_size_per_layer_input": \(vocabSize),
                "rms_norm_eps": 1e-6,
                "hidden_size_per_layer_input": 0,
                "use_double_wide_mlp": false
            }
            """
        return try JSONDecoder.json5().decode(
            Gemma4TextConfiguration.self, from: Data(json.utf8))
    }

    private func kvSharedDrafterConfig() throws -> Gemma4AssistantConfiguration {
        let json = """
            {
                "model_type": "gemma4_assistant",
                "backbone_hidden_size": 64,
                "use_ordered_embeddings": false,
                "num_centroids": 16,
                "centroid_intermediate_top_k": 4,
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 32,
                    "num_hidden_layers": 2,
                    "intermediate_size": 64,
                    "num_attention_heads": 2,
                    "head_dim": 64,
                    "global_head_dim": 64,
                    "num_key_value_heads": 2,
                    "num_kv_shared_layers": 2,
                    "layer_types": ["sliding_attention", "full_attention"],
                    "sliding_window": 16,
                    "final_logit_softcapping": null,
                    "tie_word_embeddings": true,
                    "vocab_size": \(vocabSize),
                    "vocab_size_per_layer_input": \(vocabSize),
                    "rms_norm_eps": 1e-6,
                    "hidden_size_per_layer_input": 0,
                    "use_double_wide_mlp": false
                }
            }
            """
        return try JSONDecoder.json5().decode(
            Gemma4AssistantConfiguration.self, from: Data(json.utf8))
    }

    private func makeEngine(
        target: Gemma4TextModel, mtpDrafter: (any CBv2MTPDrafter)?, probe: Int? = nil
    ) throws -> (engine: EngineV2, caches: [PagedLayerCache]) {
        let kinds = target.cbv2LayerKinds
        let maxKVHeads = kinds.map(\.kvHeads).max() ?? 1
        let maxHeadDim = kinds.map { max($0.headDim, $0.valueHeadDim) }.max() ?? 64
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: PagedKVPoolConfig(
                capacityBytes: 16 << 20, dtype: .float32, maxPrefillChunk: 16,
                nominalMaxSequenceLength: 512,
                segmentSizeBytes: 2 * 16 * 2 * maxKVHeads * maxHeadDim * 4))
        let caches = backend.makeLayerCaches()
        let engine = EngineV2(
            model: CBv2SteppableLanguageModelAdapter(target),
            layerKinds: kinds,
            backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: caches),
            schedulerConfig: CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 256,
                prefillChunkSize: 16, maxWaiting: 16),
            mtpDrafter: mtpDrafter,
            mtpConfig: CBv2MTPConfig(
                enabled: mtpDrafter != nil, maxDraftTokens: k, maxSpeculativeBatch: 4,
                fixedDraftTokens: probe == nil ? k : nil, verificationMode: .rectangular,
                maxAutomaticRectangularTokens: 8, constrainedSpeculation: true,
                requestProbeDepth: probe))
        return (engine, caches)
    }

    private func greedyRequest(
        id: UInt64, prompt: [Int], maxTokens: Int, stopTokens: Set<Int> = [0]
    ) -> CBv2Request {
        CBv2Request(
            id: CBv2RequestID(id), promptTokens: prompt,
            sampling: CBv2SamplingParams(temperature: 0), maxTokens: maxTokens,
            stopTokens: stopTokens)
    }

    private func run(
        _ engine: EngineV2, _ request: CBv2Request
    ) async throws -> CBv2SchedCollected {
        await cbv2SchedCollect(try engine.submit(request))
    }

    private func oracle(
        target: Gemma4TextModel, request: CBv2Request
    ) async throws -> CBv2SchedCollected {
        let (engine, _) = try makeEngine(target: target, mtpDrafter: nil)
        let result = try await run(engine, request)
        await engine.shutdown()
        return result
    }

    private func sumColumnsAsRowsCalls(_ caches: [PagedLayerCache]) -> Int {
        caches.reduce(0) { $0 + $1.mtpColumnsAsRowsCalls }
    }

    @Test func switchDefaultsOffAndInjectsThroughTheDrafter() throws {
        let on = ["1", "true", "YES", "on", " on "]
        let off = ["", "0", "false", "no", "off", "2", "onoff"]
        for raw in on {
            #expect(
                Gemma4MTPColumnsAsRows.enabled(
                    environment: ["DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS": raw]), "\(raw)")
        }
        for raw in off {
            #expect(
                !Gemma4MTPColumnsAsRows.enabled(
                    environment: ["DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS": raw]), "\(raw)")
        }
        #expect(!Gemma4MTPColumnsAsRows.enabled(environment: [:]))

        let target = Gemma4TextModel(try targetConfig())
        let drafter = try Gemma4AssistantDraftModel(config: drafterConfig())
        let bound = try Gemma4CBv2MTPDrafter(drafter: drafter, target: target)
        try Gemma4MTPColumnsAsRows.$overrideForTesting.withValue(false) {
            #expect(!bound.batchesVerifyColumnsAsDecodeRows)
            #expect(!bound.prefersBatchedRectangularAttention)
        }
        try Gemma4MTPColumnsAsRows.$overrideForTesting.withValue(true) {
            #expect(bound.batchesVerifyColumnsAsDecodeRows)
            #expect(!bound.prefersBatchedRectangularAttention)
        }
        let forcedOff = try Gemma4CBv2MTPDrafter(
            drafter: drafter, target: target, batchesVerifyColumnsAsDecodeRows: false)
        try Gemma4MTPColumnsAsRows.$overrideForTesting.withValue(true) {
            #expect(!forcedOff.batchesVerifyColumnsAsDecodeRows)
        }
        let forcedOn = try Gemma4CBv2MTPDrafter(
            drafter: drafter, target: target, batchesVerifyColumnsAsDecodeRows: true)
        try Gemma4MTPColumnsAsRows.$overrideForTesting.withValue(false) {
            #expect(forcedOn.batchesVerifyColumnsAsDecodeRows)
        }
    }

    /// `lone`: rounds of one row take the joined dispatch, rounds of two keep the
    /// loop, and the answers are the loop's.
    @Test func loneTakesOneRowOnly() throws {
        let key = Gemma4MTPColumnsAsRows.environmentKey
        for raw in ["lone", " Lone "] {
            #expect(!Gemma4MTPColumnsAsRows.enabled(environment: [key: raw]))
            #expect(Gemma4MTPColumnsAsRows.enabledForLoneRow(environment: [key: raw]))
        }
        #expect(Gemma4MTPColumnsAsRows.enabledForLoneRow(environment: [key: "1"]))
        for environment in [[:], [key: "0"], [key: "alone"]] {
            #expect(!Gemma4MTPColumnsAsRows.enabledForLoneRow(environment: environment))
        }
        let target = Gemma4TextModel(try targetConfig())
        let model = try Gemma4AssistantDraftModel(config: drafterConfig())
        let bound = try Gemma4CBv2MTPDrafter(drafter: model, target: target)
        func answers(_ drafter: Gemma4CBv2MTPDrafter) -> [Bool] {
            [1, 2, 4].map { drafter.batchesVerifyColumnsAsDecodeRows(rows: $0) }
        }
        #expect(answers(bound) == [false, false, false])
        try Gemma4MTPColumnsAsRows.$loneRowOverrideForTesting.withValue(true) {
            #expect(!bound.batchesVerifyColumnsAsDecodeRows)
            #expect(answers(bound) == [true, false, false])
            let forcedOff = try Gemma4CBv2MTPDrafter(
                drafter: model, target: target, batchesVerifyColumnsAsDecodeRows: false)
            #expect(answers(forcedOff) == [false, false, false])
        }
        Gemma4MTPColumnsAsRows.$overrideForTesting.withValue(true) {
            #expect(answers(bound) == [true, true, true])
        }
    }

    /// A single grammar-constrained row whose scripted drafts match the path:
    /// grammar masks compose over the batched-column logits, only committed
    /// transitions intern, and the off path dispatches no decode rows.
    @Test(.tags(.integration))
    func constrainedInterningPathComposesWithColumnsAsRows() async throws {
        MLXRandom.seed(0x6E50)
        let target = Gemma4TextModel(try targetConfig())
        let prompt = makePromptTokens(length: 24, seed: 71, vocabSize: vocabSize)
        let path = [41, 42, 81, 82, 121, 122, 161, 162, 201, 202, 241, 242]

        let oracleGrammar = CBv2MTPInterningConstraint(path)
        var oracleItem = greedyRequest(
            id: 900, prompt: prompt, maxTokens: path.count)
        oracleItem.tokenConstraint = oracleGrammar
        let expected = try await oracle(target: target, request: oracleItem)
        #expect(expected.tokens == path)

        var outputs: [Bool: [Int]] = [:]
        var calls: [Bool: Int] = [:]
        for columnsAsRows in [false, true] {
            let grammar = CBv2MTPInterningConstraint(path)
            let scripted = CBv2ParityScriptedDrafter(
                script: expected.tokens, promptLength: prompt.count, offset: 0,
                vocabSize: vocabSize, target: target)
            let drafter = Gemma4ColumnsDrafterOverride(
                base: scripted, batchesVerifyColumnsAsDecodeRows: columnsAsRows)
            let (engine, caches) = try makeEngine(target: target, mtpDrafter: drafter)
            var item = greedyRequest(id: 901, prompt: prompt, maxTokens: path.count)
            item.tokenConstraint = grammar
            let actual = try await run(engine, item)
            let metrics = try #require(engine.mtpMetricsSnapshot())
            let rowCalls = sumColumnsAsRowsCalls(caches)
            await engine.shutdown()

            #expect(actual.tokens == expected.tokens)
            #expect(actual.finishReason == expected.finishReason)
            #expect(actual.usage?.completionTokens == expected.usage?.completionTokens)
            #expect(grammar.confirmedTransitions == path)
            #expect(metrics.rounds > 0)
            #expect(metrics.rectangularVerificationRounds > 0)
            #expect(metrics.acceptedTokens > 0)
            outputs[columnsAsRows] = actual.tokens
            calls[columnsAsRows] = rowCalls
        }
        #expect(outputs[true] == outputs[false])
        #expect(calls[false] == 0)
        #expect((calls[true] ?? 0) > 0)
    }

    /// Forced draft mismatch: the discarded draft tokens never intern in the
    /// grammar, only the committed correction prefix does, on both dispatch
    /// paths.
    @Test(.tags(.integration))
    func forcedMismatchInternsOnlyCommittedGrammarTransitions() async throws {
        MLXRandom.seed(0x6E53)
        let target = Gemma4TextModel(try targetConfig())
        let prompt = makePromptTokens(length: 24, seed: 73, vocabSize: vocabSize)
        let path = [41, 42, 81, 82, 121, 122, 161, 162, 201, 202, 241, 242]
        let requestID: UInt64 = 902

        let oracleGrammar = CBv2MTPInterningConstraint(path)
        var oracleItem = greedyRequest(id: requestID, prompt: prompt, maxTokens: path.count)
        oracleItem.tokenConstraint = oracleGrammar
        let expected = try await oracle(target: target, request: oracleItem)
        #expect(expected.tokens == path)

        var outputs: [Bool: [Int]] = [:]
        var calls: [Bool: Int] = [:]
        for columnsAsRows in [false, true] {
            let grammar = CBv2MTPInterningConstraint(path)
            let scripted = CBv2ParityScriptedDrafter(
                script: expected.tokens, promptLength: prompt.count, offset: 1,
                vocabSize: vocabSize, target: target)
            let drafter = Gemma4ColumnsDrafterOverride(
                base: scripted, batchesVerifyColumnsAsDecodeRows: columnsAsRows)
            let (engine, caches) = try makeEngine(target: target, mtpDrafter: drafter)
            var item = greedyRequest(id: requestID, prompt: prompt, maxTokens: path.count)
            item.tokenConstraint = grammar
            let actual = try await run(engine, item)
            let metrics = try #require(engine.mtpMetricsSnapshot())
            let rowCalls = sumColumnsAsRowsCalls(caches)
            await engine.shutdown()

            #expect(actual.tokens == expected.tokens)
            #expect(actual.finishReason == expected.finishReason)
            #expect(grammar.confirmedTransitions == path)
            #expect(metrics.rounds > 0)
            #expect(metrics.rectangularVerificationRounds > 0)
            #expect(metrics.acceptedTokens == 0)
            outputs[columnsAsRows] = actual.tokens
            calls[columnsAsRows] = rowCalls
        }
        #expect(outputs[true] == outputs[false])
        #expect(calls[false] == 0)
        #expect((calls[true] ?? 0) > 0)
    }

    /// Production-shaped target with KV-shared layers, three ragged rows
    /// (one grammar-constrained, one ordinary, one constrained over the
    /// sliding window): the real Gemma 4 drafter runs rectangular rounds and
    /// the grammar mask still selects the oracle's tokens on both paths.
    @Test(.tags(.integration))
    func grammarAndOrdinaryRowsComposeWithColumnsAsRows() async throws {
        MLXRandom.seed(0x6E51)
        let target = Gemma4TextModel(try kvSharedTargetConfig())
        let draftModel = try Gemma4AssistantDraftModel(config: kvSharedDrafterConfig())
        eval(target, draftModel)
        let prompts = [
            makePromptTokens(length: 80, seed: 81, vocabSize: vocabSize),
            makePromptTokens(length: 160, seed: 82, vocabSize: vocabSize),
            makePromptTokens(length: 120, seed: 83, vocabSize: vocabSize),
        ]
        let maxTokens = 24

        func constrainedRequest(id: UInt64, prompt: [Int]) -> CBv2Request {
            var item = greedyRequest(id: id, prompt: prompt, maxTokens: maxTokens)
            item.tokenConstraint = Gemma4ColumnsBranchConstraint(maxTokens: maxTokens)
            return item
        }
        func ordinaryRequest(id: UInt64, prompt: [Int]) -> CBv2Request {
            greedyRequest(id: id, prompt: prompt, maxTokens: maxTokens, stopTokens: [255])
        }

        let expectedConstrainedA = try await oracle(
            target: target, request: constrainedRequest(id: 1, prompt: prompts[0]))
        let expectedOrdinary = try await oracle(
            target: target, request: ordinaryRequest(id: 2, prompt: prompts[1]))
        let expectedConstrainedB = try await oracle(
            target: target, request: constrainedRequest(id: 3, prompt: prompts[2]))

        var outputs: [Bool: [[Int]]] = [:]
        var calls: [Bool: Int] = [:]
        for columnsAsRows in [false, true] {
            let grammarA = Gemma4ColumnsBranchConstraint(maxTokens: maxTokens)
            let grammarB = Gemma4ColumnsBranchConstraint(maxTokens: maxTokens)
            var requestA = constrainedRequest(id: 1, prompt: prompts[0])
            requestA.tokenConstraint = grammarA
            var requestB = constrainedRequest(id: 3, prompt: prompts[2])
            requestB.tokenConstraint = grammarB
            let drafter = try Gemma4CBv2MTPDrafter(
                drafter: draftModel, target: target,
                batchesVerifyColumnsAsDecodeRows: columnsAsRows)
            let (engine, caches) = try makeEngine(target: target, mtpDrafter: drafter)
            let streamA = try engine.submit(requestA)
            let streamB = try engine.submit(ordinaryRequest(id: 2, prompt: prompts[1]))
            let streamC = try engine.submit(requestB)
            async let collectedA = cbv2SchedCollect(streamA)
            async let collectedB = cbv2SchedCollect(streamB)
            async let collectedC = cbv2SchedCollect(streamC)
            let (resultA, resultB, resultC) = await (collectedA, collectedB, collectedC)
            let metrics = try #require(engine.mtpMetricsSnapshot())
            let rowCalls = sumColumnsAsRowsCalls(caches)
            await engine.shutdown()

            #expect(resultA.tokens == expectedConstrainedA.tokens)
            #expect(resultA.finishReason == expectedConstrainedA.finishReason)
            #expect(resultB.tokens == expectedOrdinary.tokens)
            #expect(resultB.finishReason == expectedOrdinary.finishReason)
            #expect(resultC.tokens == expectedConstrainedB.tokens)
            #expect(resultC.finishReason == expectedConstrainedB.finishReason)
            #expect(grammarA.maskBuildCount > 0)
            #expect(grammarB.maskBuildCount > 0)
            #expect(grammarA.transitionCount > 0)
            #expect(grammarB.transitionCount > 0)
            #expect(metrics.rounds > 0)
            #expect(metrics.rectangularVerificationRounds > 0)
            outputs[columnsAsRows] = [
                resultA.tokens, resultB.tokens, resultC.tokens,
            ]
            calls[columnsAsRows] = rowCalls
        }
        #expect(outputs[true] == outputs[false])
        #expect(calls[false] == 0)
        #expect((calls[true] ?? 0) > 0)
    }

    /// `lone` in the engine: a request alone takes the joined dispatch, rounds of
    /// several requests never do, and every answer is the loop's.
    @Test(.tags(.integration))
    func loneRoundsAloneAttendColumnsAsRows() async throws {
        MLXRandom.seed(0x6E54)
        let target = Gemma4TextModel(try kvSharedTargetConfig())
        let model = try Gemma4AssistantDraftModel(config: kvSharedDrafterConfig())
        eval(target, model)
        func requests() -> [CBv2Request] {
            [80, 160, 120].enumerated().map { index, length in
                greedyRequest(
                    id: UInt64(40 + index),
                    prompt: makePromptTokens(
                        length: length, seed: UInt64(91 + index), vocabSize: vocabSize),
                    maxTokens: 24, stopTokens: [255])
            }
        }
        var answers: [Bool: [[Int]]] = [:]
        for lone in [false, true] {
            let drafter = try Gemma4CBv2MTPDrafter(
                drafter: model, target: target, batchesVerifyColumnsAsDecodeRows: nil,
                loneRow: lone)
            func counted() -> [Int: UInt64] { CBv2WayCounts.bySize(.draftColumns) }
            func taken(since before: [Int: UInt64]) -> [Int: UInt64] {
                counted().merging(before) { $0 - $1 }.filter { $0.value > 0 }
            }
            let (alone, _) = try makeEngine(target: target, mtpDrafter: drafter)
            var before = counted()
            var found = [try await run(alone, requests()[0]).tokens]
            #expect(try #require(alone.mtpMetricsSnapshot()).rectangularVerificationRounds > 0)
            await alone.shutdown()
            #expect(taken(since: before).keys.sorted() == (lone ? [1] : []))

            let (together, _) = try makeEngine(target: target, mtpDrafter: drafter)
            before = counted()
            let streams = try requests().map { try together.submit($0) }
            async let first = cbv2SchedCollect(streams[0])
            async let second = cbv2SchedCollect(streams[1])
            async let third = cbv2SchedCollect(streams[2])
            found += await [first.tokens, second.tokens, third.tokens]
            #expect(try #require(together.mtpMetricsSnapshot()).rounds > 0)
            await together.shutdown()
            // A request may be alone at the start or the end.
            #expect(taken(since: before).keys.allSatisfy { lone && $0 == 1 })
            answers[lone] = found
        }
        #expect(answers[true] == answers[false])
        #expect(answers[true]?.allSatisfy { !$0.isEmpty } == true)
    }

    /// `DARKBLOOM_GEMMA4_MTP_EXACT_JSON` in the engine: only a grammar row's rounds
    /// alone are plain-step windows, their columns attend in one launch, and its
    /// answer is the one without drafts, in either number format. Without the setting
    /// that holds only where float32 matmuls stay float32.
    @Test(.tags(.integration))
    func loneGrammarRoundsAreVerifiedAsPlainSteps() async throws {
        MLXRandom.seed(0x6E55)
        let target = Gemma4TextModel(try kvSharedTargetConfig())
        let model = try Gemma4AssistantDraftModel(config: kvSharedDrafterConfig())
        eval(target, model)
        let maxTokens = 16
        func request(_ id: UInt64, grammar: Bool) -> CBv2Request {
            var item = greedyRequest(
                id: id, prompt: makePromptTokens(length: 80, seed: id, vocabSize: vocabSize),
                maxTokens: maxTokens, stopTokens: grammar ? [0] : [255])
            if grammar {
                item.tokenConstraint = Gemma4ColumnsBranchConstraint(maxTokens: maxTokens)
            }
            return item
        }
        func counted(_ way: CBv2WayCounts.Way) -> UInt64 {
            CBv2WayCounts.bySize(way).values.reduce(0, +)
        }
        let expected = try await oracle(target: target, request: request(61, grammar: true))
        for exact in [false, true] {
            let drafter = try Gemma4CBv2MTPDrafter(
                drafter: model, target: target, batchesVerifyColumnsAsDecodeRows: nil,
                exactJSON: exact)
            #expect(!drafter.batchesVerifyColumnsAsDecodeRows(rows: 1))
            let (alone, caches) = try makeEngine(target: target, mtpDrafter: drafter)
            let before = counted(.exactRounds)
            let found = try await run(alone, request(61, grammar: true)).tokens
            if exact || !MatmulPrecision.isReducedFloat32 {
                #expect(found == expected.tokens, "exact \(exact)")
            } else if found != expected.tokens {
                let at = zip(found, expected.tokens).enumerated()
                    .first { $0.element.0 != $0.element.1 }?.offset
                print("[exact-test] coarse matmuls, exact false: other word at \(at ?? -1)")
            }
            #expect(try #require(alone.mtpMetricsSnapshot()).rectangularVerificationRounds > 0)
            #expect((counted(.exactRounds) > before) == exact)
            let joined = sumColumnsAsRowsCalls(caches)
            #expect((joined > 0) == exact)
            let after = counted(.exactRounds)
            #expect(try await !run(alone, request(62, grammar: false)).tokens.isEmpty)
            #expect(counted(.exactRounds) == after && sumColumnsAsRowsCalls(caches) == joined)
            await alone.shutdown()
        }
    }

    /// The engine moves to the exact rounds' own prices for a lone grammar row and
    /// back for the next request.
    @Test(.tags(.integration))
    func exactGrammarRoundsLearnTheirOwnPrices() async throws {
        MLXRandom.seed(0x6E56)
        let target = Gemma4TextModel(try kvSharedTargetConfig())
        let model = try Gemma4AssistantDraftModel(config: kvSharedDrafterConfig())
        eval(target, model)
        for exact in [false, true] {
            let drafter = try Gemma4CBv2MTPDrafter(
                drafter: model, target: target, batchesVerifyColumnsAsDecodeRows: nil,
                exactJSON: exact)
            let (engine, _) = try makeEngine(target: target, mtpDrafter: drafter, probe: 2)
            func learnsApart() throws -> Bool {
                let driver = try #require(engine.loopForTesting.mtp)
                let controller = Mirror(reflecting: driver).descendant("depthController")
                return try #require(controller as? CBv2MTPDepthController).learnsPlainStepRounds
            }
            #expect(try !learnsApart())
            for (id, grammar) in [(71, true), (72, false), (73, true), (74, false)]
                as [(UInt64, Bool)]
            {
                var item = greedyRequest(
                    id: id, prompt: makePromptTokens(length: 80, seed: id, vocabSize: vocabSize),
                    maxTokens: 16, stopTokens: grammar ? [0] : [255])
                if grammar { item.tokenConstraint = Gemma4ColumnsBranchConstraint(maxTokens: 16) }
                #expect(try await !run(engine, item).tokens.isEmpty)
                #expect(try learnsApart() == (exact && grammar))
            }
            await engine.shutdown()
        }
    }

    /// Seeded sampled constrained decoding keeps the same tokens with the
    /// batched-column dispatch as the non-speculative paged oracle and the
    /// parent per-column loop.
    @Test(.tags(.integration))
    func sampledGrammarRowComposesWithColumnsAsRows() async throws {
        MLXRandom.seed(0x6E52)
        let target = Gemma4TextModel(try kvSharedTargetConfig())
        let draftModel = try Gemma4AssistantDraftModel(config: kvSharedDrafterConfig())
        eval(target, draftModel)
        let prompt = makePromptTokens(length: 80, seed: 84, vocabSize: vocabSize)
        let maxTokens = 12
        // The seeded RNG key includes the request ID, so the oracle and both
        // switch arms use the same ID (each runs on its own fresh engine).
        let requestID: UInt64 = 951
        func request() -> CBv2Request {
            var item = CBv2Request(
                id: CBv2RequestID(requestID), promptTokens: prompt,
                sampling: CBv2SamplingParams(
                    temperature: 1.3, topP: 0.9, topK: 8, minP: 0.05, seed: 1234),
                maxTokens: maxTokens, stopTokens: [0])
            item.tokenConstraint = Gemma4ColumnsBranchConstraint(maxTokens: maxTokens)
            return item
        }
        let expected = try await oracle(target: target, request: request())
        #expect(expected.tokens.count == maxTokens)

        var outputs: [Bool: [Int]] = [:]
        var calls: [Bool: Int] = [:]
        for columnsAsRows in [false, true] {
            let grammar = Gemma4ColumnsBranchConstraint(maxTokens: maxTokens)
            var item = request()
            item.tokenConstraint = grammar
            let drafter = try Gemma4CBv2MTPDrafter(
                drafter: draftModel, target: target,
                batchesVerifyColumnsAsDecodeRows: columnsAsRows)
            let (engine, caches) = try makeEngine(target: target, mtpDrafter: drafter)
            let actual = try await run(engine, item)
            let metrics = try #require(engine.mtpMetricsSnapshot())
            let rowCalls = sumColumnsAsRowsCalls(caches)
            await engine.shutdown()

            #expect(actual.tokens == expected.tokens)
            #expect(actual.finishReason == expected.finishReason)
            #expect(grammar.maskBuildCount > 0)
            #expect(metrics.rounds > 0)
            #expect(metrics.rectangularVerificationRounds > 0)
            outputs[columnsAsRows] = actual.tokens
            calls[columnsAsRows] = rowCalls
        }
        #expect(outputs[true] == outputs[false])
        #expect(calls[false] == 0)
        #expect((calls[true] ?? 0) > 0)
    }
}
