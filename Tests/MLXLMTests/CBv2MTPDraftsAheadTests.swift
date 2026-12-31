// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXRandom
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// `CBv2MTPDraftsAhead`: the next round's drafts run behind the running round,
/// from an outcome only the GPU knows yet. Answers never change, and what the
/// drafter is given is what the host would have given it.
@Suite("CBv2 MTP drafts ahead", .serialized)
struct CBv2MTPDraftsAheadTests {
    private static let vocabulary = 256

    /// Proposes the target's answer with a wrong token now and then, from the
    /// anchor it is given, and checks the token it is given against that anchor.
    private final class Scripted: CBv2MTPAheadDrafter, CBv2MTPStepGrammarSource {
        private final class Cursor: CBv2MTPPreparedCapture {
            let anchors: MLXArray
            var step = 0
            init(_ anchors: MLXArray) { self.anchors = anchors }
        }

        private let script: MLXArray
        private let promptLength: Int
        private let wrongEvery: Int
        let draftsAhead: Bool
        let masksGrammarInStep: Bool
        let mtpTargetIdentity: ObjectIdentifier?
        var supportsTargetPrefixAcceptance: Bool { true }
        /// Engine queue only, read after shutdown: 1 for each wrong seed token.
        private(set) var wrongSeeds: [MLXArray] = []
        private(set) var preparedAhead = 0

        init(
            _ script: [Int], promptLength: Int, wrongEvery: Int, ahead: Bool,
            target: Gemma4TextModel, inStep: Bool = true
        ) {
            masksGrammarInStep = inStep
            self.script = MLXArray(script.map(Int32.init) + [Int32](repeating: 0, count: 64))
            self.promptLength = promptLength
            self.wrongEvery = wrongEvery
            draftsAhead = ahead
            mtpTargetIdentity = ObjectIdentifier(target)
        }

        func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture {
            Cursor(MLXArray(rows.map { Int32($0.anchor) }))
        }

        func prepareAhead(
            rows: [CBv2MTPRowCapture], anchors: MLXArray
        ) -> CBv2MTPPreparedCapture {
            preparedAhead += 1
            return Cursor(anchors)
        }

        func draftStep(
            tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
        ) -> (tokens: MLXArray, hidden: MLXArray) {
            let cursor = prepared as! Cursor
            defer { cursor.step += 1 }
            let index = cursor.anchors - Int32(promptLength) + Int32(cursor.step)
            if cursor.step == 0 {
                wrongSeeds.append((tokens.reshaped([-1]) .!= script[index]).asType(.int32))
            }
            let next = script[index + 1]
            let wrong = ((index + 1) % Int32(wrongEvery)) .== 0
            return (
                MLX.where(wrong, (next + 1) % Int32(CBv2MTPDraftsAheadTests.vocabulary), next)
                    .asType(.int32), hidden
            )
        }
    }

    private func text(_ model: String, _ hidden: Int, _ layers: [String], shared: Int, vocab: Int)
        -> String
    {
        """
        {"model_type": "\(model)", "hidden_size": \(hidden), "num_hidden_layers": \(layers.count),
         "intermediate_size": 128, "num_attention_heads": 4, "head_dim": 64, "global_head_dim": 64,
         "num_key_value_heads": 2, "num_kv_shared_layers": \(shared),
         "layer_types": [\(layers.map { "\"\($0)_attention\"" }.joined(separator: ", "))],
         "sliding_window": 16, "final_logit_softcapping": 30.0, "tie_word_embeddings": true,
         "vocab_size": \(vocab), "vocab_size_per_layer_input": \(vocab), "rms_norm_eps": 1e-6,
         "hidden_size_per_layer_input": 0, "use_double_wide_mlp": false}
        """
    }

    private func models() throws -> (Gemma4TextModel, Gemma4AssistantDraftModel) {
        MLXRandom.seed(0xA4EA)
        let layers = ["sliding", "full", "sliding", "full"]
        let target = Gemma4TextModel(
            try JSONDecoder.json5().decode(
                Gemma4TextConfiguration.self,
                from: Data(text("gemma4_text", 64, layers, shared: 0, vocab: Self.vocabulary).utf8))
        )
        let drafter = try Gemma4AssistantDraftModel(
            config: try JSONDecoder.json5().decode(
                Gemma4AssistantConfiguration.self,
                from: Data(
                    """
                    {"model_type": "gemma4_assistant", "backbone_hidden_size": 64,
                     "use_ordered_embeddings": false, "num_centroids": 16,
                     "centroid_intermediate_top_k": 4, "text_config":
                     \(text("gemma4_text", 32, ["sliding", "full"], shared: 2, vocab: Self.vocabulary))}
                    """.utf8)))
        eval(target, drafter)
        return (target, drafter)
    }

    private func engine(
        _ target: Gemma4TextModel, _ drafter: (any CBv2MTPDrafter)?, k: Int = 2,
        constrained: Bool = false
    ) throws -> EngineV2 {
        let kinds = target.cbv2LayerKinds
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: PagedKVPoolConfig(
                capacityBytes: 16 << 20, dtype: .float32, maxPrefillChunk: 16,
                nominalMaxSequenceLength: 512, segmentSizeBytes: 2 * 16 * 2 * 2 * 64 * 4))
        var mtpConfig = CBv2MTPConfig(
            enabled: drafter != nil, maxDraftTokens: k, maxSpeculativeBatch: 4,
            fixedDraftTokens: k, verificationMode: .rectangular,
            maxAutomaticRectangularTokens: 16, constrainedSpeculation: constrained)
        mtpConfig.constrainedSpeculationNeedsPreview = constrained
        return EngineV2(
            model: CBv2SteppableLanguageModelAdapter(target), layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
            schedulerConfig: CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 256, prefillChunkSize: 16,
                maxWaiting: 16),
            mtpDrafter: drafter, mtpConfig: mtpConfig)
    }

    private func request(
        _ id: UInt64, _ prompt: [Int], tokens: Int = 48, temperature: Float = 0,
        stop: Set<Int> = []
    ) -> CBv2Request {
        CBv2Request(
            id: .init(id), promptTokens: prompt,
            sampling: .init(temperature: temperature, topP: 0.95, seed: 11 + id),
            maxTokens: tokens, stopTokens: stop)
    }

    private func answers(_ engine: EngineV2, _ requests: [CBv2Request]) async throws -> [[Int]] {
        let streams = try cbv2SubmitTogether(engine, requests)
        var found = [[Int]](repeating: [], count: requests.count)
        await withTaskGroup(of: (Int, [Int]).self) { group in
            for (index, stream) in streams.enumerated() {
                group.addTask {
                    (index, await cbv2SchedCollect(stream, timeoutSeconds: 60).tokens)
                }
            }
            for await (index, tokens) in group { found[index] = tokens }
        }
        return found
    }

    private func counts() -> (taken: UInt64, dropped: UInt64) {
        func sum(_ way: CBv2WayCounts.Way) -> UInt64 {
            CBv2WayCounts.bySize(way).values.reduce(0, +)
        }
        return (sum(.draftsAhead), sum(.draftsAheadDropped))
    }

    @Test func aRoundTakesThemOnlyIfEveryRowWentOnAsAssumed() {
        let (a, b) = (CBv2RequestID(1), CBv2RequestID(2))
        var ahead = CBv2MTPDraftsAhead(rows: [(a, 100), (b, 40)], k: 2, drafts: [])
        #expect(!ahead.fits([(a, 101), (b, 41)], k: 2), "not counted yet")
        ahead.accepted = [a: 2, b: 0]
        #expect(ahead.fits([(a, 103), (b, 41)], k: 2))
        #expect(!ahead.fits([(a, 103), (b, 41)], k: 1), "another depth")
        #expect(!ahead.fits([(b, 41), (a, 103)], k: 2), "another order")
        #expect(!ahead.fits([(a, 103)], k: 2), "a row left")
        #expect(!ahead.fits([(a, 103), (b, 41), (.init(3), 9)], k: 2), "a row joined")
        #expect(!ahead.fits([(a, 102), (b, 41)], k: 2), "cut short")
        #expect(!ahead.fits([(a, 103), (b, 42)], k: 2), "a plain step in between")
    }

    /// The GPU's outcome is the host's: token, anchor and drafts are right for
    /// every number of accepted drafts, alone and with rows at other places.
    @Test(arguments: [1, 3], [1, 2, 3])
    func theDrafterGetsTheRoundsOutcome(_ rows: Int, _ k: Int) async throws {
        let (target, _) = try models()
        let prompt = makePromptTokens(length: 40, seed: 5, vocabSize: Self.vocabulary)
        let plain = try engine(target, nil)
        let script = try await answers(plain, [request(1, prompt, tokens: 60)])[0]
        await plain.shutdown()
        #expect(script.count == 60)
        var accepted: [Bool: Int] = [:]
        for ahead in [false, true] {
            let drafter = Scripted(
                script, promptLength: prompt.count, wrongEvery: 4, ahead: ahead, target: target)
            let drafting = try engine(target, drafter, k: k)
            let before = counts()
            let found = try await answers(
                drafting, (0 ..< rows).map { request(UInt64(10 + $0), prompt, tokens: 60) })
            accepted[ahead] = try #require(drafting.mtpMetricsSnapshot()).acceptedTokens
            await drafting.shutdown()
            #expect(found.allSatisfy { $0 == script }, "ahead \(ahead)")
            #expect(drafter.wrongSeeds.reduce(0) { $0 + $1.sum().item(Int.self) } == 0)
            let after = counts()
            #expect((after.taken > before.taken) == ahead)
            #expect((drafter.preparedAhead > 0) == ahead)
        }
        // Alone the rounds are the same; in company rows join at other moments.
        if rows == 1 { #expect(accepted[true] == accepted[false]) }
        #expect((accepted[true] ?? 0) > 0)
    }

    /// Under a grammar: masks in the verify step make the round's target tokens the constrained
    /// ones, so the next drafts can run behind it; tokens drawn at finalize are not on the GPU
    /// yet, and nothing is sent ahead. Either way the answers are those of plain steps.
    @Test(arguments: [1, 3], [true, false])
    func constrainedRoundsDraftAheadWhereTheStepDraws(_ rows: Int, _ inStep: Bool) async throws {
        let (target, _) = try models()
        let prompt = makePromptTokens(length: 40, seed: 5, vocabSize: Self.vocabulary)
        func item(_ id: UInt64) -> CBv2Request {
            var item = request(id, prompt, tokens: 60)
            item.tokenConstraint = CBv2QuarterConstraint(maxTokens: 60)
            return item
        }
        let plain = try engine(target, nil)
        let script = try await answers(plain, [item(1)])[0]
        await plain.shutdown()
        #expect(script.count == 60)
        for ahead in [false, true] {
            let drafter = Scripted(
                script, promptLength: prompt.count, wrongEvery: 4, ahead: ahead, target: target,
                inStep: inStep)
            let drafting = try engine(target, drafter, constrained: true)
            let before = counts()
            let found = try await answers(drafting, (0 ..< rows).map { item(UInt64(20 + $0)) })
            let metrics = try #require(drafting.mtpMetricsSnapshot())
            await drafting.shutdown()
            #expect(found.allSatisfy { $0 == script }, "ahead \(ahead)")
            #expect(metrics.acceptedTokens > 0)
            #expect(drafter.wrongSeeds.reduce(0) { $0 + $1.sum().item(Int.self) } == 0)
            #expect((counts().taken > before.taken) == (ahead && inStep))
            let drawn = metrics.controllerFallbacks["grammar_drawn_in_step"] ?? 0
            #expect((drawn > 0) == inStep)
        }
    }

    /// `DARKBLOOM_GEMMA4_MTP_EXACT_JSON`: behind the rounds of a grammar row that
    /// writes alone, and only there. Those are the words of plain steps in either number
    /// format; other rounds promise that only where float32 matmuls stay float32.
    @Test func exactLoneGrammarRoundsDraftAhead() async throws {
        let (target, model) = try models()
        let prompt = makePromptTokens(length: 40, seed: 7, vocabSize: Self.vocabulary)
        func item(_ id: UInt64, _ grammar: Bool) -> CBv2Request {
            var item = request(id, prompt, tokens: 40)
            if grammar { item.tokenConstraint = CBv2QuarterConstraint(maxTokens: 40) }
            return item
        }
        for exact in [false, true] {
            let drafter = try Gemma4CBv2MTPDrafter(
                drafter: model, target: target, batchesVerifyColumnsAsDecodeRows: nil,
                exactJSON: exact)
            #expect(!drafter.draftsAhead)
            for (rows, grammar) in [(1, true), (1, false), (2, true)] {
                func requests() -> [CBv2Request] {
                    (0 ..< rows).map { item(UInt64(30 + $0), grammar) }
                }
                let plain = try engine(target, nil)
                let expected = try await answers(plain, requests())
                await plain.shutdown()
                let drafting = try engine(target, drafter, constrained: true)
                let before = counts()
                let pairs = CBv2WayCounts.bySize(.draftsAhead)[2]
                let found = try await answers(drafting, requests())
                let what: Comment = "exact \(exact), \(rows) rows, grammar \(grammar)"
                if exact && rows == 1 && grammar || !MatmulPrecision.isReducedFloat32 {
                    #expect(found == expected, what)
                } else if found != expected {
                    let at = zip(found[0], expected[0]).enumerated()
                        .first { $0.element.0 != $0.element.1 }?.offset
                    print("[ahead-test] coarse matmuls, \(what): other word at \(at ?? -1)")
                }
                #expect(try #require(drafting.mtpMetricsSnapshot()).rounds > 0)
                await drafting.shutdown()
                #expect(CBv2WayCounts.bySize(.draftsAhead)[2] == pairs, what)
                // Two rows that start apart leave one alone.
                if rows == 1 {
                    #expect((counts().taken > before.taken) == (exact && grammar))
                }
            }
        }
    }

    /// `Gemma4GroupRounds`: one choice turns the four parts on, a part's own
    /// switch takes it out again, and without it nothing changes. The answers are
    /// those of plain steps.
    @Test func oneChoiceTurnsOnWhatGroupsNeed() async throws {
        let (target, model) = try models()
        let drafter = try Gemma4CBv2MTPDrafter(drafter: model, target: target)
        func parts() -> [Bool] {
            [
                drafter.commitsAcceptedPrefixPerRow, drafter.batchesVerifyColumnsAsDecodeRows,
                drafter.verifySortMinimumAssignments != nil, drafter.draftsAhead,
            ]
        }
        #expect(parts() == [false, false, false, false])
        let keys = [
            Gemma4MTPRowWidths.environmentKey, Gemma4MTPColumnsAsRows.environmentKey,
            Gemma4CBv2MTPDrafter.wideWindowsKey, Gemma4CBv2MTPDrafter.draftsAheadKey,
        ]
        for (index, key) in keys.enumerated() {
            drafter.groupRounds = Gemma4GroupRounds(environment: [key: "0"])
            #expect(parts() == keys.indices.map { $0 != index }, "\(key)")
        }
        drafter.groupRounds = Gemma4GroupRounds(
            environment: [Gemma4MTPColumnsAsRows.environmentKey: "lone", keys[0]: ""])
        #expect(parts() == [true, true, true, true])

        let prompts = [30, 90, 60, 20].enumerated().map {
            makePromptTokens(length: $1, seed: UInt64(41 + $0), vocabSize: Self.vocabulary)
        }
        for temperature in [Float(0), 1] {
            func requests() -> [CBv2Request] {
                prompts.enumerated().map {
                    request(UInt64(60 + $0), $1, tokens: 24 + 9 * $0, temperature: temperature)
                }
            }
            let plain = try engine(target, nil)
            let expected = try await answers(plain, requests())
            await plain.shutdown()
            let drafting = try engine(target, drafter, k: 1)
            let before = counts()
            #expect(try await answers(drafting, requests()) == expected, "at \(temperature)")
            await drafting.shutdown()
            #expect(counts().taken > before.taken)
        }
    }

    /// Gemma's own drafter: one to four requests that start and end at different
    /// moments, greedy and seeded, with and without a stop token.
    @Test(arguments: [1, 2, 4], [Float(0), 1])
    func answersAreThoseWithoutIt(_ rows: Int, _ temperature: Float) async throws {
        let (target, model) = try models()
        let prompts = [30, 90, 60, 20].enumerated().map {
            makePromptTokens(length: $1, seed: UInt64(21 + $0), vocabSize: Self.vocabulary)
        }
        func requests(stop: Set<Int>) -> [CBv2Request] {
            (0 ..< rows).map {
                request(
                    UInt64(30 + $0), prompts[$0], tokens: 24 + 9 * $0, temperature: temperature,
                    stop: stop)
            }
        }
        let plain = try engine(target, nil)
        let free = try await answers(plain, requests(stop: []))
        await plain.shutdown()
        // A token from the middle of the first answer ends it there.
        for stop in [[], [free[0][12]]] as [Set<Int>] {
            var found: [Bool: [[Int]]] = [:]
            for ahead in [false, true] {
                let drafter = try Gemma4CBv2MTPDrafter(
                    drafter: model, target: target, batchesVerifyColumnsAsDecodeRows: true,
                    draftsAhead: ahead)
                let drafting = try engine(target, drafter)
                let before = counts()
                found[ahead] = try await answers(drafting, requests(stop: stop))
                await drafting.shutdown()
                #expect((counts().taken > before.taken) == ahead)
            }
            #expect(found[true] == found[false], "stop \(stop)")
            if stop.isEmpty { #expect(found[true] == free) }
        }
    }
}
