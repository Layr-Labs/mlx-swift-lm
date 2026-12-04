// CBv2LayerSubmissionDecodeOnlyTests.swift
//
// Decode-only early layer submission
// (`CBv2EngineLoopConfig.layerSubmissionIncludesPrefill` false, or
// `DARKBLOOM_CBV2_LAYER_SUBMIT_PREFILL` unset or `0`): every step that carries prompt
// work keeps whole-graph submission, MTP rounds still submit early, and the
// tokens do not change. The scope counts read here are the engine's own, so
// a test that runs beside another one cannot see its scopes.

import Foundation
import MLX
import MLXNN
import MLXRandom
import Testing

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

/// Gemma 4 on the paged backend production uses, with its real assistant
/// drafter (the shapes of `CBv2LayerSubmissionGemma4EngineTests`).
@Suite("CBv2 layer submission, decode-only", .serialized)
struct CBv2LayerSubmissionDecodeOnlyTests {
    private let vocabSize = 256
    private let hiddenSize = 64
    private let slidingWindow = 16

    private struct Outcome {
        let tokens: [[Int]]
        let rounds: Int
        let steps: Int
        let scopeSteps: Int
        let promptStepsKept: Int
    }

    private func targetConfig() throws -> MLXLLM.Gemma4TextConfiguration {
        let json = """
            {
                "model_type": "gemma4_text",
                "hidden_size": \(hiddenSize),
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 2,
                "head_dim": 64,
                "global_head_dim": 64,
                "num_key_value_heads": 1,
                "num_kv_shared_layers": 0,
                "layer_types": ["sliding_attention", "full_attention",
                                "sliding_attention", "full_attention"],
                "sliding_window": \(slidingWindow),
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
            MLXLLM.Gemma4TextConfiguration.self, from: Data(json.utf8))
    }

    private func drafterConfig() throws -> MLXLLM.Gemma4AssistantConfiguration {
        let json = """
            {
                "model_type": "gemma4_assistant",
                "backbone_hidden_size": \(hiddenSize),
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
                    "sliding_window": \(slidingWindow),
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
            MLXLLM.Gemma4AssistantConfiguration.self, from: Data(json.utf8))
    }

    /// `stride` / `includesPrefill` nil take the environment.
    private func makeEngine(
        target: Gemma4TextModel, drafter: MLXLLM.Gemma4AssistantDraftModel?,
        verification: CBv2MTPVerificationMode, stride: Int?, includesPrefill: Bool?,
        coupledProposals: Bool = false
    ) throws -> EngineV2 {
        let kinds = target.cbv2LayerKinds
        let pages = try PagedKVBackend(
            layerKinds: kinds,
            config: PagedKVPoolConfig(
                capacityBytes: 64 << 20, dtype: .float32, maxPrefillChunk: 16,
                nominalMaxSequenceLength: 512, segmentSizeBytes: 2 * 16 * 2 * 64 * 4))
        var loopConfig = CBv2EngineLoopConfig()
        loopConfig.layerSubmissionStride = stride
        loopConfig.layerSubmissionIncludesPrefill = includesPrefill
        let mtpDrafter = try drafter.map {
            try Gemma4CBv2MTPDrafter(drafter: $0, target: target)
        }
        return EngineV2(
            model: CBv2SteppableLanguageModelAdapter(target),
            layerKinds: kinds,
            backend: pages,
            cacheProvider: CBv2LayerCacheBank(caches: pages.makeLayerCaches()),
            schedulerConfig: CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 256,
                prefillChunkSize: 16, maxWaiting: 16),
            loopConfig: loopConfig,
            mtpDrafter: mtpDrafter,
            mtpConfig: CBv2MTPConfig(
                enabled: drafter != nil, maxDraftTokens: 1, maxSpeculativeBatch: 4,
                fixedDraftTokens: 1, verificationMode: verification,
                maxAutomaticRectangularTokens: 8, coupledProposals: coupledProposals))
    }

    private func greedy(id: UInt64, prompt: [Int], maxTokens: Int) -> CBv2Request {
        CBv2Request(
            id: CBv2RequestID(id), promptTokens: prompt,
            sampling: CBv2SamplingParams(temperature: 0), maxTokens: maxTokens)
    }

    private func request(
        id: UInt64, prompt: [Int], maxTokens: Int, sampling: CBv2SamplingParams
    ) -> CBv2Request {
        CBv2Request(
            id: CBv2RequestID(id), promptTokens: prompt, sampling: sampling,
            maxTokens: maxTokens)
    }

    /// One engine: the prompts one after the other, then all at once (steps
    /// that mix prompt chunks with decode rows). Counts are read after
    /// shutdown.
    private func run(
        target: Gemma4TextModel, drafter: MLXLLM.Gemma4AssistantDraftModel?,
        verification: CBv2MTPVerificationMode = .serialTarget,
        stride: Int?, includesPrefill: Bool?, prompts: [[Int]], maxTokens: Int,
        sampling: CBv2SamplingParams = CBv2SamplingParams(temperature: 0),
        coupledProposals: Bool = false
    ) async throws -> Outcome {
        let engine = try makeEngine(
            target: target, drafter: drafter, verification: verification, stride: stride,
            includesPrefill: includesPrefill, coupledProposals: coupledProposals)
        var tokens: [[Int]] = []
        for (index, prompt) in prompts.enumerated() {
            let out = await cbv2SchedCollect(
                try engine.submit(
                    request(
                        id: UInt64(index + 1), prompt: prompt, maxTokens: maxTokens,
                        sampling: sampling)))
            tokens.append(out.tokens)
        }
        if prompts.count > 1 {
            let streams = try prompts.enumerated().map { index, prompt in
                try engine.submit(
                    request(
                        id: UInt64(index + 11), prompt: prompt, maxTokens: maxTokens,
                        sampling: sampling))
            }
            for stream in streams { tokens.append(await cbv2SchedCollect(stream).tokens) }
        }
        let rounds = engine.mtpMetricsSnapshot()?.rounds ?? 0
        await engine.shutdown()
        return Outcome(
            tokens: tokens, rounds: rounds, steps: engine.stepCount,
            scopeSteps: engine.layerSubmissionScopeSteps,
            promptStepsKept: engine.layerSubmissionPromptStepsKept)
    }

    @Test func prefillSwitchParsing() {
        for raw in ["1", " 1 ", "yes", "TRUE", "on"] {
            #expect(CBv2LayerSubmission.includesPrefill(raw), "\(raw)")
        }
        for raw in [nil, "", "0", " 0 ", "2", "00", "no"] {
            #expect(!CBv2LayerSubmission.includesPrefill(raw), "\(String(describing: raw))")
        }
        #expect(CBv2EngineLoopConfig().layerSubmissionIncludesPrefill == nil)
    }

    /// Every step of a request that finishes on its first sample carries
    /// prompt work (a 40-token prompt in 16-token chunks). Including prefill,
    /// those steps open the scope (the opt-in mode); decode-only keeps them
    /// all whole-graph. The token is the same either way.
    @Test func promptStepsKeepWholeGraphSubmissionWhenDecodeOnly() async throws {
        MLXRandom.seed(0x1A5C)
        let target = Gemma4TextModel(try targetConfig())
        eval(target)
        let prompts = [makePromptTokens(length: 40, seed: 71, vocabSize: vocabSize)]
        let reference = try await run(
            target: target, drafter: nil, stride: 0, includesPrefill: nil, prompts: prompts,
            maxTokens: 1)
        #expect(reference.tokens.allSatisfy { $0.count == 1 })
        #expect(reference.steps >= 3, "the prompt did not take three steps")
        for includesPrefill in [true, false] {
            let arm = "includes prefill \(includesPrefill)"
            let outcome = try await run(
                target: target, drafter: nil, stride: 1, includesPrefill: includesPrefill,
                prompts: prompts, maxTokens: 1)
            if includesPrefill {
                #expect(outcome.scopeSteps > 0, "\(arm): no prompt step opened a scope")
                #expect(outcome.promptStepsKept == 0, "\(arm): a prompt step was kept whole-graph")
            } else {
                #expect(outcome.scopeSteps == 0, "\(arm): a prompt step opened a scope")
                #expect(outcome.promptStepsKept > 0, "\(arm): no prompt step was kept whole-graph")
            }
            #expect(outcome.tokens == reference.tokens, "\(arm): tokens changed")
        }
    }

    /// Decode-only still submits early in MTP rounds (serial and rectangular
    /// verification), keeps every prompt step whole-graph, and gives the
    /// tokens of whole-graph submission.
    @Test(arguments: [CBv2MTPVerificationMode.serialTarget, .rectangular])
    func mtpRoundsStillSubmitEarlyWhenDecodeOnly(verification: CBv2MTPVerificationMode)
        async throws
    {
        MLXRandom.seed(0x1A5B)
        let target = Gemma4TextModel(try targetConfig())
        let drafter = try MLXLLM.Gemma4AssistantDraftModel(config: drafterConfig())
        eval(target, drafter)
        let prompts = [
            makePromptTokens(length: 24, seed: 61, vocabSize: vocabSize),
            makePromptTokens(length: 40, seed: 62, vocabSize: vocabSize),
        ]
        let reference = try await run(
            target: target, drafter: drafter, verification: verification, stride: 0,
            includesPrefill: nil, prompts: prompts, maxTokens: 40)
        #expect(reference.tokens.allSatisfy { $0.count == 40 })
        #expect(reference.rounds > 0, "no MTP round ran")
        for stride in [1, 2] {
            let arm = "\(verification.rawValue) decode-only stride \(stride)"
            let before = CBv2LayerSubmission.submissionCount()
            let outcome = try await run(
                target: target, drafter: drafter, verification: verification, stride: stride,
                includesPrefill: false, prompts: prompts, maxTokens: 40)
            #expect(outcome.rounds > 0, "\(arm): no MTP round ran")
            #expect(outcome.scopeSteps > 0, "\(arm): no decode step opened a scope")
            #expect(
                CBv2LayerSubmission.submissionCount() > before,
                "\(arm): nothing was submitted early")
            #expect(outcome.promptStepsKept > 0, "\(arm): no prompt step was kept whole-graph")
            #expect(outcome.tokens == reference.tokens, "\(arm): tokens changed")
        }
    }

    /// Seeded, sampled rows (T 1.0, top-p 0.95, top-k 64) through MTP rounds,
    /// with and without coupled proposals: decode-only submission gives the
    /// tokens of whole-graph submission for the same seed. Two whole-graph runs
    /// are compared first; if sampled rows do not repeat across engines at
    /// all, there is nothing to compare, and the test records a known issue
    /// instead of passing silently.
    @Test(arguments: [false, true])
    func sampledMTPTokensDoNotDependOnDecodeOnlySubmission(coupledProposals: Bool)
        async throws
    {
        MLXRandom.seed(0x1A5E)
        let target = Gemma4TextModel(try targetConfig())
        let drafter = try MLXLLM.Gemma4AssistantDraftModel(config: drafterConfig())
        eval(target, drafter)
        let prompts = [
            makePromptTokens(length: 24, seed: 91, vocabSize: vocabSize),
            makePromptTokens(length: 40, seed: 92, vocabSize: vocabSize),
        ]
        let sampling = CBv2SamplingParams(temperature: 1.0, topP: 0.95, topK: 64, seed: 0x5EED)
        let reference = try await run(
            target: target, drafter: drafter, verification: .rectangular, stride: 0,
            includesPrefill: false, prompts: prompts, maxTokens: 40, sampling: sampling,
            coupledProposals: coupledProposals)
        let repeated = try await run(
            target: target, drafter: drafter, verification: .rectangular, stride: 0,
            includesPrefill: false, prompts: prompts, maxTokens: 40, sampling: sampling,
            coupledProposals: coupledProposals)
        #expect(reference.rounds > 0, "coupled \(coupledProposals): no MTP round ran")
        guard repeated.tokens == reference.tokens else {
            withKnownIssue("sampled rows did not repeat across engines; nothing to compare") {
                Issue.record("coupled \(coupledProposals): whole-graph runs differ across engines")
            }
            return
        }
        for stride in [1, 2] {
            let arm = "sampled, coupled \(coupledProposals), decode-only stride \(stride)"
            let before = CBv2LayerSubmission.submissionCount()
            let outcome = try await run(
                target: target, drafter: drafter, verification: .rectangular, stride: stride,
                includesPrefill: false, prompts: prompts, maxTokens: 40, sampling: sampling,
                coupledProposals: coupledProposals)
            #expect(outcome.rounds > 0, "\(arm): no MTP round ran")
            #expect(outcome.scopeSteps > 0, "\(arm): no decode step opened a scope")
            #expect(
                CBv2LayerSubmission.submissionCount() > before,
                "\(arm): nothing was submitted early")
            #expect(outcome.tokens == reference.tokens, "\(arm): tokens changed")
        }
    }

    /// The env arm's witness: with `DARKBLOOM_CBV2_LAYER_SUBMIT` > 0 and
    /// `DARKBLOOM_CBV2_LAYER_SUBMIT_PREFILL` unset or `0`, an engine that leaves both to
    /// the environment runs decode-only. Skipped otherwise.
    @Test(
        .enabled(
            if: CBv2LayerSubmission.configuredStride > 0
                && !CBv2LayerSubmission.configuredIncludesPrefill))
    func environmentSelectsDecodeOnly() async throws {
        MLXRandom.seed(0x1A5B)
        let target = Gemma4TextModel(try targetConfig())
        let drafter = try MLXLLM.Gemma4AssistantDraftModel(config: drafterConfig())
        eval(target, drafter)
        let prompts = [
            makePromptTokens(length: 24, seed: 61, vocabSize: vocabSize),
            makePromptTokens(length: 40, seed: 62, vocabSize: vocabSize),
        ]
        let reference = try await run(
            target: target, drafter: drafter, stride: 0, includesPrefill: true,
            prompts: prompts, maxTokens: 40)
        let outcome = try await run(
            target: target, drafter: drafter, stride: nil, includesPrefill: nil,
            prompts: prompts, maxTokens: 40)
        #expect(outcome.rounds > 0, "environment: no MTP round ran")
        #expect(outcome.scopeSteps > 0, "environment: no decode step opened a scope")
        #expect(outcome.promptStepsKept > 0, "environment: no prompt step was kept whole-graph")
        #expect(outcome.tokens == reference.tokens, "environment: tokens changed")
    }
}

/// The two decode cases for decode-only submission: plain decode
/// still submits early in decode steps, and, step by step, exactly the steps
/// with prompt work are kept whole-graph.
extension CBv2LayerSubmissionDecodeOnlyTests {
    private struct Counted {
        let tokens: [[Int]]
        let rounds: Int
        let scopeSteps: Int
        let promptStepsKept: Int
        /// Prefill chunk launches over every request (`CBv2RequestTiming`).
        let prefillChunks: Int
    }

    /// One engine. `together` submits every row at once; otherwise one row
    /// at a time, each finishing before the next is submitted.
    private func runCounted(
        target: Gemma4TextModel, drafter: MLXLLM.Gemma4AssistantDraftModel?, stride: Int,
        includesPrefill: Bool?, rows: [(prompt: [Int], maxTokens: Int)], together: Bool
    ) async throws -> Counted {
        let engine = try makeEngine(
            target: target, drafter: drafter, verification: .serialTarget, stride: stride,
            includesPrefill: includesPrefill)
        var collected: [CBv2SchedCollected] = []
        if together {
            let streams = try rows.enumerated().map { index, row in
                try engine.submit(
                    greedy(id: UInt64(index + 21), prompt: row.prompt, maxTokens: row.maxTokens))
            }
            for stream in streams { collected.append(await cbv2SchedCollect(stream)) }
        } else {
            for (index, row) in rows.enumerated() {
                collected.append(
                    await cbv2SchedCollect(
                        try engine.submit(
                            greedy(
                                id: UInt64(index + 31), prompt: row.prompt,
                                maxTokens: row.maxTokens))))
            }
        }
        let rounds = engine.mtpMetricsSnapshot()?.rounds ?? 0
        await engine.shutdown()
        return Counted(
            tokens: collected.map(\.tokens), rounds: rounds,
            scopeSteps: engine.layerSubmissionScopeSteps,
            promptStepsKept: engine.layerSubmissionPromptStepsKept,
            prefillChunks: collected.reduce(0) { $0 + Int($1.usage?.timing.prefillChunks ?? 0) })
    }

    /// Plain decode (no drafter), three rows submitted
    /// together that finish at different steps. A finish breaks the decode
    /// chain, so the next decode step is unchained and, under decode-only,
    /// submits early; every step with prompt work stays whole-graph; the
    /// tokens are whole-graph submission's.
    @Test func plainDecodeSubmitsEarlyInDecodeStepsWhenDecodeOnly() async throws {
        MLXRandom.seed(0x1A5D)
        let target = Gemma4TextModel(try targetConfig())
        eval(target)
        let rows: [(prompt: [Int], maxTokens: Int)] = [
            (makePromptTokens(length: 24, seed: 81, vocabSize: vocabSize), 12),
            (makePromptTokens(length: 40, seed: 82, vocabSize: vocabSize), 24),
            (makePromptTokens(length: 56, seed: 83, vocabSize: vocabSize), 40),
        ]
        let reference = try await runCounted(
            target: target, drafter: nil, stride: 0, includesPrefill: nil, rows: rows,
            together: true)
        #expect(reference.tokens.map(\.count) == rows.map({ $0.maxTokens }))
        for stride in [1, 2] {
            let arm = "plain together decode-only stride \(stride)"
            let outcome = try await runCounted(
                target: target, drafter: nil, stride: stride, includesPrefill: false,
                rows: rows, together: true)
            print(
                "CBV2-LAYER-SUBMIT-DECODE-ONLY \(arm): scoped steps \(outcome.scopeSteps),"
                    + " prompt steps kept \(outcome.promptStepsKept)")
            #expect(outcome.scopeSteps > 0, "\(arm): no decode step opened a scope")
            #expect(outcome.promptStepsKept > 0, "\(arm): no prompt step was kept whole-graph")
            #expect(outcome.tokens == reference.tokens, "\(arm): tokens changed")
        }
    }

    /// The per-step count. With one request in the engine at a
    /// time, a step carries prompt work exactly when it launches that
    /// request's prefill chunk (prompts of 24 and 40 tokens in 16-token
    /// chunks, no one-token tail), and every such step is unchained. So under
    /// decode-only the steps kept whole-graph must EQUAL the prefill chunks:
    /// one more is a decode step (an MTP round, a seed, a plain decode step)
    /// kept whole-graph; one fewer is a prompt step that submitted early.
    @Test(arguments: [false, true])
    func keptStepsAreExactlyThePromptStepsWhenDecodeOnly(speculative: Bool) async throws {
        MLXRandom.seed(0x1A5B)
        let target = Gemma4TextModel(try targetConfig())
        var drafter: MLXLLM.Gemma4AssistantDraftModel?
        if speculative { drafter = try MLXLLM.Gemma4AssistantDraftModel(config: drafterConfig()) }
        if let drafter { eval(target, drafter) } else { eval(target) }
        let rows: [(prompt: [Int], maxTokens: Int)] = [
            (makePromptTokens(length: 24, seed: 61, vocabSize: vocabSize), 24),
            (makePromptTokens(length: 40, seed: 62, vocabSize: vocabSize), 24),
        ]
        for stride in [1, 2] {
            let arm = "\(speculative ? "mtp" : "plain") one-at-a-time decode-only stride \(stride)"
            let outcome = try await runCounted(
                target: target, drafter: drafter, stride: stride, includesPrefill: false,
                rows: rows, together: false)
            print(
                "CBV2-LAYER-SUBMIT-DECODE-ONLY \(arm): prompt steps kept"
                    + " \(outcome.promptStepsKept), prefill chunks \(outcome.prefillChunks),"
                    + " scoped steps \(outcome.scopeSteps)")
            #expect(outcome.tokens.map(\.count) == rows.map({ $0.maxTokens }))
            #expect(outcome.prefillChunks >= rows.count, "\(arm): no prefill chunk was counted")
            #expect(
                outcome.promptStepsKept == outcome.prefillChunks,
                "\(arm): the steps kept whole-graph are not exactly the prompt steps")
            if speculative { #expect(outcome.rounds > 0, "\(arm): no MTP round ran") }
        }
    }
}
