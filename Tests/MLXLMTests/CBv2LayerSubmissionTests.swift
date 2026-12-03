// CBv2LayerSubmissionTests.swift
//
// Early layer submission (`CBv2LayerSubmission`): the scope submits at every
// stride-th layer, counts a layer once, stops on a fault or a failed
// submission, and the engine's tokens do not depend on the stride. Engines
// take the stride from their own loop configuration, so no process-wide
// state is shared with tests that run in parallel.

import Foundation
import MLX
import MLXNN
import MLXRandom
import Testing

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

/// These engines also submit early in prompt steps, so the token checks cover
/// every step kind; `CBv2LayerSubmissionDecodeOnlyTests` covers the default.
private func cbv2LayerSubmissionLoopConfig(stride: Int) -> CBv2EngineLoopConfig {
    var config = CBv2EngineLoopConfig()
    config.layerSubmissionStride = stride
    config.layerSubmissionIncludesPrefill = true
    return config
}

@Suite("CBv2 layer submission", .serialized)
struct CBv2LayerSubmissionTests {
    private struct Thrown: Error {}

    private func chain(_ layers: Int, submit: Bool, repeatEachLayer: Bool = false) -> [MLXArray] {
        var x = MLXRandom.normal([4, 64], key: MLXRandom.key(7))
        let w = MLXRandom.normal([64, 64], key: MLXRandom.key(8)) * Float(0.125)
        var outputs: [MLXArray] = []
        for layer in 0 ..< layers {
            if submit {
                CBv2LayerSubmission.layerBoundary(layer: layer, [x])
                if repeatEachLayer { CBv2LayerSubmission.layerBoundary(layer: layer, [x]) }
            }
            x = softmax(matmul(x, w), axis: -1) + x
            outputs.append(x)
        }
        eval(outputs)
        return outputs
    }

    private func bytes(_ arrays: [MLXArray]) -> [Data] {
        arrays.map { $0.asData(access: .copy).data }
    }

    @Test func strideParsing() {
        for raw in [nil, "", "0", "-1", "abc", "1.5"] {
            #expect(CBv2LayerSubmission.stride(raw) == 0, "\(String(describing: raw))")
        }
        #expect(CBv2LayerSubmission.stride("1") == 1)
        #expect(CBv2LayerSubmission.stride(" 4 ") == 4)
        #expect(CBv2LayerSubmission.stride("99999999") == 1 << 16)
    }

    @Test func boundaryWithoutScopeIsInert() {
        #expect(CBv2LayerSubmission.current == nil)
        let outputs = chain(4, submit: true)
        #expect(bytes(outputs) == bytes(chain(4, submit: false)))
        #expect(CBv2LayerSubmission.current == nil)
    }

    @Test(arguments: [1, 2, 3])
    func scopeSubmitsEveryStrideLayerOnceAndKeepsValues(stride: Int) throws {
        let reference = chain(7, submit: false)
        for repeated in [false, true] {
            var submissions = -1
            let submitted = CBv2LayerSubmission.withScope(
                stride: stride, mayEvaluate: { true }, afterFailedSubmission: {}
            ) { () -> [MLXArray] in
                let outputs = chain(7, submit: true, repeatEachLayer: repeated)
                submissions = CBv2LayerSubmission.current?.submissions ?? -1
                return outputs
            }
            #expect(CBv2LayerSubmission.current == nil)
            #expect(submissions == (7 + stride - 1) / stride, "repeated \(repeated)")
            #expect(bytes(reference) == bytes(submitted), "layer submission changed a value")
        }
    }

    @Test func faultStopsSubmission() {
        var faulted = false
        var submissions = -1
        CBv2LayerSubmission.withScope(
            stride: 1, mayEvaluate: { !faulted }, afterFailedSubmission: {}
        ) {
            let x = MLXArray.ones([4]) + Float(1)
            CBv2LayerSubmission.layerBoundary(layer: 0, [x])
            CBv2LayerSubmission.layerBoundary(layer: 1, [x * Float(2)])
            faulted = true
            CBv2LayerSubmission.layerBoundary(layer: 2, [x * Float(3)])
            submissions = CBv2LayerSubmission.current?.submissions ?? -1
        }
        #expect(submissions == 2)
    }

    @Test func failureHookRunsOnlyAfterAnAttemptedSubmission() {
        for submitFirst in [false, true] {
            var hooks = 0
            #expect(throws: Thrown.self) {
                try CBv2LayerSubmission.withScope(
                    stride: 1, mayEvaluate: { true }, afterFailedSubmission: { hooks += 1 }
                ) {
                    if submitFirst {
                        CBv2LayerSubmission.layerBoundary(
                            layer: 0, [MLXArray.ones([4]) + Float(1)])
                    }
                    throw Thrown()
                }
            }
            #expect(hooks == (submitFirst ? 1 : 0))
            #expect(CBv2LayerSubmission.current == nil)
        }
    }

    @Test func nestedScopeKeepsTheOuterScope() {
        CBv2LayerSubmission.withScope(
            stride: 1, mayEvaluate: { true }, afterFailedSubmission: {}
        ) {
            let outer = CBv2LayerSubmission.current
            CBv2LayerSubmission.withScope(
                stride: 5, mayEvaluate: { true }, afterFailedSubmission: {}
            ) {
                #expect(CBv2LayerSubmission.current === outer)
                #expect(CBv2LayerSubmission.current?.stride == 1)
            }
            #expect(CBv2LayerSubmission.current === outer)
        }
    }

    @Test func loopConfigDefaultsToTheEnvironment() {
        #expect(CBv2EngineLoopConfig().layerSubmissionStride == nil)
        #expect(cbv2LayerSubmissionLoopConfig(stride: 2).layerSubmissionStride == 2)
    }
}

/// Gemma 4 on the paged backend production uses, with its real assistant
/// drafter: plain decode, prefill chunks and MTP rounds (serial and
/// rectangular verification, one and two rows, prompts that wrap the sliding
/// window) give the same tokens at strides 0, 1 and 2, and the scope submits.
@Suite("CBv2 layer submission through the Gemma 4 engine", .serialized)
struct CBv2LayerSubmissionGemma4EngineTests {
    private let vocabSize = 256
    private let hiddenSize = 64
    private let slidingWindow = 16

    private func targetConfig() throws -> Gemma4TextConfiguration {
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
            Gemma4TextConfiguration.self, from: Data(json.utf8))
    }

    private func drafterConfig() throws -> Gemma4AssistantConfiguration {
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
            Gemma4AssistantConfiguration.self, from: Data(json.utf8))
    }

    private func makeEngine(
        target: Gemma4TextModel, drafter: Gemma4AssistantDraftModel?,
        verification: CBv2MTPVerificationMode, stride: Int, paged: Bool = true
    ) throws -> EngineV2 {
        let kinds = target.cbv2LayerKinds
        let backend: any CBv2KVBackend
        let bank: CBv2LayerCacheBank
        if paged {
            let pages = try PagedKVBackend(
                layerKinds: kinds,
                config: PagedKVPoolConfig(
                    capacityBytes: 64 << 20, dtype: .float32, maxPrefillChunk: 16,
                    nominalMaxSequenceLength: 512, segmentSizeBytes: 2 * 16 * 2 * 64 * 4))
            backend = pages
            bank = CBv2LayerCacheBank(caches: pages.makeLayerCaches())
        } else {
            backend = CBv2ContiguousKVBackend(config: .init(bytesCapacity: 64 << 20))
            bank = CBv2LayerCacheBank(layerKinds: kinds)
        }
        let mtpDrafter = try drafter.map {
            try Gemma4CBv2MTPDrafter(drafter: $0, target: target)
        }
        return EngineV2(
            model: CBv2SteppableLanguageModelAdapter(target),
            layerKinds: kinds,
            backend: backend,
            cacheProvider: bank,
            schedulerConfig: CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 256,
                prefillChunkSize: 16, maxWaiting: 16),
            loopConfig: cbv2LayerSubmissionLoopConfig(stride: stride),
            mtpDrafter: mtpDrafter,
            mtpConfig: CBv2MTPConfig(
                enabled: drafter != nil, maxDraftTokens: 1, maxSpeculativeBatch: 4,
                fixedDraftTokens: 1, verificationMode: verification,
                maxAutomaticRectangularTokens: 8))
    }

    private func greedy(id: UInt64, prompt: [Int], maxTokens: Int) -> CBv2Request {
        CBv2Request(
            id: CBv2RequestID(id), promptTokens: prompt,
            sampling: CBv2SamplingParams(temperature: 0), maxTokens: maxTokens)
    }

    /// One engine per arm: the two prompts one after the other, then both at
    /// once (two-row rounds and steps that mix prefill with decode).
    private func run(
        target: Gemma4TextModel, drafter: Gemma4AssistantDraftModel?,
        verification: CBv2MTPVerificationMode, stride: Int, prompts: [[Int]],
        paged: Bool = true
    ) async throws -> (tokens: [[Int]], rounds: Int) {
        let engine = try makeEngine(
            target: target, drafter: drafter, verification: verification, stride: stride,
            paged: paged)
        var tokens: [[Int]] = []
        for (index, prompt) in prompts.enumerated() {
            let out = await cbv2SchedCollect(
                try engine.submit(greedy(id: UInt64(index + 1), prompt: prompt, maxTokens: 40)))
            tokens.append(out.tokens)
        }
        let first = try engine.submit(greedy(id: 11, prompt: prompts[0], maxTokens: 40))
        let second = try engine.submit(greedy(id: 12, prompt: prompts[1], maxTokens: 40))
        async let a = cbv2SchedCollect(first)
        async let b = cbv2SchedCollect(second)
        tokens.append(await a.tokens)
        tokens.append(await b.tokens)
        let rounds = engine.mtpMetricsSnapshot()?.rounds ?? 0
        await engine.shutdown()
        return (tokens, rounds)
    }

    @Test func tokensDoNotDependOnLayerSubmission() async throws {
        MLXRandom.seed(0x1A5B)
        let target = Gemma4TextModel(try targetConfig())
        let drafter = try Gemma4AssistantDraftModel(config: drafterConfig())
        eval(target, drafter)
        let prompts = [
            makePromptTokens(length: 24, seed: 61, vocabSize: vocabSize),
            makePromptTokens(length: 40, seed: 62, vocabSize: vocabSize),
        ]
        // Paged (production) and the contiguous backend.
        let arms: [(Gemma4AssistantDraftModel?, CBv2MTPVerificationMode, Bool)] = [
            (nil, .serialTarget, true), (drafter, .serialTarget, true),
            (drafter, .rectangular, true), (nil, .serialTarget, false),
            (drafter, .rectangular, false),
        ]
        for (armDrafter, verification, paged) in arms {
            let arm =
                "\(paged ? "paged" : "contiguous") \(verification.rawValue) mtp \(armDrafter != nil)"
            let reference = try await run(
                target: target, drafter: armDrafter, verification: verification, stride: 0,
                prompts: prompts, paged: paged)
            // Printed so runs can compare the stride-0 tokens across builds.
            print("CBV2-LAYER-SUBMIT-TOKENS gemma4 \(arm) stride 0: \(reference.tokens)")
            #expect(reference.tokens.allSatisfy { $0.count == 40 }, "\(arm)")
            if armDrafter != nil { #expect(reference.rounds > 0, "\(arm): no MTP round ran") }
            for stride in [1, 2] {
                let before = CBv2LayerSubmission.submissionCount()
                let submitted = try await run(
                    target: target, drafter: armDrafter, verification: verification,
                    stride: stride, prompts: prompts, paged: paged)
                #expect(
                    CBv2LayerSubmission.submissionCount() > before,
                    "\(arm) stride \(stride): nothing was submitted early")
                #expect(
                    submitted.tokens == reference.tokens, "\(arm) stride \(stride): tokens changed")
            }
        }
    }
}

/// Inkling 2 (paged native layout, short-convolution recurrent state, DSpark
/// drafter with rectangular-exact verification), one and two rows.
@Suite("CBv2 layer submission through the Inkling 2 engine", .serialized, .tags(.integration))
struct CBv2LayerSubmissionInkling2EngineTests {
    private func engine(
        _ model: Inkling2Model, drafter: Inkling2DSparkDrafter?, rows: Int, stride: Int
    ) throws -> EngineV2 {
        let dtype = DType.bfloat16
        let kinds = model.cbv2LayerKinds
        let paged = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 128 << 20, dtype: dtype, maxPrefillChunk: 32,
                nominalMaxSequenceLength: 256, segmentSizeBytes: 1 << 20,
                layerDTypes: Array(repeating: dtype, count: kinds.count)))
        let storage = paged.makeLayerCaches()
        let caches = model.newCacheV2 { index, _ in storage[index] }
        return EngineV2(
            model: CBv2SteppableLanguageModelAdapter(model), layerKinds: kinds, backend: paged,
            cacheProvider: CBv2LayerCacheBank(caches: caches), sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: rows, maxBatchedTokensPerStep: 256,
                prefillChunkSize: 16, maxWaiting: 16, enablePrefixCache: false),
            loopConfig: cbv2LayerSubmissionLoopConfig(stride: stride),
            admissionConfig: .init(watermarkFraction: 0),
            mtpDrafter: drafter,
            mtpConfig: drafter == nil
                ? .init() : Inkling2DSparkDrafter.defaultMTPConfig(adaptive: false))
    }

    /// Inkling 2's verify is rectangular-EXACT, so the MTP-off engine at
    /// stride 0 is an absolute oracle: every arm (MTP off and on, strides 0,
    /// 1 and 2) must give its tokens. Both attention cores run: the default
    /// kernel core and the gathered core (bulk write, then a gather).
    @Test(arguments: [1, 2])
    func everyStrideMatchesTheMTPOffOracle(rows: Int) async throws {
        let dtype = DType.bfloat16
        let model = try Inkling2DSparkTargetEngineTests.target(dtype: dtype)
        let drafter = try Inkling2DSparkTargetEngineTests.drafter(target: model, dtype: dtype)
        let defaultCore = model.pagedAttentionCore
        defer { model.pagedAttentionCore = defaultCore }
        let prompts = (0 ..< rows).map {
            SyntheticModel.tokens(count: 9 + 13 * $0, vocabularySize: 60, seed: 40 + $0)
        }
        let cores: [(String, any Inkling2PagedAttentionCore)] = [
            ("kernel", defaultCore), ("gathered", Inkling2GatheredAttentionCore()),
        ]
        for (coreName, core) in cores {
            model.pagedAttentionCore = core
            let oracle = try engine(model, drafter: nil, rows: rows, stride: 0)
            let expected = try await Inkling2DSparkTargetEngineTests.run(
                oracle, prompts: prompts, tokens: 24)
            await oracle.shutdown()
            for armDrafter in [nil, drafter] {
                for stride in [0, 1, 2] where armDrafter != nil || stride > 0 {
                    let before = CBv2LayerSubmission.submissionCount()
                    let candidate = try engine(
                        model, drafter: armDrafter, rows: rows, stride: stride)
                    let actual = try await Inkling2DSparkTargetEngineTests.run(
                        candidate, prompts: prompts, tokens: 24)
                    let rounds = candidate.mtpMetricsSnapshot()?.rounds ?? 0
                    await candidate.shutdown()
                    let arm = "\(coreName) rows \(rows) stride \(stride) mtp \(armDrafter != nil)"
                    if armDrafter != nil { #expect(rounds > 0, "\(arm): no MTP round ran") }
                    if stride > 0 {
                        #expect(CBv2LayerSubmission.submissionCount() > before, "\(arm)")
                    }
                    #expect(actual == expected, "\(arm): tokens differ from the MTP-off oracle")
                }
            }
        }
    }
}

/// Qwen 3.5 (attention plus GatedDeltaNet recurrent layers, paged native
/// layout) with its inline MTP assistant, serial and rectangular.
@Suite("CBv2 layer submission through the Qwen 3.5 engine", .serialized)
struct CBv2LayerSubmissionQwen35EngineTests {
    private struct Fixture {
        let model: Qwen35TextModel
        let assistant: Qwen35InlineMTPAssistant
    }

    private func fixture(mode: CBv2MTPVerificationMode) throws -> Fixture {
        let json = Data(
            """
            {
              "model_type": "qwen3_5_moe", "mtplx_mtp": {
                "included": true, "prefix": "mtp.", "block_size": 3
              }, "mtplx_mtp_quantization": {},
              "text_config": {
                "model_type": "qwen3_5_moe_text", "hidden_size": 64,
                "num_hidden_layers": 4, "intermediate_size": 64,
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
                "linear_num_value_heads": 1, "linear_num_key_heads": 1,
                "linear_key_head_dim": 64, "linear_value_head_dim": 64,
                "linear_conv_kernel_dim": 4, "full_attention_interval": 2,
                "vocab_size": 64, "num_experts": 0, "num_experts_per_tok": 0,
                "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32,
                "norm_topk_prob": true, "mtp_num_hidden_layers": 1
              }
            }
            """.utf8)
        let object = try JSONSerialization.jsonObject(with: json) as! [String: Any]
        let configuration = try JSONDecoder().decode(
            Qwen35TextConfiguration.self,
            from: JSONSerialization.data(withJSONObject: object["text_config"]!))
        MLXRandom.seed(7029)
        let model = Qwen35TextModel(configuration)
        model.update(
            parameters: ModuleParameters.unflattened(
                model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
        quantize(model: model, groupSize: 32, bits: 4) { _, module in module is Embedding }
        let draft = Qwen35MTPModule(configuration)
        let weights = Dictionary(
            uniqueKeysWithValues: draft.parameters().flattened().map {
                ("mtp." + $0.0, $0.1.asType(.bfloat16))
            })
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen-layer-submit-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try json.write(to: directory.appendingPathComponent("config.json"))
        let shard = "model-00001-of-00001.safetensors"
        try save(arrays: weights, url: directory.appendingPathComponent(shard))
        let index = [
            "weight_map": Dictionary(uniqueKeysWithValues: weights.keys.map { ($0, shard) })
        ]
        try JSONSerialization.data(withJSONObject: index)
            .write(to: directory.appendingPathComponent("model.safetensors.index.json"))
        eval(model)
        let assistant = try Qwen35InlineMTPAssistant.load(
            from: directory, target: model, verificationMode: mode)
        return Fixture(model: model, assistant: assistant)
    }

    private func engine(
        _ fixture: Fixture, mode: CBv2MTPVerificationMode, stride: Int
    ) throws -> EngineV2 {
        let model = fixture.model
        let kinds = model.cbv2LayerKinds
        let adapter = CBv2SteppableLanguageModelAdapter(model)
        let probeCaches = model.newCacheV2 { CBv2LayerCache(layerIndex: $0, kind: $1) }
        let observed = try CBv2NativeKVTypeProbe.run(
            model: adapter, layerKinds: kinds, caches: probeCaches)
        let pages = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 64 << 20, maxPrefillChunk: 32,
                nominalMaxSequenceLength: 512, segmentSizeBytes: 64 << 10,
                layerDTypes: observed.layerDTypes))
        let storage = pages.makeLayerCaches()
        let indices = Dictionary(
            uniqueKeysWithValues: kinds.enumerated().map {
                ($0.element.modelLayerIndex ?? $0.offset, $0.offset)
            })
        let caches = model.newCacheV2 { index, _ in storage[indices[index]!] }
        return EngineV2(
            model: adapter, layerKinds: kinds, backend: pages,
            cacheProvider: CBv2LayerCacheBank(caches: caches), sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 2, maxBatchedTokensPerStep: 32,
                prefillChunkSize: 32, maxWaiting: 4, enablePrefixCache: false),
            loopConfig: cbv2LayerSubmissionLoopConfig(stride: stride),
            admissionConfig: .init(watermarkFraction: 0), mtpDrafter: fixture.assistant,
            mtpConfig: .init(
                enabled: true, maxDraftTokens: 2, fixedDraftTokens: 2, verificationMode: mode))
    }

    @Test(arguments: [CBv2MTPVerificationMode.serialTarget, .rectangular])
    func tokensDoNotDependOnLayerSubmission(mode: CBv2MTPVerificationMode) async throws {
        let request = CBv2Request(
            id: .init(91), promptTokens: (0 ..< 71).map { 1 + ($0 * 7) % 61 },
            sampling: .init(temperature: 0), maxTokens: 18)
        var expected: [Int]?
        for stride in [0, 1, 2] {
            let before = CBv2LayerSubmission.submissionCount()
            let candidate = try engine(fixture(mode: mode), mode: mode, stride: stride)
            let actual = await cbv2SchedCollect(try candidate.submit(request))
            let rounds = candidate.mtpMetricsSnapshot()?.rounds ?? 0
            await candidate.shutdown()
            #expect(actual.finishReason == .length)
            #expect(rounds > 0, "no MTP round ran")
            if stride > 0 {
                #expect(CBv2LayerSubmission.submissionCount() > before, "stride \(stride)")
            }
            if let expected {
                #expect(actual.tokens == expected, "\(mode) stride \(stride): tokens changed")
            } else {
                expected = actual.tokens
            }
        }
    }
}

/// GPT-OSS (sliding and full layers with sinks, MoE; two rows at once) and
/// Nemotron H 3.5 (Mamba recurrent hybrid; one row after the other), on the
/// contiguous backend: plain prefill and decode give the same tokens at
/// strides 0, 1 and 2. The fixtures are the shapes their own tests use.
@Suite("CBv2 layer submission through GPT-OSS and Nemotron H 3.5", .serialized)
struct CBv2LayerSubmissionPlainFamilyTests {
    /// `CBv2PackedPrefillActivityTests`' GPT-OSS shape.
    private func gptoss() throws -> (GPTOSSModel, [CBv2LayerKind]) {
        let json = """
            {
                "model_type": "gpt_oss",
                "num_hidden_layers": 4,
                "num_local_experts": 4,
                "num_experts_per_tok": 2,
                "vocab_size": 64,
                "rms_norm_eps": 1e-5,
                "hidden_size": 32,
                "intermediate_size": 32,
                "head_dim": 8,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "sliding_window": 16
            }
            """
        let config = try JSONDecoder.json5().decode(
            GPTOSSConfiguration.self, from: Data(json.utf8))
        MLXRandom.seed(0x60557)
        let model = GPTOSSModel(config)
        eval(model)
        return (model, config.cbv2LayerKinds)
    }

    /// Contiguous engines only. `concurrent` submits both prompts at once
    /// (mixed prefill and decode steps); otherwise one after the other.
    private func run(
        _ model: any LanguageModel, kinds: [CBv2LayerKind],
        caches: [any CBv2AttendingLayerCache], kvDType: DType?, concurrent: Bool, stride: Int
    ) async throws -> [[Int]] {
        let backend: CBv2ContiguousKVBackend
        if let kvDType {
            backend = CBv2ContiguousKVBackend(
                config: .init(bytesCapacity: 64 << 20, kvDType: kvDType))
        } else {
            backend = CBv2ContiguousKVBackend(config: .init(bytesCapacity: 64 << 20))
        }
        let engine = EngineV2(
            model: CBv2SteppableLanguageModelAdapter(model), layerKinds: kinds,
            backend: backend, cacheProvider: CBv2LayerCacheBank(caches: caches),
            sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 2, maxBatchedTokensPerStep: 64,
                prefillChunkSize: 16, maxWaiting: 4, enablePrefixCache: false),
            loopConfig: cbv2LayerSubmissionLoopConfig(stride: stride),
            admissionConfig: .init(watermarkFraction: 0))
        let requests = [
            CBv2Request(
                id: .init(1), promptTokens: makePromptTokens(length: 29, seed: 81, vocabSize: 64),
                sampling: .init(temperature: 0), maxTokens: 24),
            CBv2Request(
                id: .init(2), promptTokens: makePromptTokens(length: 45, seed: 82, vocabSize: 64),
                sampling: .init(temperature: 0), maxTokens: 24),
        ]
        var tokens: [[Int]] = []
        if concurrent {
            let first = try engine.submit(requests[0])
            let second = try engine.submit(requests[1])
            async let a = cbv2SchedCollect(first)
            async let b = cbv2SchedCollect(second)
            tokens = [await a.tokens, await b.tokens]
        } else {
            for request in requests {
                tokens.append(await cbv2SchedCollect(try engine.submit(request)).tokens)
            }
        }
        await engine.shutdown()
        return tokens
    }

    private func expectStrideInvariant(
        _ name: String, _ arm: (Int) async throws -> [[Int]]
    ) async throws {
        let reference = try await arm(0)
        #expect(reference.allSatisfy { $0.count == 24 }, "\(name)")
        for stride in [1, 2] {
            let before = CBv2LayerSubmission.submissionCount()
            let actual = try await arm(stride)
            #expect(
                CBv2LayerSubmission.submissionCount() > before,
                "\(name) stride \(stride): nothing was submitted early")
            #expect(actual == reference, "\(name) stride \(stride): tokens changed")
        }
    }

    @Test func gptossTokensDoNotDependOnLayerSubmission() async throws {
        let (model, kinds) = try gptoss()
        try await expectStrideInvariant("gpt-oss contiguous") { stride in
            try await run(
                model, kinds: kinds,
                caches: kinds.enumerated().map {
                    CBv2LayerCache(layerIndex: $0.offset, kind: $0.element)
                },
                kvDType: nil, concurrent: true, stride: stride)
        }
    }

    /// The same construction as `NemotronH35BackendParityTests`' contiguous
    /// storage: the model's own cache factory and its native KV dtype.
    @Test func nemotronH35TokensDoNotDependOnLayerSubmission() async throws {
        let model = try NemotronH35BackendParityTests.tinyModel(dtype: .float32)
        let kinds = model.cbv2LayerKinds
        let types = try #require(model.cbv2CompleteCheckpointKVDTypes)
        let kvDType = try #require(types.max(by: { $0.size < $1.size }))
        try await expectStrideInvariant("nemotron-h35 contiguous") { stride in
            try await run(
                model, kinds: kinds,
                caches: model.newCacheV2 { CBv2LayerCache(layerIndex: $0, kind: $1) },
                kvDType: kvDType, concurrent: false, stride: stride)
        }
    }
}

/// Families covered by re-running their own engine tests in the env
/// arm (`DARKBLOOM_CBV2_LAYER_SUBMIT` set): each witness runs the named test
/// and expects the scope to have submitted. Skipped when the environment
/// does not turn layer submission on; the Flint witness, whose early
/// submissions come from prompt steps, also needs
/// `DARKBLOOM_CBV2_LAYER_SUBMIT_PREFILL=1`.
@Suite("CBv2 layer submission env-arm witnesses", .serialized, .tags(.integration))
struct CBv2LayerSubmissionEnvWitnessTests {
    private func witness(_ name: String, _ body: () async throws -> Void) async throws {
        let before = CBv2LayerSubmission.submissionCount()
        try await body()
        #expect(
            CBv2LayerSubmission.submissionCount() > before, "\(name): nothing was submitted early")
    }

    @Test(.enabled(if: CBv2LayerSubmission.configuredStride > 0))
    func nemotronSuperContiguous() async throws {
        let serial = try #require(
            NemotronSuperMTPEngineTests.cases.first(where: { $0.verification == .serial }))
        let rectangular = try #require(
            NemotronSuperMTPEngineTests.cases.first(where: {
                $0.verification == .rectangularExact
            }))
        for testCase in [serial, rectangular] {
            try await witness(
                "NemotronSuperMTPEngineTests.greedySpeculationMatchesPlainTarget "
                    + testCase.testDescription
            ) {
                try await NemotronSuperMTPEngineTests().greedySpeculationMatchesPlainTarget(
                    testCase)
            }
        }
    }

    @Test(.enabled(if: CBv2LayerSubmission.configuredStride > 0))
    func nemotronSuperPaged() async throws {
        let testCase = NemotronSuperMTPEngineTests.Case(
            head: .predictive, depth: 2, quantized: true, verification: .rectangularExact)
        try await witness(
            "NemotronSuperPagedEngineTests.pagedSpeculationMatchesPlainPagedDecode "
                + testCase.testDescription
        ) {
            try await NemotronSuperPagedEngineTests().pagedSpeculationMatchesPlainPagedDecode(
                testCase)
        }
    }

    @Test(
        .enabled(
            if: CBv2LayerSubmission.configuredStride > 0
                && CBv2LayerSubmission.configuredIncludesPrefill),
        arguments: [false, true])
    func flint(paged: Bool) async throws {
        try await witness(
            "FlintPrefixTests.restoreAfterWindowWrapMatchesColdAndRejectsForeignSalt paged \(paged)"
        ) {
            try await FlintPrefixTests().restoreAfterWindowWrapMatchesColdAndRejectsForeignSalt(
                paged: paged)
        }
    }
}
