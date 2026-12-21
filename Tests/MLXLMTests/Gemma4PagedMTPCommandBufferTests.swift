// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXRandom
import Testing

@testable import MLXLLM
@_spi(Benchmarking) @testable import MLXLMCommon

/// Gemma 4's MTP rounds run under its op-count command buffers
/// (`speculativeCommandBufferLimits`) on the paged KV backend that production
/// uses, so a round's verification writes and the reads after them share a
/// command buffer. Serial verification stays token-exact with the MTP-off
/// engine; rectangular verification (production's `[B, 2]` window, written in
/// bulk into segments of two pages, so each row spans several) gives the same
/// tokens with and without the limits.
@Suite("Gemma 4 paged MTP rounds under op-count command buffers", .serialized)
struct Gemma4PagedMTPCommandBufferTests {
    private let vocabSize = 256
    private let hiddenSize = 64
    private let slidingWindow = 16
    // The paged kernels take head dims 64, 128, 256 and 512.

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
        verification: CBv2MTPVerificationMode = .serialTarget, segmentBytes: Int? = nil,
        rowWidths: Bool? = nil
    ) throws -> EngineV2 {
        let kinds = target.cbv2LayerKinds
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: PagedKVPoolConfig(
                capacityBytes: 64 << 20, dtype: .float32, maxPrefillChunk: 16,
                nominalMaxSequenceLength: 512, segmentSizeBytes: segmentBytes))
        let mtpDrafter = try drafter.map {
            try Gemma4CBv2MTPDrafter(
                drafter: $0, target: target, commitsAcceptedPrefixPerRow: rowWidths)
        }
        return EngineV2(
            model: CBv2SteppableLanguageModelAdapter(target),
            layerKinds: kinds,
            backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
            schedulerConfig: CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 256,
                prefillChunkSize: 16, maxWaiting: 16),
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

    @Test func unsetWakeAndSamplingMatchParentAtFixedBatchSizes() async throws {
        MLXRandom.seed(0x6E49)
        let target = Gemma4TextModel(try targetConfig())
        let drafter = try Gemma4AssistantDraftModel(config: drafterConfig())
        eval(target, drafter)
        for batch in 1 ... 4 {
            let requests = (0 ..< batch).map { index in
                greedy(
                    id: UInt64(index + 1),
                    prompt: makePromptTokens(
                        length: 32, seed: UInt64(80 + index), vocabSize: vocabSize), maxTokens: 48)
            }
            for speculative in [false, true] {
                var reference = [[Int]]()
                for setting in ["0", nil] {
                    target.wave4 = Gemma4Wave4(
                        setting.map { ["DARKBLOOM_GEMMA4_MTP_RECT_VERIFY": $0] } ?? [:])
                    #expect(
                        target.cbv2WakesIdleEngine == (setting == nil)
                            && !target.cbv2Capabilities.parallelArgMaxSampling)
                    let engine = try makeEngine(
                        target: target, drafter: speculative ? drafter : nil,
                        verification: .rectangular)
                    let loop = engine.loopForTesting
                    loop.onEngineQueueSync {
                        loop.suspendStepExecutionAtCountForTesting = loop.stepCount
                    }
                    let streams = try requests.map { try engine.submit($0) }
                    loop.onEngineQueueSync { loop.suspendStepExecutionAtCountForTesting = nil }
                    var outputs = [[Int]]()
                    for stream in streams {
                        let out = await cbv2SchedCollect(stream)
                        #expect(out.tokens.count == 48)
                        outputs.append(out.tokens)
                    }
                    await engine.shutdown()
                    if setting == "0" { reference = outputs } else { #expect(outputs == reference) }
                }
            }
        }
    }

    @Test func greedyRoundsStayTokenExact() async throws {
        MLXRandom.seed(0x6E44)
        let target = Gemma4TextModel(try targetConfig())
        let drafter = try Gemma4AssistantDraftModel(config: drafterConfig())
        eval(target, drafter)
        let requested = ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS"]
        let limits = CBv2SteppableLanguageModelAdapter(target).speculativeCommandBufferLimits
        #expect(
            limits
                == (Gemma4DecodeCommandBuffers.speculativeEnabled(requested)
                    ? Gemma4DecodeCommandBuffers.configuredLimits : nil))
        // Prompts longer than the window and generations that wrap it again.
        let prompts = [
            makePromptTokens(length: 24, seed: 41, vocabSize: vocabSize),
            makePromptTokens(length: 40, seed: 42, vocabSize: vocabSize),
        ]
        var baselines: [[Int]] = []
        for (index, prompt) in prompts.enumerated() {
            let off = try makeEngine(target: target, drafter: nil)
            let out = await cbv2SchedCollect(
                try off.submit(greedy(id: UInt64(index + 1), prompt: prompt, maxTokens: 48)))
            await off.shutdown()
            #expect(out.tokens.count == 48)
            baselines.append(out.tokens)
        }
        for (index, prompt) in prompts.enumerated() {
            let on = try makeEngine(target: target, drafter: drafter)
            let out = await cbv2SchedCollect(
                try on.submit(greedy(id: UInt64(index + 1), prompt: prompt, maxTokens: 48)))
            let metrics = try #require(on.mtpMetricsSnapshot())
            await on.shutdown()
            #expect(metrics.rounds >= 1, "no MTP round ran")
            #expect(
                out.tokens == baselines[index],
                "MTP-on output diverged: on=\(out.tokens) off=\(baselines[index])")
        }
    }

    /// Production verifies a `[B, 2]` window (rectangular), which is not
    /// M=1-exact against plain decode, so the oracle is the same rounds with
    /// MLX's default command buffers: the partitioning must not change a token.
    @Test func rectangularRoundsGiveTheSameTokensWithAndWithoutTheLimits() async throws {
        MLXRandom.seed(0x6E45)
        let target = Gemma4TextModel(try targetConfig())
        let drafter = try Gemma4AssistantDraftModel(config: drafterConfig())
        eval(target, drafter)
        defer { Gemma4DecodeCommandBuffers.speculativeOverrideForTesting = nil }
        let prompts = [
            makePromptTokens(length: 24, seed: 51, vocabSize: vocabSize),
            makePromptTokens(length: 40, seed: 52, vocabSize: vocabSize),
        ]
        var outputs: [Bool: [[Int]]] = [:]
        for limited in [false, true] {
            Gemma4DecodeCommandBuffers.speculativeOverrideForTesting = limited
            let adapter = CBv2SteppableLanguageModelAdapter(target)
            #expect(
                adapter.speculativeCommandBufferLimits
                    == (limited ? Gemma4DecodeCommandBuffers.configuredLimits : nil))
            var tokens: [[Int]] = []
            for (index, prompt) in prompts.enumerated() {
                let engine = try makeEngine(
                    target: target, drafter: drafter, verification: .rectangular,
                    // 2 pages × 16 tokens × (K + V) × head dim 64 × float32, one KV head.
                    segmentBytes: 2 * 16 * 2 * 64 * 4)
                let out = await cbv2SchedCollect(
                    try engine.submit(
                        greedy(id: UInt64(index + 1), prompt: prompt, maxTokens: 48)))
                let metrics = try #require(engine.mtpMetricsSnapshot())
                await engine.shutdown()
                #expect(metrics.rounds >= 1, "no MTP round ran")
                #expect(
                    metrics.rectangularVerificationRounds > 0, "rectangular verification fell back")
                #expect(out.tokens.count == 48)
                tokens.append(out.tokens)
            }
            outputs[limited] = tokens
        }
        #expect(outputs[true] == outputs[false])
    }

    @Test func unqualifiedDrafterKeepsParentRectangularVerification() async throws {
        MLXRandom.seed(0x6E46)
        let target = Gemma4TextModel(try targetConfig())
        let drafterModel = try Gemma4AssistantDraftModel(config: drafterConfig())
        eval(target, drafterModel)
        let mtpDrafter = try Gemma4CBv2MTPDrafter(drafter: drafterModel, target: target)
        #expect(!mtpDrafter.prefersBatchedRectangularAttention)
        #expect(!mtpDrafter.batchesVerifyColumnsAsDecodeRows)

        let kinds = target.cbv2LayerKinds
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: PagedKVPoolConfig(
                capacityBytes: 64 << 20, dtype: .float32, maxPrefillChunk: 16,
                nominalMaxSequenceLength: 512, segmentSizeBytes: 1 << 20))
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
                enabled: true, maxDraftTokens: 2, maxSpeculativeBatch: 4,
                fixedDraftTokens: 2, verificationMode: .rectangular,
                maxAutomaticRectangularTokens: 12))
        let prompt = makePromptTokens(length: 24, seed: 61, vocabSize: vocabSize)
        let out = await cbv2SchedCollect(
            try engine.submit(greedy(id: 1, prompt: prompt, maxTokens: 24)))
        let metrics = try #require(engine.mtpMetricsSnapshot())
        await engine.shutdown()

        #expect(out.tokens.count == 24)
        #expect(metrics.rectangularVerificationRounds > 0)
        for cache in caches {
            #expect(cache.mtpBatchedAttentionCalls == 0)
            #expect(cache.mtpMultiQueryCalls == 0)
            #expect(cache.mtpColumnsAsRowsCalls == 0)
        }
    }

    @Test(arguments: [2, 3])
    func gemma4FullAndSlidingVerifyAttentionMatchesSerialBitForBit(columns: Int) throws {
        // Gemma 4 26B-A4B geometries: full D=512 GQA=8 (16/2) and sliding D=256 GQA=2 (16/8).
        let specs: [(kind: CBv2LayerKind, prime: Int, isFull: Bool)] = [
            (
                CBv2LayerKind(attention: .full, headDim: 512, kvHeads: 2, queryHeads: 16),
                255, true
            ),
            (
                CBv2LayerKind(
                    attention: .slidingWindow(64), headDim: 256, kvHeads: 8, queryHeads: 16),
                80, false
            ),
        ]
        for spec in specs {
            for batch in 1 ... 4 {
                let backend = try PagedKVBackend(
                    layerKinds: [spec.kind],
                    config: PagedKVPoolConfig(
                        capacityBytes: 256 << 20, dtype: .bfloat16, maxPrefillChunk: 128,
                        nominalMaxSequenceLength: 512, segmentSizeBytes: 4 << 20))
                var batchedStates: [[CBv2SequenceKV?]] = []
                var serialStates: [[CBv2SequenceKV?]] = []
                var batchedRows: [PagedSequenceKV] = []
                var serialRows: [PagedSequenceKV] = []
                defer {
                    for s in batchedStates { backend.release(s) }
                    for s in serialStates { backend.release(s) }
                }
                MLXRandom.seed(UInt64(0x6E47 + spec.kind.headDim + batch))
                for index in 0 ..< batch {
                    let prime = spec.prime + index
                    let a = try backend.makeSequenceState(
                        layerKinds: [spec.kind], promptLength: prime, maxLength: 512)
                    let b = try backend.makeSequenceState(
                        layerKinds: [spec.kind], promptLength: prime, maxLength: 512)
                    batchedStates.append(a)
                    serialStates.append(b)
                    let ar = try #require(a[0] as? PagedSequenceKV)
                    let br = try #require(b[0] as? PagedSequenceKV)
                    let pk = MLXRandom.normal([spec.kind.kvHeads, prime, spec.kind.headDim])
                        .asType(.bfloat16)
                    let pv = MLXRandom.normal([spec.kind.kvHeads, prime, spec.kind.headDim])
                        .asType(.bfloat16)
                    ar.write(keys: pk, values: pv)
                    br.write(keys: pk, values: pv)
                    batchedRows.append(ar)
                    serialRows.append(br)
                }
                let q = MLXRandom.normal([batch, spec.kind.queryHeads, columns, spec.kind.headDim])
                    .asType(.bfloat16)
                let k = MLXRandom.normal([batch, spec.kind.kvHeads, columns, spec.kind.headDim])
                    .asType(.bfloat16)
                let v = MLXRandom.normal([batch, spec.kind.kvHeads, columns, spec.kind.headDim])
                    .asType(.bfloat16)
                let scale = 1 / Float(spec.kind.headDim).squareRoot()

                let batchedCache = backend.makeLayerCaches()[0]
                batchedCache.setRows(batchedRows)
                batchedCache.mtpSerializesRectangularAttention = true
                batchedCache.mtpBatchesRectangularAttention = true
                batchedCache.mtpBatchesRectangularColumnsAsRows = true
                let actual = batchedCache.updateAndAttend(
                    queries: q, keys: k, values: v, scale: scale, sinks: nil)

                let serialCache = backend.makeLayerCaches()[0]
                serialCache.setRows(serialRows)
                serialCache.mtpSerializesRectangularAttention = true
                let expected = serialCache.updateAndAttend(
                    queries: q, keys: k, values: v, scale: scale, sinks: nil)
                try backend.pool.writeValidation.check()
                #expect(batchedRows.map(\.absoluteOffset) == serialRows.map(\.absoluteOffset))
                eval(actual, expected)
                #expect(
                    actual.asData(access: .copy).data == expected.asData(access: .copy).data,
                    "isFull=\(spec.isFull) B=\(batch) D=\(spec.kind.headDim)")
                if PagedAttentionKernel.partitionTargetThreadgroups != 0 {
                    #expect(batchedCache.mtpBatchedAttentionCalls == 0)
                    #expect(batchedCache.mtpColumnsAsRowsCalls == 0)
                    #expect(batchedCache.mtpMultiQueryCalls == 0)
                } else if spec.isFull && PagedMTPBatchedColumns.enabled {
                    #expect(batchedCache.mtpBatchedAttentionCalls == batch)
                    let mq =
                        PagedMultiQueryAttention.enabled
                        && PagedMultiQueryAttention.eligible(
                            columns: columns, queryHeads: spec.kind.queryHeads,
                            headDim: spec.kind.headDim,
                            group: backend.pool.group(batchedRows[0].groupKey))
                    #expect(batchedCache.mtpMultiQueryCalls == (mq ? batch : 0))
                    #expect(batchedCache.mtpColumnsAsRowsCalls == 0)
                } else {
                    #expect(batchedCache.mtpColumnsAsRowsCalls == 1)
                    #expect(batchedCache.mtpBatchedAttentionCalls == 0)
                    #expect(batchedCache.mtpMultiQueryCalls == 0)
                }
            }
        }
    }

    @Test func rectangularWritesRespectRemainingRingHeadroom() throws {
        let kind = CBv2LayerKind(
            attention: .slidingWindow(64), headDim: 64, kvHeads: 1, queryHeads: 2)
        let backend = try PagedKVBackend(
            layerKinds: [kind],
            config: .init(
                capacityBytes: 64 << 20, dtype: .float32, maxPrefillChunk: 16,
                nominalMaxSequenceLength: 512, segmentSizeBytes: 1 << 20))
        let state = try backend.makeSequenceState(
            layerKinds: [kind], promptLength: 1, maxLength: 512)
        defer { backend.release(state) }
        let row = try #require(state[0] as? PagedSequenceKV)
        row.beginSpeculativeWrite()
        defer { row.commitSpeculativeWrite() }
        let used = row.speculativeHeadroom - 1
        for _ in 0 ..< used { _ = row.prepareDecodeWrite() }
        let cache = backend.makeLayerCaches()[0]
        cache.setRows([row])
        cache.mtpSerializesRectangularAttention = true
        let q = MLXArray.ones([1, 2, 2, 64], dtype: .float32)
        let k = MLXArray.ones([1, 1, 2, 64], dtype: .float32)
        let result = cache.updateAndAttend(queries: q, keys: k, values: k, scale: 0.125, sinks: nil)
        #expect(result === q)
        #expect(backend.pool.writeValidation.isFaulted)
        #expect(row.absoluteOffset == used)
    }

    enum InvalidOwner: CaseIterable { case duplicate, released, frozen, overlength, reservation }

    @Test(arguments: InvalidOwner.allCases)
    func invalidLaterOwnerRejectsEntireRectangularWrite(failure: InvalidOwner) throws {
        let kind = CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 2)
        for fast in [false, true] {
            if fast && failure == .reservation { continue }
            let backend = try PagedKVBackend(
                layerKinds: [kind],
                config: .init(
                    capacityBytes: 64 << 20, dtype: .float32, maxPrefillChunk: 16,
                    nominalMaxSequenceLength: 512, segmentSizeBytes: 1 << 20))
            let a = try backend.makeSequenceState(
                layerKinds: [kind], promptLength: 1, maxLength: 16)
            let b = try backend.makeSequenceState(
                layerKinds: [kind], promptLength: 1, maxLength: failure == .overlength ? 1 : 16)
            let first = try #require(a[0] as? PagedSequenceKV)
            let last = try #require(b[0] as? PagedSequenceKV)
            if failure == .frozen {
                let kv = MLXArray.ones([1, 2, 64], dtype: .float32)
                last.adoptFrozen(keys: kv, values: kv, replayStart: 0)
            }
            let cache = backend.makeLayerCaches()[0]
            cache.setRows([first, failure == .duplicate ? first : last])
            if failure == .released { backend.release(b) }
            if failure == .reservation {
                cache.beforeRectangularReservationForTesting = { index in
                    if index == 1 { throw PagedImmutableSnapshotError.stale }
                }
            }
            let offsets = cache.positionOffsets
            cache.mtpSerializesRectangularAttention = true
            cache.mtpBatchesRectangularAttention = fast
            cache.mtpBatchesRectangularColumnsAsRows = fast
            let fence = backend.pool.group(first.groupKey).writeFence
            let q = MLXArray.ones([2, 2, 2, 64], dtype: .float32)
            let k = MLXArray.ones([2, 1, 2, 64], dtype: .float32)
            let result = cache.updateAndAttend(
                queries: q, keys: k, values: k, scale: 0.125, sinks: nil)
            #expect(result === q)
            #expect(backend.pool.writeValidation.isFaulted)
            #expect(first.absoluteOffset == 0 && last.absoluteOffset == 0)
            #expect(first.table.isEmpty)
            #expect(backend.pool.group(first.groupKey).writeFence === fence)
            #expect(cache.positionOffsets === offsets)
            backend.release(a)
            if failure != .released { backend.release(b) }
            backend.pool.writeValidation.clearAfterRetirement()
            let fresh = try backend.makeSequenceState(
                layerKinds: [kind], promptLength: 1, maxLength: 16)
            defer { backend.release(fresh) }
            let next = try #require(fresh[0] as? PagedSequenceKV)
            cache.beforeRectangularReservationForTesting = nil
            cache.setRows([next])
            let out = cache.updateAndAttend(
                queries: q[0 ..< 1], keys: k[0 ..< 1], values: k[0 ..< 1], scale: 0.125, sinks: nil)
            try backend.pool.writeValidation.check()
            eval(out)
            #expect(next.absoluteOffset == 2)
        }
    }

    @Test(arguments: 2 ... 8)
    func gemma4ParallelArgMaxMatchesMLXAcrossChunkBoundaries(batch: Int) throws {
        let vocab = 262_144
        let fixtures: [(Float, Float, Float, Int32, Int32)] = [
            (-1, 1, 3, 262143, 0), (-1, 3, 3, 0, 0),
            (-1, 5, 5, 8191, 0), (-1, -0.0, 0.0, 8191, 0),
            (0, .infinity, .infinity, 8191, 1),
            (-.infinity, -.infinity, -.infinity, 0, 1),
            (0, .infinity, .nan, 8192, 1), (0, .nan, .nan, 8191, 1),
        ]
        let cases = Array(fixtures.prefix(batch))
        let values = cases.enumerated().flatMap { index, fixture -> [Float] in
            let (fill, a, b, _, _) = fixture
            var row = [Float](repeating: fill, count: vocab)
            row[index < 2 ? 0 : 8191] = a
            row[index < 2 ? vocab - 1 : 8192] = b
            return row
        }
        for dtype in [DType.float32, .float16, .bfloat16] {
            let logits = MLXArray(values).reshaped(cases.count, vocab).asType(dtype)
            let result = try #require(CBv2ParallelArgMax.pick(logits))
            let reference = argMax(logits.asType(.float32), axis: -1).asType(.int32)
            #expect(reference.asArray(Int32.self) == cases.map { $0.3 })
            #expect(result.tokens.asArray(Int32.self) == reference.asArray(Int32.self))
            #expect(result.nonFinite.asArray(Int32.self) == cases.map { $0.4 })
        }
    }

    @Test func gemma4DeclaresIdleWakeAndParallelArgMaxCapabilities() throws {
        let enabled = Gemma4Wave4.current.idleWake
        let parallel = Gemma4Wave4.current.parallelArgMax
        let textConfig = try targetConfig()
        let textModel = Gemma4TextModel(textConfig)
        #expect(textModel.cbv2WakesIdleEngine == enabled)
        #expect(textModel.cbv2IdleWakeLongBackoff == enabled)
        #expect(!textModel.cbv2IdleWakeCoalesce)
        #expect(textModel.cbv2Capabilities.parallelArgMaxSampling == parallel)

        let textAdapter = CBv2SteppableLanguageModelAdapter(textModel)
        #expect(textAdapter.cbv2WakesIdleEngine == enabled)
        #expect(textAdapter.cbv2IdleWakeLongBackoff == enabled)
        #expect(!textAdapter.cbv2IdleWakeCoalesce)
        #expect(textAdapter.cbv2Capabilities.parallelArgMaxSampling == parallel)

        let rootJSON = """
            {
                "model_type": "gemma4",
                "vocab_size": \(vocabSize),
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": \(hiddenSize),
                    "num_hidden_layers": 2,
                    "intermediate_size": 128,
                    "num_attention_heads": 2,
                    "head_dim": 64,
                    "global_head_dim": 64,
                    "num_key_value_heads": 1,
                    "num_kv_shared_layers": 0,
                    "layer_types": ["sliding_attention", "full_attention"],
                    "sliding_window": \(slidingWindow),
                    "final_logit_softcapping": 30.0,
                    "tie_word_embeddings": true,
                    "vocab_size": \(vocabSize),
                    "vocab_size_per_layer_input": \(vocabSize),
                    "rms_norm_eps": 1e-6,
                    "hidden_size_per_layer_input": 0,
                    "use_double_wide_mlp": false
                }
            }
            """
        let wrapper = Gemma4Model(
            try JSONDecoder.json5().decode(Gemma4Configuration.self, from: Data(rootJSON.utf8)))
        let wrapperAdapter = CBv2SteppableLanguageModelAdapter(wrapper)
        #expect(wrapperAdapter.cbv2WakesIdleEngine == enabled)
        #expect(wrapperAdapter.cbv2IdleWakeLongBackoff == enabled)
        #expect(!wrapperAdapter.cbv2IdleWakeCoalesce)
        #expect(wrapperAdapter.cbv2Capabilities.parallelArgMaxSampling == parallel)
    }

    /// `DARKBLOOM_GEMMA4_MTP_ROW_WIDTHS`: two concurrent rows of different
    /// prompt lengths run rectangular verify rounds together with the per-row
    /// commit path enabled and keep the common-width run's tokens. This tiny
    /// random fixture usually accepts or rejects both rows together, so a real
    /// width split is proved deterministically in
    /// `Gemma4MTPRowWidthSplitTests`.
    @Test func perRowWidthsKeepCommonWidthTokens() async throws {
        MLXRandom.seed(0x6E46)
        let target = Gemma4TextModel(try targetConfig())
        let drafter = try Gemma4AssistantDraftModel(config: drafterConfig())
        eval(target, drafter)
        let prompts = [
            makePromptTokens(length: 24, seed: 61, vocabSize: vocabSize),
            makePromptTokens(length: 40, seed: 62, vocabSize: vocabSize),
        ]
        var outputs: [Bool: [[Int]]] = [:]
        var splits: [Bool: Int] = [:]
        for perRow in [false, true] {
            let engine = try makeEngine(
                target: target, drafter: drafter, verification: .rectangular,
                rowWidths: perRow)
            let first = try engine.submit(greedy(id: 1, prompt: prompts[0], maxTokens: 48))
            let second = try engine.submit(greedy(id: 2, prompt: prompts[1], maxTokens: 48))
            async let firstOut = cbv2SchedCollect(first)
            async let secondOut = cbv2SchedCollect(second)
            let (a, b) = await (firstOut, secondOut)
            let metrics = try #require(engine.mtpMetricsSnapshot())
            await engine.shutdown()
            #expect(a.tokens.count == 48)
            #expect(b.tokens.count == 48)
            #expect(metrics.rounds >= 1, "no MTP round ran")
            splits[perRow] = metrics.rowWidthSplitSteps
            outputs[perRow] = [a.tokens, b.tokens]
        }
        #expect(splits[false] == 0)
        #expect(outputs[true] == outputs[false])
    }
}
