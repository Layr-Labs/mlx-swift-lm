// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXRandom
import Testing

@testable import MLXLLM
@_spi(Benchmarking) @testable import MLXLMCommon

/// `DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS`: Gemma 4 paged MTP verification
/// attends each `(row, column)` pair as a decode row of one segmented
/// dispatch; the parent keeps one serial dispatch per column. Tokens and KV
/// must match the parent, and the flag must stay off by default.
@Suite("Gemma 4 MTP columns-as-decode-rows", .serialized)
struct Gemma4MTPColumnsAsRowsTests {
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
        target: Gemma4TextModel, drafter: Gemma4AssistantDraftModel,
        verification: CBv2MTPVerificationMode = .rectangular,
        columnsAsRows: Bool?, rowWidths: Bool? = false
    ) throws -> (engine: EngineV2, caches: [PagedLayerCache]) {
        let kinds = target.cbv2LayerKinds
        let maxKVHeads = kinds.map(\.kvHeads).max() ?? 1
        let maxHeadDim = kinds.map { max($0.headDim, $0.valueHeadDim) }.max() ?? 64
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: PagedKVPoolConfig(
                capacityBytes: 64 << 20, dtype: .float32, maxPrefillChunk: 16,
                nominalMaxSequenceLength: 512,
                segmentSizeBytes: 2 * 16 * 2 * maxKVHeads * maxHeadDim * 4))
        let caches = backend.makeLayerCaches()
        let mtpDrafter = try Gemma4CBv2MTPDrafter(
            drafter: drafter, target: target, commitsAcceptedPrefixPerRow: rowWidths,
            batchesVerifyColumnsAsDecodeRows: columnsAsRows)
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
                enabled: true, maxDraftTokens: 1, maxSpeculativeBatch: 4,
                fixedDraftTokens: 1, verificationMode: verification,
                maxAutomaticRectangularTokens: 8))
        return (engine, caches)
    }

    private func greedy(id: UInt64, prompt: [Int], maxTokens: Int) -> CBv2Request {
        CBv2Request(
            id: CBv2RequestID(id), promptTokens: prompt,
            sampling: CBv2SamplingParams(temperature: 0), maxTokens: maxTokens)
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
        let parent = try Gemma4CBv2MTPDrafter(
            drafter: drafter, target: target, commitsAcceptedPrefixPerRow: nil)
        try Gemma4MTPColumnsAsRows.$overrideForTesting.withValue(false) {
            #expect(!parent.batchesVerifyColumnsAsDecodeRows)
            #expect(!parent.prefersBatchedRectangularAttention)
        }
        try Gemma4MTPColumnsAsRows.$overrideForTesting.withValue(true) {
            #expect(parent.batchesVerifyColumnsAsDecodeRows)
            #expect(!parent.prefersBatchedRectangularAttention)
        }
        let forcedOff = try Gemma4CBv2MTPDrafter(
            drafter: drafter, target: target, commitsAcceptedPrefixPerRow: nil,
            batchesVerifyColumnsAsDecodeRows: false)
        try Gemma4MTPColumnsAsRows.$overrideForTesting.withValue(true) {
            #expect(!forcedOff.batchesVerifyColumnsAsDecodeRows)
        }
        let forcedOn = try Gemma4CBv2MTPDrafter(
            drafter: drafter, target: target, commitsAcceptedPrefixPerRow: nil,
            batchesVerifyColumnsAsDecodeRows: true)
        try Gemma4MTPColumnsAsRows.$overrideForTesting.withValue(false) {
            #expect(forcedOn.batchesVerifyColumnsAsDecodeRows)
        }
    }

    @Test func draftGreedyArgMaxMatchesMLXWithParallelPick() throws {
        try #require(Device.defaultDevice().deviceType == .gpu)
        let logits = MLXRandom.normal([4, 9_000], key: MLXRandom.key(7)).asType(.bfloat16)
        eval(logits)
        let expected = argMax(logits, axis: -1).asType(.int32)
        try #require(CBv2ParallelArgMax.pick(logits) != nil)
        var parallelCalls = 0
        let picker: (MLXArray) -> MLXArray? = { array in
            parallelCalls += 1
            return CBv2ParallelArgMax.pick(array)?.tokens
        }
        try Gemma4ParallelArgMax.$overrideForTesting.withValue(false) {
            parallelCalls = 0
            let off = Gemma4CBv2MTPDrafter.greedyNext(logits, parallelPick: picker)
            #expect(parallelCalls == 0, "off path called parallel pick")
            #expect(off.dtype == .int32)
            #expect(off.asArray(Int32.self) == expected.asArray(Int32.self))
        }
        try Gemma4ParallelArgMax.$overrideForTesting.withValue(true) {
            parallelCalls = 0
            let on = Gemma4CBv2MTPDrafter.greedyNext(logits, parallelPick: picker)
            #expect(parallelCalls == 1, "on path did not use the parallel pick hook")
            #expect(on.dtype == .int32)
            #expect(on.asArray(Int32.self) == expected.asArray(Int32.self))
            let fallback = Gemma4CBv2MTPDrafter.greedyNext(logits) { _ in nil }
            #expect(fallback.dtype == .int32)
            #expect(fallback.asArray(Int32.self) == expected.asArray(Int32.self))
        }
    }

    /// Two concurrent rows run rectangular verify rounds together. With the
    /// flag on the paged layers take `attendColumnsAsDecodeRows`; the tokens
    /// equal the parent per-column loop, and the flag off takes no new path.
    @Test func rectangularRoundsUseDecodeRowsAndKeepTokens() async throws {
        MLXRandom.seed(0x6E47)
        let target = Gemma4TextModel(try targetConfig())
        let drafter = try Gemma4AssistantDraftModel(config: drafterConfig())
        eval(target, drafter)
        let prompts = [
            makePromptTokens(length: 24, seed: 71, vocabSize: vocabSize),
            makePromptTokens(length: 40, seed: 72, vocabSize: vocabSize),
        ]
        var outputs: [Bool: [[Int]]] = [:]
        var columnsAsRowsCalls: [Bool: Int] = [:]
        for columnsAsRows in [false, true] {
            let (engine, caches) = try makeEngine(
                target: target, drafter: drafter, columnsAsRows: columnsAsRows)
            let first = try engine.submit(greedy(id: 1, prompt: prompts[0], maxTokens: 48))
            let second = try engine.submit(greedy(id: 2, prompt: prompts[1], maxTokens: 48))
            async let firstOut = cbv2SchedCollect(first)
            async let secondOut = cbv2SchedCollect(second)
            let (a, b) = await (firstOut, secondOut)
            let metrics = try #require(engine.mtpMetricsSnapshot())
            let calls = caches.reduce(0) { $0 + $1.mtpColumnsAsRowsCalls }
            await engine.shutdown()
            #expect(a.tokens.count == 48)
            #expect(b.tokens.count == 48)
            #expect(metrics.rounds >= 1, "no MTP round ran")
            #expect(metrics.rectangularVerificationRounds > 0, "verification fell back")
            outputs[columnsAsRows] = [a.tokens, b.tokens]
            columnsAsRowsCalls[columnsAsRows] = calls
        }
        #expect(columnsAsRowsCalls[false] == 0)
        #expect((columnsAsRowsCalls[true] ?? 0) > 0, "no decode-row verify dispatch")
        #expect(outputs[true] == outputs[false])
    }

    /// Companion MTP benchmark path for benchmarks/gemma4-mtp-bench.sh.
    /// Skipped unless the script sets DARKBLOOM_RUN_MTP_BENCH=1. Runs the
    /// Gemma 4 MTP engine on the synthetic fixture (BenchCBv2 has no Gemma MTP
    /// drafter path) and records one timing line per process; each arm's
    /// switches are read once in its own process.
    @Test func mtpRectangularRoundTimingProbe() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["DARKBLOOM_RUN_MTP_BENCH"] == "1" else { return }
        let batch = Int(environment["DARKBLOOM_MTP_BENCH_BATCH"] ?? "") ?? 4
        let steps = Int(environment["DARKBLOOM_MTP_BENCH_STEPS"] ?? "") ?? 64
        try #require((1 ... 4).contains(batch))
        MLXRandom.seed(0x6E49)
        let target = Gemma4TextModel(try targetConfig())
        let drafter = try Gemma4AssistantDraftModel(config: drafterConfig())
        eval(target, drafter)
        let prompts = (0 ..< batch).map { index in
            makePromptTokens(
                length: 48 + 8 * index, seed: UInt64(90 + index), vocabSize: vocabSize)
        }
        let (engine, caches) = try makeEngine(
            target: target, drafter: drafter, columnsAsRows: nil, rowWidths: nil)
        var streams: [AsyncStream<CBv2Event>] = []
        for (index, prompt) in prompts.enumerated() {
            streams.append(
                try engine.submit(
                    greedy(id: UInt64(index + 1), prompt: prompt, maxTokens: steps)))
        }
        let clock = ContinuousClock()
        let start = clock.now
        var outputs: [[Int]] = []
        await withTaskGroup(of: [Int].self) { group in
            for stream in streams {
                group.addTask { await cbv2SchedCollect(stream).tokens }
            }
            while let tokens = await group.next() { outputs.append(tokens) }
        }
        let elapsed = start.duration(to: clock.now)
        let ms = Double(elapsed.components.seconds) * 1_000
            + Double(elapsed.components.attoseconds) / 1_000_000_000_000_000
        let metrics = try #require(engine.mtpMetricsSnapshot())
        let calls = caches.reduce(0) { $0 + $1.mtpColumnsAsRowsCalls }
        await engine.shutdown()
        let tokens = outputs.reduce(0) { $0 + $1.count }
        let arm = environment["DARKBLOOM_MTP_BENCH_ARM"] ?? "off"
        let tokensPerSecond = Double(tokens) / max(ms / 1_000, 0.000_001)
        let line =
            "MTP_BENCH arm=\(arm) batch=\(batch) steps=\(steps) tokens=\(tokens)"
            + " ms=\(String(format: "%.3f", ms)) tokens_per_s=\(String(format: "%.1f", tokensPerSecond))"
            + " columns_as_rows_calls=\(calls) rounds=\(metrics.rounds)"
            + " rectangular=\(metrics.rectangularVerificationRounds)"
            + " row_width_splits=\(metrics.rowWidthSplitSteps)"
        if let path = environment["DARKBLOOM_MTP_BENCH_OUT"], !path.isEmpty {
            try (line + "\n").write(toFile: path, atomically: true, encoding: .utf8)
        }
        print(line)
    }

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
                "vocab_size": 256,
                "vocab_size_per_layer_input": 256,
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
                    "vocab_size": 256,
                    "vocab_size_per_layer_input": 256,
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
    /// sliding/full layers with two KV-shared layers, and three concurrent
    /// rows longer than the sliding window.
    @Test func kvSharedLongRectangularRoundsUseDecodeRowsAndKeepTokens() async throws {
        MLXRandom.seed(0x6E48)
        let target = Gemma4TextModel(try kvSharedTargetConfig())
        let drafter = try Gemma4AssistantDraftModel(config: kvSharedDrafterConfig())
        eval(target, drafter)
        let prompts = [
            makePromptTokens(length: 80, seed: 81, vocabSize: vocabSize),
            makePromptTokens(length: 160, seed: 82, vocabSize: vocabSize),
            makePromptTokens(length: 120, seed: 83, vocabSize: vocabSize),
        ]
        var outputs: [Bool: [[Int]]] = [:]
        var columnsAsRowsCalls: [Bool: Int] = [:]
        for columnsAsRows in [false, true] {
            let (engine, caches) = try makeEngine(
                target: target, drafter: drafter, columnsAsRows: columnsAsRows)
            let first = try engine.submit(greedy(id: 1, prompt: prompts[0], maxTokens: 32))
            let second = try engine.submit(greedy(id: 2, prompt: prompts[1], maxTokens: 32))
            let third = try engine.submit(greedy(id: 3, prompt: prompts[2], maxTokens: 32))
            async let firstOut = cbv2SchedCollect(first)
            async let secondOut = cbv2SchedCollect(second)
            async let thirdOut = cbv2SchedCollect(third)
            let (a, b, c) = await (firstOut, secondOut, thirdOut)
            let metrics = try #require(engine.mtpMetricsSnapshot())
            let calls = caches.reduce(0) { $0 + $1.mtpColumnsAsRowsCalls }
            await engine.shutdown()
            #expect(a.tokens.count == 32)
            #expect(b.tokens.count == 32)
            #expect(c.tokens.count == 32)
            #expect(metrics.rounds >= 1, "no MTP round ran")
            #expect(metrics.rectangularVerificationRounds > 0, "verification fell back")
            outputs[columnsAsRows] = [a.tokens, b.tokens, c.tokens]
            columnsAsRowsCalls[columnsAsRows] = calls
        }
        #expect(columnsAsRowsCalls[false] == 0)
        #expect((columnsAsRowsCalls[true] ?? 0) > 0, "no decode-row verify dispatch")
        #expect(outputs[true] == outputs[false])
    }
}
