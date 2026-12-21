// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXNN
import MLXRandom
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {
    @Suite(.serialized)
    struct EngineWorkIntervalReplayTests {
        @Test func rollbackDoesNotCreateAnInterval() {
            for value in ["0", "false", " OFF ", "no"] {
                let interval = CBv2EngineWorkInterval.make(environment: [
                    "DARKBLOOM_CBV2_ENGINE_WORK_INTERVAL": value
                ])
                #expect(interval == nil)
            }
        }

        @Test(.enabled(if: CBv2EngineWorkInterval.make(environment: [:]) != nil))
        func onlyTheJoiningThreadCanFinish() throws {
            let interval = try #require(CBv2EngineWorkInterval.make(environment: [:]))
            let done = DispatchSemaphore(value: 0)
            let joined = interval.enterStep()
            try #require(joined)
            defer { #expect(interval.exitStep()) }
            Thread.detachNewThread {
                defer { done.signal() }
                #expect(!interval.enterStep())
                interval.restartPeriod()
                #expect(!interval.exitStep())
            }
            let result = done.wait(timeout: .now() + 10)
            try #require(result == .success)
            interval.restartPeriod()
        }

        private static func makeSyntheticInkling2Target(dtype: DType = .bfloat16) throws
            -> Inkling2Model
        {
            let visits = [1, 5, 8, 10]
            let config: [String: Any] = [
                "model_type": "inkling2_loop",
                "text_config": [
                    "hidden_size": 128, "num_hidden_layers": 6, "vocab_size": 64,
                    "unpadded_vocab_size": 60, "num_attention_heads": 2, "num_key_value_heads": 1,
                    "head_dim": 64, "d_rel": 4, "rel_extent": 24, "log_scaling_n_floor": 8,
                    "log_scaling_alpha": 0.5, "qk_l2_clip_threshold": 8.0,
                    "rel_l2_clip_threshold": 2.0, "local_layer_ids": [0, 2, 4],
                    "sconv_kernel_size": 4, "final_logit_softcapping": 30.0,
                    "sliding_window_size": 24, "n_layers_per_attn_res_block": 2,
                    "n_routed_experts": 8, "num_experts_per_tok": 2, "intermediate_size": 32,
                    "loop_config": [
                        "core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 8,
                    ],
                ] as [String: Any],
                "mtp_config": [
                    "hidden_size": 128, "num_hidden_layers": 3, "num_attention_heads": 2,
                    "num_key_value_heads": 1, "head_dim": 64, "intermediate_size": 64,
                    "rms_norm_eps": 1e-6, "rope_theta": 1_000_000.0, "local_layer_ids": [0, 2],
                    "sliding_window_size": 16, "block_size": 8, "markov_rank": 16,
                    "markov_head_type": "rnn_hidden", "target_layer_ids": visits,
                ] as [String: Any],
            ]
            let model = Inkling2Model(
                try SyntheticModel.configuration(Inkling2Configuration.self, config))
            SyntheticModel.randomize(model, seed: 41)
            if dtype != .float32 {
                _ = model.update(
                    parameters: ModuleParameters.unflattened(
                        model.parameters().flattened().map {
                            (
                                $0.0,
                                $0.1.dtype == .float32 && !Inkling2Checkpoint.keepsFP32($0.0)
                                    ? $0.1.asType(dtype) : $0.1
                            )
                        }))
            }
            eval(model)
            return model
        }

        private static func makeSyntheticDSparkDrafter(
            target: Inkling2Model, dtype: DType = .bfloat16
        ) throws -> Inkling2DSparkDrafter {
            let visits = [1, 5, 8, 10]
            let configuration = Inkling2DSparkConfiguration(
                hiddenSize: 128, numHiddenLayers: 3, numAttentionHeads: 2, numKeyValueHeads: 1,
                headDim: 64, intermediateSize: 64, localLayerIds: [0, 2], slidingWindowSize: 64,
                blockSize: 8, markovRank: 16, targetLayerIds: visits, vocabularySize: 60,
                paddedVocabularySize: 64, finalLogitSoftcapping: 30, targetLayerVisits: 10)
            try configuration.validate()
            let model = Inkling2DSparkModel(configuration)
            SyntheticModel.randomize(model, seed: 19)
            if dtype != .float32 {
                _ = model.update(
                    parameters: ModuleParameters.unflattened(
                        model.parameters().flattened().map { ($0.0, $0.1.asType(dtype)) }))
            }
            eval(model)
            model.prepareDerivedWeights()
            return Inkling2DSparkDrafter(
                model: model, target: target, requiredVerificationMode: .rectangularExact,
                commitsAcceptedPrefixPerRow: true)
        }

        private static func makeEngine(
            _ model: Inkling2Model, drafter: Inkling2DSparkDrafter?, dtype: DType = .bfloat16,
            rows: Int
        ) throws -> EngineV2 {
            let kinds = model.cbv2LayerKinds
            let types = Array(repeating: dtype, count: kinds.count)
            let paged = try PagedKVBackend(
                layerKinds: kinds,
                config: .init(
                    capacityBytes: 16 << 20, dtype: dtype, maxPrefillChunk: 32,
                    nominalMaxSequenceLength: 256, segmentSizeBytes: 1 << 20, layerDTypes: types))
            let storage = paged.makeLayerCaches()
            let caches = model.newCacheV2 { index, _ in storage[index] }
            return EngineV2(
                model: CBv2SteppableLanguageModelAdapter(model), layerKinds: kinds, backend: paged,
                cacheProvider: CBv2LayerCacheBank(caches: caches), sampler: CBv2GreedySampler(),
                schedulerConfig: .init(
                    maxConcurrentRequests: rows, maxBatchedTokensPerStep: 256,
                    prefillChunkSize: 16, maxWaiting: 16, enablePrefixCache: false),
                admissionConfig: .init(watermarkFraction: 0),
                mtpDrafter: drafter,
                mtpConfig: drafter == nil
                    ? .init()
                    : Inkling2DSparkDrafter.defaultMTPConfig(maxDraftTokens: 3, adaptive: false))
        }

        private static func runRequests(
            _ engine: EngineV2, prompts: [[Int]], tokens: Int
        ) async throws -> [[Int]] {
            let streams = try prompts.enumerated().map { index, prompt in
                try engine.submit(
                    .init(
                        id: .init(UInt64(index + 1)), promptTokens: prompt,
                        sampling: .init(temperature: 0), maxTokens: tokens,
                        prefixCacheEnabled: false))
            }
            var outputs: [[Int]] = []
            for stream in streams {
                outputs.append(
                    try await cbv2CollectFinished(
                        stream, timeoutSeconds: 180, expectedTokens: tokens
                    ).tokens)
            }
            return outputs
        }

        @Test func independentEngineQueuesCanOverlap() async throws {
            let first = try Self.makeEngine(Self.makeSyntheticInkling2Target(), drafter: nil, rows: 1)
            let second = try Self.makeEngine(Self.makeSyntheticInkling2Target(), drafter: nil, rows: 1)
            if let interval = first.loopForTesting.workInterval {
                #expect(second.loopForTesting.workInterval !== interval)
            }
            let prompts = [[2, 7, 13, 19, 5, 11, 17, 23, 3, 9]]
            do {
                async let a = Self.runRequests(first, prompts: prompts, tokens: 24)
                async let b = Self.runRequests(second, prompts: prompts, tokens: 24)
                let (left, right) = try await (a, b)
                #expect(left == right)
            } catch {
                await first.shutdown()
                await second.shutdown()
                throw error
            }
            await first.shutdown()
            await second.shutdown()
        }

        @Test func cancelFromAnotherThreadThenReplay() async throws {
            let target = try Self.makeSyntheticInkling2Target()
            let prompt = [2, 7, 13, 19, 5, 11, 17, 23, 3, 9]
            let drafter = try Self.makeSyntheticDSparkDrafter(target: target)
            let engine = try Self.makeEngine(target, drafter: drafter, rows: 1)
            do {
                let victim = try engine.submit(.init(
                    id: .init(7), promptTokens: prompt, sampling: .init(temperature: 0),
                    maxTokens: 128, prefixCacheEnabled: false))
                var received = 0
                var cancelled = false
                for await event in victim {
                    switch event {
                    case .delta(_, let ids, _):
                        let previous = received
                        received += ids.count
                        if previous < 6 && received >= 6 {
                            await withCheckedContinuation { done in
                                Thread.detachNewThread {
                                    engine.cancel(.init(7))
                                    done.resume()
                                }
                            }
                        }
                    case .finished(let reason, _): cancelled = reason == .cancelled
                    }
                }
                #expect(cancelled)
                let replay = try await Self.runRequests(engine, prompts: [prompt], tokens: 12)
                let reference = try Self.makeEngine(target, drafter: nil, rows: 1)
                let expected = try await Self.runRequests(reference, prompts: [prompt], tokens: 12)
                await reference.shutdown()
                #expect(replay == expected)
            } catch {
                await engine.shutdown()
                throw error
            }
            await engine.shutdown()
        }
    }
}
