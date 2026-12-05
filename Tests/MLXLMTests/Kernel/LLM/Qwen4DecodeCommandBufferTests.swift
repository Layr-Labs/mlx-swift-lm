// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {
    @Suite("Qwen4 decode command buffers", .serialized)
    struct Qwen4DecodeCommandBufferTests {
        /// The miniature GDN + QSA target of `Qwen4NativeCheckpointEngineTests`
        /// with four experts (top two) so the routed bank is exercised.
        private static func configuration() -> Qwen4ExpTextConfiguration {
            var c = Qwen4ExpTextConfiguration()
            c.hiddenSize = 64
            c.hiddenLayers = 2
            c.attentionHeads = 2
            c.kvHeads = 1
            c.headDim = 64
            c.linearNumValueHeads = 2
            c.linearNumKeyHeads = 1
            c.linearKeyHeadDim = 64
            c.linearValueHeadDim = 64
            c.vocabularySize = 64
            c.maxPositionEmbeddings = 512
            c.fullAttentionInterval = 2
            c.layerTypes = ["linear_attention", "qwen_sparse_attention"]
            c.hcCount = 2
            c.hcLowrank = 8
            c.pleLayerIds = []
            c.pleEmbedDim = 64
            c.indexerNHeads = 2
            c.indexerKVHeads = 1
            c.indexerHeadDim = 32
            c.indexerBudget = 16
            c.indexerCompressRatio = 4
            c.numExperts = 4
            c.numExpertsPerTok = 2
            c.sharedExpertIntermediateSize = 32
            c.moeIntermediateSize = 32
            c.mropeSection = [2, 1, 1]
            c.partialRotaryFactor = 0.25
            c.mtpNumHiddenLayers = 1
            return c
        }

        private static func model(seed: UInt64 = 8301) -> Qwen4ExpTextModel {
            MLXRandom.seed(seed)
            let model = Qwen4ExpTextModel(configuration())
            model.update(
                parameters: ModuleParameters.unflattened(
                    model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
            eval(model)
            return model
        }

        @Test func declaresLimitsThroughTheSteppableAdapter() throws {
            defer { Qwen4ExpDecodeCommandBuffers.overrideForTesting = nil }
            let limits = GPU.CommandBufferLimits(operations: 400, megabytes: 1 << 20)
            Qwen4ExpDecodeCommandBuffers.overrideForTesting = .some(limits)
            let text = Self.model()
            let wrapped = Qwen4ExpModel(Qwen4ExpConfiguration(textConfig: Self.configuration()))
            for model in [text as any LanguageModel, wrapped] {
                let adapter = CBv2SteppableLanguageModelAdapter(model)
                #expect(adapter.decodeCommandBufferLimits == limits)
                #expect(adapter.speculativeCommandBufferLimits == limits)
            }
            Qwen4ExpDecodeCommandBuffers.overrideForTesting = .some(nil)
            let adapter = CBv2SteppableLanguageModelAdapter(text)
            #expect(adapter.decodeCommandBufferLimits == nil)
            #expect(adapter.speculativeCommandBufferLimits == nil)
        }

        @Test func theSwitchParsesOperationCounts() {
            #expect(Qwen4ExpDecodeCommandBuffers.defaultOperations == 400)
            for unset in [nil, "", " ", "on", "x1"] as [String?] {
                #expect(
                    Qwen4ExpDecodeCommandBuffers.operations(unset) == 400,
                    "\(String(describing: unset))")
            }
            #expect(Qwen4ExpDecodeCommandBuffers.operations("100") == 100)
            #expect(Qwen4ExpDecodeCommandBuffers.operations(" 1000 ") == 1000)
            for off in ["0", "-1", " 0 "] {
                #expect(Qwen4ExpDecodeCommandBuffers.operations(off) == nil, "\(off)")
                #expect(Qwen4ExpDecodeCommandBuffers.limits(off) == nil, "\(off)")
            }
            #expect(
                Qwen4ExpDecodeCommandBuffers.limits("100")
                    == GPU.CommandBufferLimits(operations: 100, megabytes: 1 << 20))
        }

        /// One prompt and four one-token steps through a fresh cache under
        /// `limits`; every step's logits, as bytes.
        private static func decodeBytes(
            _ model: Qwen4ExpTextModel, limits: GPU.CommandBufferLimits
        ) throws -> [Data] {
            let cache = model.newCache(parameters: nil)
            let prompt = MLXArray((0 ..< 7).map { Int32(($0 * 5 + 3) % 64) }).reshaped(1, -1)
            var steps: [Data] = []
            var logits = GPU.withCommandBufferLimits(limits) {
                let out = model(prompt, cache: cache)
                eval(out)
                return out
            }
            steps.append(logits.asData(access: .copy).data)
            for _ in 0 ..< 4 {
                let next = argMax(logits[0..., -1, 0...], axis: -1).reshaped(1, 1)
                logits = GPU.withCommandBufferLimits(limits) {
                    let out = model(next, cache: cache)
                    eval(out)
                    return out
                }
                steps.append(logits.asData(access: .copy).data)
            }
            return steps
        }

        /// The decode limits against a commit every two kernel dispatches (the
        /// finest split MLX allows): the same bytes at every step.
        @Test func decodeLimitsKeepExactBytes() throws {
            let model = Self.model()
            let everyOperation = GPU.CommandBufferLimits(operations: 1, megabytes: 1)
            let expected = try Self.decodeBytes(model, limits: everyOperation)
            let actual = try Self.decodeBytes(
                model, limits: GPU.CommandBufferLimits(operations: 400, megabytes: 1 << 20))
            #expect(expected.count == 5)
            #expect(expected == actual)
        }
    }
}
