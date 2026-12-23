import Foundation
import MLX
import MLXNN
import MLXRandom
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// The MTP drafter's fused decode path keeps the parent's bytes, declines
/// without its switch, and only runs on qualified GPU families.
@Suite("Gemma 4 MTP drafter fused decode", .tags(.integration), .serialized)
struct Gemma4MTPDrafterFusedTests {
    private final class EventLog: @unchecked Sendable {
        var values: [Bool] = []
    }

    private static let eps: Float = 1e-6

    private var verified: Bool {
        Device.defaultDevice().deviceType == .gpu
            && Gemma4FusedNorms.verifiedFamilies.contains(AffineQuantizedVectors.family())
    }

    @Test func switchAcceptsExactOneOnly() {
        #expect(!Gemma4MTPDrafterFused.enabled(nil))
        #expect(!Gemma4MTPDrafterFused.enabled(""))
        #expect(!Gemma4MTPDrafterFused.enabled("0"))
        #expect(!Gemma4MTPDrafterFused.enabled("true"))
        #expect(!Gemma4MTPDrafterFused.enabled("yes"))
        #expect(!Gemma4MTPDrafterFused.enabled("on"))
        #expect(!Gemma4MTPDrafterFused.enabled(" 1"))
        #expect(!Gemma4MTPDrafterFused.enabled("01"))
        #expect(Gemma4MTPDrafterFused.enabled("1"))
    }

    private func assistantConfiguration(
        layers: Int = 4, hidden: Int = 64, intermediate: Int = 128,
        heads: Int = 2, kvHeads: Int = 1
    ) throws -> Gemma4AssistantConfiguration {
        let layerTypes = (0 ..< layers).map {
            $0 % 2 == 0 ? "\"sliding_attention\"" : "\"full_attention\""
        }.joined(separator: ", ")
        return try JSONDecoder().decode(
            Gemma4AssistantConfiguration.self,
            from: Data(
                """
                {
                    "model_type": "gemma4_assistant",
                    "backbone_hidden_size": \(hidden),
                    "use_ordered_embeddings": false,
                    "num_centroids": 8,
                    "centroid_intermediate_top_k": 2,
                    "text_config": {
                        "model_type": "gemma4_text",
                        "hidden_size": \(hidden),
                        "num_hidden_layers": \(layers),
                        "intermediate_size": \(intermediate),
                        "num_attention_heads": \(heads),
                        "head_dim": 32,
                        "global_head_dim": 32,
                        "num_key_value_heads": \(kvHeads),
                        "num_kv_shared_layers": \(layers),
                        "layer_types": [\(layerTypes)],
                        "sliding_window": 16,
                        "sliding_window_pattern": 2,
                        "final_logit_softcapping": null,
                        "tie_word_embeddings": true,
                        "vocab_size": 64,
                        "vocab_size_per_layer_input": 64,
                        "hidden_size_per_layer_input": 0,
                        "rope_parameters": {
                            "full_attention": {
                                "rope_theta": 1000000.0,
                                "partial_rotary_factor": 1.0
                            }
                        },
                        "rms_norm_eps": 1e-6,
                        "use_double_wide_mlp": false,
                        "enable_moe_block": false
                    }
                }
                """.utf8))
    }

    private func textConfiguration(moe: Bool) throws -> Gemma4TextConfiguration {
        let experts =
            moe
            ? "\"enable_moe_block\": true, \"num_experts\": 8, \"top_k_experts\": 2, \"moe_intermediate_size\": 32,"
            : "\"enable_moe_block\": false,"
        return try JSONDecoder().decode(
            Gemma4TextConfiguration.self,
            from: Data(
                """
                {
                    "model_type": "gemma4_text",
                    "hidden_size": 64,
                    "num_hidden_layers": 2,
                    "intermediate_size": 128,
                    "num_attention_heads": 2,
                    "head_dim": 32,
                    "global_head_dim": 32,
                    "num_key_value_heads": 1,
                    "num_kv_shared_layers": 2,
                    "layer_types": ["sliding_attention", "full_attention"],
                    "sliding_window": 16,
                    "sliding_window_pattern": 2,
                    "final_logit_softcapping": null,
                    "tie_word_embeddings": true,
                    "vocab_size": 64,
                    "vocab_size_per_layer_input": 64,
                    "hidden_size_per_layer_input": 0,
                    "rms_norm_eps": 1e-6,
                    "use_double_wide_mlp": false,
                    \(experts)
                }
                """.utf8))
    }

    private func randomize(
        _ module: Module, seed: UInt64, dtype: DType = .bfloat16
    ) throws {
        var weights = [String: MLXArray]()
        for (index, (name, parameter)) in module.parameters().flattened().sorted(by: {
            $0.0 < $1.0
        }).enumerated() {
            let key = MLXRandom.key(seed + UInt64(index))
            if parameter.ndim < 2 {
                let base: Float = name.hasSuffix("layer_scalar") ? 0.5 : 1
                weights[name] = (MLXRandom.normal(parameter.shape, key: key) / 8 + base)
                    .asType(dtype)
            } else {
                weights[name] = (MLXRandom.normal(parameter.shape, key: key) / 16).asType(dtype)
            }
        }
        try module.update(parameters: .unflattened(weights), verify: .all)
        module.train(false)
        eval(module)
    }

    private func bytes(_ x: MLXArray) -> Data {
        eval(x)
        return x.asData(access: .copy).data
    }

    private func makeSharedKV(
        batch: Int, kvHeads: Int, length: Int, headDim: Int, seed: UInt64,
        dtype: DType = .bfloat16
    ) -> Gemma4SharedKV {
        func pair(_ offset: UInt64) -> (MLXArray, MLXArray) {
            let k = MLXRandom.normal(
                [batch, kvHeads, length, headDim], key: MLXRandom.key(seed + offset)
            ).asType(dtype)
            let v = MLXRandom.normal(
                [batch, kvHeads, length, headDim], key: MLXRandom.key(seed + offset + 1)
            ).asType(dtype)
            eval(k, v)
            return (k, v)
        }
        return Gemma4SharedKV(fullAttention: pair(1), slidingAttention: pair(3))
    }

    @Test func parentPathWithoutSwitchAndOnCpu() throws {
        try Device.withDefaultDevice(.cpu) {
            let drafter = try Gemma4AssistantDraftModel(
                config: try assistantConfiguration())
            try randomize(drafter, seed: 21_001, dtype: .float32)
            let sharedKV = makeSharedKV(
                batch: 1, kvHeads: 1, length: 32, headDim: 32, seed: 21_100,
                dtype: .float32)
            let inputs =
                (MLXRandom.normal(
                    [1, 1, 128], key: MLXRandom.key(21_200)
                )).asType(.float32)
            let baseline = drafter(
                inputsEmbeds: inputs, sharedKV: sharedKV, positionOffset: .scalar(4))
            let baselineBytes = (bytes(baseline.lastHidden), bytes(baseline.logits))
            let log = EventLog()
            Gemma4MTPDrafterFused.$enabledOverride.withValue(true) {
                Gemma4MTPDrafterFused.$observerForTesting.withValue({ log.values.append($0) }) {
                    let output = drafter(
                        inputsEmbeds: inputs, sharedKV: sharedKV, positionOffset: .scalar(4))
                    #expect(bytes(output.lastHidden) == baselineBytes.0)
                    #expect(bytes(output.logits) == baselineBytes.1)
                }
            }
            #expect(log.values == [false])
        }
    }

    @Test func switchOffRunsNoNewCode() throws {
        let drafter = try Gemma4AssistantDraftModel(
            config: try assistantConfiguration())
        try randomize(drafter, seed: 22_001, dtype: .float32)
        let sharedKV = makeSharedKV(
            batch: 1, kvHeads: 1, length: 32, headDim: 32, seed: 22_100,
            dtype: .float32)
        let inputs =
            (MLXRandom.normal(
                [1, 1, 128], key: MLXRandom.key(22_200)
            )).asType(.float32)
        let log = EventLog()
        Gemma4MTPDrafterFused.$enabledOverride.withValue(false) {
            Gemma4MTPDrafterFused.$observerForTesting.withValue({ log.values.append($0) }) {
                let output = drafter(
                    inputsEmbeds: inputs, sharedKV: sharedKV, positionOffset: .scalar(4))
                eval(output.lastHidden, output.logits)
            }
        }
        #expect(log.values.isEmpty)
    }

    @Test func guardsDeclineUnqualifiedCalls() throws {
        let config = try assistantConfiguration()
        let drafter = try Gemma4AssistantDraftModel(config: config)
        try randomize(drafter, seed: 23_001)
        let textConfig = config.textConfig
        let sharedKV = makeSharedKV(batch: 1, kvHeads: 1, length: 32, headDim: 32, seed: 23_100)
        let inputs =
            (MLXRandom.normal(
                [1, 1, 128], key: MLXRandom.key(23_200)
            )).asType(.bfloat16)
        let projected = drafter.preProjection(inputs)
        let masks = Gemma4DrafterMasks(full: .none, sliding: .none)
        let moeConfig = try textConfiguration(moe: true)
        let moe = Gemma4TextModelInner(moeConfig, forceSharedKV: true)
        Gemma4MTPDrafterFused.$enabledOverride.withValue(true) {
            // Wide prefill-shaped rows are outside the decode/verify scope.
            let wide = MLXArray.zeros([1, 17, projected.dim(-1)], dtype: .bfloat16)
            #expect(
                !Gemma4MTPDrafterFused.supports(
                    wide, model: drafter.model, textConfig: textConfig))
            // A mismatched layer-type list or activation dtype falls through.
            var shortTypes = textConfig
            shortTypes.layerTypes = []
            #expect(
                !Gemma4MTPDrafterFused.supports(
                    projected, model: drafter.model, textConfig: shortTypes))
            #expect(
                !Gemma4MTPDrafterFused.supports(
                    MLXArray.zeros([1, 1, projected.dim(-1)], dtype: .float16),
                    model: drafter.model, textConfig: textConfig))
            // Training mode never compiles/fuses.
            drafter.train(true)
            #expect(
                !Gemma4MTPDrafterFused.supports(
                    projected, model: drafter.model, textConfig: textConfig))
            drafter.train(false)
            // MoE layers stay on the parent path.
            #expect(
                !Gemma4MTPDrafterFused.supports(
                    projected, model: moe, textConfig: moeConfig))
            // With the switch off even a qualified model declines before any work.
            Gemma4MTPDrafterFused.$enabledOverride.withValue(false) {
                #expect(
                    !Gemma4MTPDrafterFused.supports(
                        projected, model: drafter.model, textConfig: textConfig))
                #expect(
                    Gemma4MTPDrafterFused.forward(
                        projected, sharedKV: sharedKV, positionOffset: .scalar(4),
                        masks: masks, model: drafter.model, textConfig: textConfig) == nil)
            }
        }
    }

    @Test func qualifiedDrafterKeepsBitsAndRunsFused() throws {
        guard verified else { return }
        let drafter = try Gemma4AssistantDraftModel(
            config: try assistantConfiguration())
        try randomize(drafter, seed: 24_001)
        let sharedKV = makeSharedKV(batch: 2, kvHeads: 1, length: 8, headDim: 32, seed: 24_100)
        let inputs =
            (MLXRandom.normal(
                [2, 1, 128], key: MLXRandom.key(24_200)
            )).asType(.bfloat16)
        let masks = Gemma4DrafterMasks(full: .none, sliding: .none)
        let offsets = Gemma4.PositionOffset.batch(MLXArray([Int32(5), Int32(17)]))
        let reference = Gemma4MTPDrafterFused.$enabledOverride.withValue(false) {
            drafter(
                inputsEmbeds: inputs, sharedKV: sharedKV, positionOffset: offsets,
                masks: masks)
        }
        let expected = (bytes(reference.lastHidden), bytes(reference.logits))
        let log = EventLog()
        Gemma4MTPDrafterFused.$enabledOverride.withValue(true) {
            Gemma4MTPDrafterFused.$observerForTesting.withValue({ log.values.append($0) }) {
                let fused = drafter(
                    inputsEmbeds: inputs, sharedKV: sharedKV, positionOffset: offsets,
                    masks: masks)
                #expect(bytes(fused.lastHidden) == expected.0)
                #expect(bytes(fused.logits) == expected.1)
            }
        }
        #expect(log.values == [true])
        // `supports` reads the switch too, which no profile sets.
        Gemma4MTPDrafterFused.$enabledOverride.withValue(true) {
            #expect(
                Gemma4MTPDrafterFused.supports(
                    drafter.preProjection(inputs), model: drafter.model,
                    textConfig: drafter.config.textConfig))
        }
    }

    @Test func qualifiedDrafterWithPreparedMaskArrayKeepsBits() throws {
        guard verified else { return }
        let drafter = try Gemma4AssistantDraftModel(
            config: try assistantConfiguration(layers: 2))
        try randomize(drafter, seed: 25_001)
        let sharedKV = makeSharedKV(batch: 1, kvHeads: 1, length: 32, headDim: 32, seed: 25_100)
        let inputs =
            (MLXRandom.normal(
                [1, 1, 128], key: MLXRandom.key(25_200)
            )).asType(.bfloat16)
        let reference = Gemma4MTPDrafterFused.$enabledOverride.withValue(false) {
            drafter(inputsEmbeds: inputs, sharedKV: sharedKV, positionOffset: .scalar(4))
        }
        let expected = (bytes(reference.lastHidden), bytes(reference.logits))
        let fused = Gemma4MTPDrafterFused.$enabledOverride.withValue(true) {
            drafter(inputsEmbeds: inputs, sharedKV: sharedKV, positionOffset: .scalar(4))
        }
        #expect(bytes(fused.lastHidden) == expected.0)
        #expect(bytes(fused.logits) == expected.1)
    }
}
