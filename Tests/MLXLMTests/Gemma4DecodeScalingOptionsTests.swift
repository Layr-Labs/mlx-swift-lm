// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite("Gemma 4 CBv2 decode scaling switches", .serialized)
struct Gemma4DecodeScalingOptionsTests {
    private func gemma4(headDim: Int = 64, globalHeadDim: Int = 64) throws -> Gemma4TextModel {
        let json = """
            {
                "model_type": "gemma4_text",
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "intermediate_size": 64,
                "num_attention_heads": 2,
                "head_dim": \(headDim),
                "global_head_dim": \(globalHeadDim),
                "num_key_value_heads": 1,
                "num_kv_shared_layers": 2,
                "layer_types": ["sliding_attention", "full_attention",
                                "sliding_attention", "full_attention"],
                "sliding_window": 16,
                "final_logit_softcapping": 30.0,
                "hidden_size_per_layer_input": 0,
                "use_double_wide_mlp": false,
                "tie_word_embeddings": true,
                "vocab_size": 64,
                "vocab_size_per_layer_input": 64,
                "rms_norm_eps": 1e-6
            }
            """
        return Gemma4TextModel(
            try JSONDecoder.json5().decode(Gemma4TextConfiguration.self, from: Data(json.utf8)))
    }

    private func withOverrides(
        batchDecodeFrame: Bool? = false,
        parallelArgMax: Bool? = false,
        idleWake: Bool? = false,
        longBackoff: Bool? = nil,
        coalesce: Bool? = nil,
        mtpRowWidths: Bool? = false,
        _ body: () throws -> Void
    ) rethrows {
        try Gemma4BatchDecodeFrame.$overrideForTesting.withValue(batchDecodeFrame) {
            try Gemma4ParallelArgMax.$overrideForTesting.withValue(parallelArgMax) {
                try Gemma4IdleWake.$overrideForTesting.withValue(idleWake) {
                    try Gemma4IdleWake.$longBackoffOverrideForTesting.withValue(longBackoff) {
                        try Gemma4IdleWake.$coalesceOverrideForTesting.withValue(coalesce) {
                            try Gemma4MTPRowWidths.$overrideForTesting.withValue(mtpRowWidths) {
                                try body()
                            }
                        }
                    }
                }
            }
        }
    }

    @Test func switchesAreOffUnlessGivenAnOnWord() {
        let on = ["1", "true", "YES", "on", " on "]
        let off = ["", "0", "false", "no", "off", "2", "onoff"]
        for raw in on {
            let env = ["DARKBLOOM_GEMMA4_CBV2_BATCH_DECODE_SCOPE": raw]
            #expect(Gemma4BatchDecodeFrame.enabled(environment: env), "\(raw)")
        }
        for raw in off {
            let env = ["DARKBLOOM_GEMMA4_CBV2_BATCH_DECODE_SCOPE": raw]
            #expect(!Gemma4BatchDecodeFrame.enabled(environment: env), "\(raw)")
        }
        #expect(!Gemma4BatchDecodeFrame.enabled(environment: [:]))

        #expect(
            Gemma4ParallelArgMax.enabled(environment: ["DARKBLOOM_GEMMA4_PARALLEL_ARGMAX": "1"]))
        #expect(
            !Gemma4ParallelArgMax.enabled(environment: ["DARKBLOOM_GEMMA4_PARALLEL_ARGMAX": "off"]))
        #expect(!Gemma4ParallelArgMax.enabled(environment: [:]))

        #expect(Gemma4MTPRowWidths.enabled(environment: ["DARKBLOOM_GEMMA4_MTP_ROW_WIDTHS": "on"]))
        #expect(!Gemma4MTPRowWidths.enabled(environment: ["DARKBLOOM_GEMMA4_MTP_ROW_WIDTHS": "0"]))
        #expect(!Gemma4MTPRowWidths.enabled(environment: [:]))
    }

    @Test func idleWakeIsScopedToGemma4AndRequiresItsMainSwitch() {
        let env = [
            "DARKBLOOM_GEMMA4_IDLE_WAKE": "1",
            "DARKBLOOM_GEMMA4_IDLE_WAKE_LONG_BACKOFF": "1",
            "DARKBLOOM_GEMMA4_IDLE_WAKE_COALESCE": "1",
        ]
        #expect(Gemma4IdleWake.applies(modelType: "gemma4_text", environment: env))
        #expect(Gemma4IdleWake.applies(modelType: "gemma4", environment: env))
        #expect(!Gemma4IdleWake.applies(modelType: "qwen4_moe_text", environment: env))
        #expect(!Gemma4IdleWake.applies(modelType: nil, environment: env))
        #expect(Gemma4IdleWake.longBackoff(modelType: "gemma4_text", environment: env))
        #expect(Gemma4IdleWake.coalesce(modelType: "gemma4_text", environment: env))

        let mainOnly = ["DARKBLOOM_GEMMA4_IDLE_WAKE": "1"]
        #expect(Gemma4IdleWake.applies(modelType: "gemma4_text", environment: mainOnly))
        #expect(!Gemma4IdleWake.longBackoff(modelType: "gemma4_text", environment: mainOnly))
        #expect(!Gemma4IdleWake.coalesce(modelType: "gemma4_text", environment: mainOnly))

        let extensionsOnly = [
            "DARKBLOOM_GEMMA4_IDLE_WAKE_LONG_BACKOFF": "1",
            "DARKBLOOM_GEMMA4_IDLE_WAKE_COALESCE": "1",
        ]
        #expect(!Gemma4IdleWake.applies(modelType: "gemma4_text", environment: extensionsOnly))
        #expect(!Gemma4IdleWake.longBackoff(modelType: "gemma4_text", environment: extensionsOnly))
        #expect(!Gemma4IdleWake.coalesce(modelType: "gemma4_text", environment: extensionsOnly))
    }

    @Test func modelConformancesFollowTheirOverrides() throws {
        let model = try gemma4()
        try withOverrides(
            parallelArgMax: false, idleWake: false, longBackoff: false, coalesce: false
        ) {
            let adapter = CBv2SteppableLanguageModelAdapter(model)
            #expect(!adapter.cbv2Capabilities.parallelArgMaxSampling)
            var expected = CBv2ModelCapabilities.attentionOnly
            expected.topPDrawVocabulary = model.vocabularySize
            #expect(adapter.cbv2Capabilities == expected)
            #expect(!adapter.cbv2WakesIdleEngine)
            #expect(!adapter.cbv2IdleWakeLongBackoff)
            #expect(!adapter.cbv2IdleWakeCoalesce)
        }
        try withOverrides(
            parallelArgMax: true, idleWake: true, longBackoff: true, coalesce: true
        ) {
            let adapter = CBv2SteppableLanguageModelAdapter(model)
            var expected = CBv2ModelCapabilities.attentionOnly
            expected.parallelArgMaxSampling = true
            expected.topPDrawVocabulary = model.vocabularySize
            #expect(adapter.cbv2Capabilities == expected)
            #expect(adapter.cbv2WakesIdleEngine)
            #expect(adapter.cbv2IdleWakeLongBackoff)
            #expect(adapter.cbv2IdleWakeCoalesce)
        }
        try withOverrides(idleWake: true, longBackoff: false, coalesce: false) {
            let adapter = CBv2SteppableLanguageModelAdapter(model)
            #expect(adapter.cbv2WakesIdleEngine)
            #expect(!adapter.cbv2IdleWakeLongBackoff)
            #expect(!adapter.cbv2IdleWakeCoalesce)
        }
    }

    @Test func batchDecodeFrameActivatesOnlyForMultiRowDecode() throws {
        let model = try gemma4()
        let shapes: [([Int], Bool)] = [
            ([2, 1], true), ([4, 1], true), ([8, 1], true),
            ([1, 1], false), ([9, 1], false), ([1, 8], false), ([4, 2], false),
        ]
        try withOverrides(batchDecodeFrame: false) {
            var active: Bool?
            model.cbv2BatchDecodeFrame(tokens: MLXArray.zeros([4, 1], dtype: .int32)) {
                active = Gemma4BatchDecodeProjection.active
                return 0
            }
            #expect(active == false)
        }
        try withOverrides(batchDecodeFrame: true) {
            for (shape, expected) in shapes {
                var active: Bool?
                model.cbv2BatchDecodeFrame(tokens: MLXArray.zeros(shape, dtype: .int32)) {
                    active = Gemma4BatchDecodeProjection.active
                    return 0
                }
                #expect(active == expected, "\(shape)")
            }
        }
    }

    @Test func batchDecodeFrameKeepsParentTokens() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try gemma4()
            let tokens = MLXArray((0 ..< 4).map { Int32(($0 * 7 + 3) % 64) }).reshaped(4, 1)
            let parent = model(tokens, cache: nil)
            let parentTokens = argMax(parent, axis: -1).asArray(Int32.self)

            try withOverrides(batchDecodeFrame: false) {
                let logits = model(tokens, cache: nil)
                #expect(argMax(logits, axis: -1).asArray(Int32.self) == parentTokens)
            }
            try withOverrides(batchDecodeFrame: true) {
                var active = false
                let logits = model.cbv2BatchDecodeFrame(tokens: tokens) {
                    active = Gemma4BatchDecodeProjection.active
                    return model(tokens, cache: nil)
                }
                #expect(active)
                #expect(argMax(logits, axis: -1).asArray(Int32.self) == parentTokens)
            }
        }
    }

    private func gemma4Wrapper() throws -> Gemma4Model {
        let json = """
            {
                "model_type": "gemma4",
                "vocab_size": 64,
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 32,
                    "num_hidden_layers": 4,
                    "intermediate_size": 64,
                    "num_attention_heads": 2,
                    "head_dim": 64,
                    "global_head_dim": 64,
                    "num_key_value_heads": 1,
                    "num_kv_shared_layers": 2,
                    "layer_types": ["sliding_attention", "full_attention",
                                    "sliding_attention", "full_attention"],
                    "sliding_window": 16,
                    "final_logit_softcapping": 30.0,
                    "hidden_size_per_layer_input": 0,
                    "use_double_wide_mlp": false,
                    "tie_word_embeddings": true,
                    "vocab_size": 64,
                    "vocab_size_per_layer_input": 64,
                    "rms_norm_eps": 1e-6
                }
            }
            """
        return Gemma4Model(
            try JSONDecoder.json5().decode(Gemma4Configuration.self, from: Data(json.utf8)))
    }

    @Test func wrapperForwardsGemma4Conformances() throws {
        let wrapper = try gemma4Wrapper()
        let text = wrapper.textModel
        let tokens = MLXArray.zeros([4, 1], dtype: .int32)
        let single = MLXArray.zeros([1, 1], dtype: .int32)
        try withOverrides(
            batchDecodeFrame: false, parallelArgMax: false, idleWake: false,
            longBackoff: false, coalesce: false, mtpRowWidths: false
        ) {
            let adapter = CBv2SteppableLanguageModelAdapter(wrapper)
            var expected = CBv2ModelCapabilities.attentionOnly
            expected.topPDrawVocabulary = text.vocabularySize
            #expect(adapter.cbv2Capabilities == expected)
            #expect(!adapter.cbv2WakesIdleEngine)
            #expect(!adapter.cbv2IdleWakeLongBackoff)
            #expect(!adapter.cbv2IdleWakeCoalesce)
            var active: Bool?
            wrapper.cbv2BatchDecodeFrame(tokens: tokens) {
                active = Gemma4BatchDecodeProjection.active
                return 0
            }
            #expect(active == false)
        }
        try withOverrides(
            batchDecodeFrame: true, parallelArgMax: true, idleWake: true,
            longBackoff: true, coalesce: true, mtpRowWidths: true
        ) {
            let adapter = CBv2SteppableLanguageModelAdapter(wrapper)
            var expected = CBv2ModelCapabilities.attentionOnly
            expected.parallelArgMaxSampling = true
            expected.topPDrawVocabulary = text.vocabularySize
            #expect(adapter.cbv2Capabilities == expected)
            #expect(adapter.cbv2Capabilities == text.cbv2Capabilities)
            #expect(adapter.cbv2WakesIdleEngine == text.cbv2WakesIdleEngine)
            #expect(adapter.cbv2IdleWakeLongBackoff == text.cbv2IdleWakeLongBackoff)
            #expect(adapter.cbv2IdleWakeCoalesce == text.cbv2IdleWakeCoalesce)
            var active: Bool?
            wrapper.cbv2BatchDecodeFrame(tokens: tokens) {
                active = Gemma4BatchDecodeProjection.active
                return 0
            }
            #expect(active == true)
            var singleActive: Bool?
            wrapper.cbv2BatchDecodeFrame(tokens: single) {
                singleActive = Gemma4BatchDecodeProjection.active
                return 0
            }
            #expect(singleActive == false)
        }
    }

    @Test func mtpDrafterOptsIntoLedgerRowWidths() throws {
        let targetJSON = """
            {
                "model_type": "gemma4_text",
                "hidden_size": 32,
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
                "vocab_size": 64,
                "vocab_size_per_layer_input": 64,
                "rms_norm_eps": 1e-6,
                "hidden_size_per_layer_input": 0,
                "use_double_wide_mlp": false
            }
            """
        let target = Gemma4TextModel(
            try JSONDecoder.json5().decode(
                Gemma4TextConfiguration.self, from: Data(targetJSON.utf8)))
        let drafterJSON = """
            {
                "model_type": "gemma4_assistant",
                "backbone_hidden_size": 32,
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
                    "vocab_size": 64,
                    "vocab_size_per_layer_input": 64,
                    "rms_norm_eps": 1e-6,
                    "hidden_size_per_layer_input": 0,
                    "use_double_wide_mlp": false
                }
            }
            """
        let drafter = try Gemma4AssistantDraftModel(
            config: try JSONDecoder.json5().decode(
                Gemma4AssistantConfiguration.self, from: Data(drafterJSON.utf8)))
        try withOverrides(mtpRowWidths: false) {
            let bound = try Gemma4CBv2MTPDrafter(drafter: drafter, target: target)
            #expect(!bound.commitsAcceptedPrefixPerRow)
        }
        try withOverrides(mtpRowWidths: true) {
            let bound = try Gemma4CBv2MTPDrafter(drafter: drafter, target: target)
            #expect(bound.commitsAcceptedPrefixPerRow)
        }
    }
}
