// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite("Gemma 4 CBv2 tuning edge cases", .serialized)
struct Gemma4CBv2TuningEdgeTests {
    private static let onWords = [
        "1", "true", "True", "TRUE", "yes", "Yes", "YES", "on", "On", "ON",
        " 1 ", "\tTrUe\n", "\nYES\r\n", " on ",
    ]

    private static let offWords = [
        "", " ", "\t", "\n", "0", "00", "false", "False", "OFF", "no", "No",
        "n", "y", "2", "-1", "onoff", "enabled", "1 1", "tru", "yes!", "0\n", "off ",
    ]

    private func gemma4Text() throws -> Gemma4TextModel {
        let json = """
            {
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
            """
        return Gemma4TextModel(
            try JSONDecoder.json5().decode(Gemma4TextConfiguration.self, from: Data(json.utf8)))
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

    private func mtpTarget() throws -> Gemma4TextModel {
        let json = """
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
        return Gemma4TextModel(
            try JSONDecoder.json5().decode(Gemma4TextConfiguration.self, from: Data(json.utf8)))
    }

    private func mtpDrafter() throws -> Gemma4AssistantDraftModel {
        let json = """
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
        return try Gemma4AssistantDraftModel(
            config: try JSONDecoder.json5().decode(
                Gemma4AssistantConfiguration.self, from: Data(json.utf8)))
    }

    private func withOverrides(
        batchDecodeFrame: Bool? = false,
        parallelArgMax: Bool? = false,
        idleWake: Bool? = false,
        longBackoff: Bool? = nil,
        coalesce: Bool? = nil,
        mtpRowWidths: Bool? = false,
        hotpath: Bool? = false,
        _ body: () throws -> Void
    ) rethrows {
        try Gemma4BatchDecodeFrame.$overrideForTesting.withValue(batchDecodeFrame) {
            try Gemma4ParallelArgMax.$overrideForTesting.withValue(parallelArgMax) {
                try Gemma4IdleWake.$overrideForTesting.withValue(idleWake) {
                    try Gemma4IdleWake.$longBackoffOverrideForTesting.withValue(longBackoff) {
                        try Gemma4IdleWake.$coalesceOverrideForTesting.withValue(coalesce) {
                            try Gemma4MTPRowWidths.$overrideForTesting.withValue(mtpRowWidths) {
                                try CBv2StepHotpath.$overrideForTesting.withValue(hotpath) {
                                    try body()
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private func withHotpath<T>(_ enabled: Bool, _ body: () throws -> T) rethrows -> T {
        try CBv2StepHotpath.$overrideForTesting.withValue(enabled) {
            try body()
        }
    }

    private func exerciseFrame<M: CBv2BatchDecodeFrameModel>(
        _ model: M, shape: [Int]
    ) -> (active: Bool, result: Int) {
        var active = false
        let result: Int = model.cbv2BatchDecodeFrame(
            tokens: MLXArray.zeros(shape, dtype: .int32)
        ) {
            active = Gemma4BatchDecodeProjection.active
            return 7
        }
        return (active, result)
    }

    @Test func switchParsingEdgeCasesAndKeyIsolation() {
        let onWords = Self.onWords
        let offWords = Self.offWords

        func check(_ key: String, _ parse: ([String: String]) -> Bool) {
            for word in onWords {
                #expect(parse([key: word]), "\(key)=\(word)")
            }
            for word in offWords {
                #expect(!parse([key: word]), "\(key)=\(word)")
            }
            #expect(!parse([:]))
            #expect(!parse(["DARKBLOOM_UNRELATED": "1"]))
            #expect(!parse([key.lowercased(): "1"]))
            #expect(!parse([key + " ": "1"]))
            for other in [
                "DARKBLOOM_GEMMA4_CBV2_BATCH_DECODE_SCOPE",
                "DARKBLOOM_GEMMA4_MTP_ROW_WIDTHS",
                "DARKBLOOM_GEMMA4_PARALLEL_ARGMAX",
                "DARKBLOOM_GEMMA4_IDLE_WAKE",
                "DARKBLOOM_CBV2_STEP_HOTPATH",
                "DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS",
                "DARKBLOOM_CBV2_PAGED_SCRATCH_REUSE",
            ] where other != key {
                #expect(!parse([other: "1"]), "\(key) leaked from \(other)")
            }
        }

        #expect(
            Gemma4BatchDecodeFrame.environmentKey == "DARKBLOOM_GEMMA4_CBV2_BATCH_DECODE_SCOPE")
        #expect(Gemma4ParallelArgMax.environmentKey == "DARKBLOOM_GEMMA4_PARALLEL_ARGMAX")
        #expect(Gemma4MTPRowWidths.environmentKey == "DARKBLOOM_GEMMA4_MTP_ROW_WIDTHS")
        #expect(CBv2StepHotpath.environmentKey == "DARKBLOOM_CBV2_STEP_HOTPATH")
        #expect(Gemma4IdleWake.environmentKey == "DARKBLOOM_GEMMA4_IDLE_WAKE")
        #expect(Gemma4IdleWake.longBackoffKey == "DARKBLOOM_GEMMA4_IDLE_WAKE_LONG_BACKOFF")
        #expect(Gemma4IdleWake.coalesceKey == "DARKBLOOM_GEMMA4_IDLE_WAKE_COALESCE")
        #expect(Gemma4MTPColumnsAsRows.environmentKey == "DARKBLOOM_GEMMA4_MTP_COLUMNS_AS_ROWS")
        #expect(PagedKVScratchOptIn.environmentKey == "DARKBLOOM_CBV2_PAGED_SCRATCH_REUSE")

        check(Gemma4BatchDecodeFrame.environmentKey, Gemma4BatchDecodeFrame.enabled(environment:))
        check(Gemma4ParallelArgMax.environmentKey, Gemma4ParallelArgMax.enabled(environment:))
        check(Gemma4MTPRowWidths.environmentKey, Gemma4MTPRowWidths.enabled(environment:))
        check(CBv2StepHotpath.environmentKey, CBv2StepHotpath.enabled(environment:))
        check(
            Gemma4MTPColumnsAsRows.environmentKey, Gemma4MTPColumnsAsRows.enabled(environment:))
        check(PagedKVScratchOptIn.environmentKey, PagedKVScratchOptIn.enabled(environment:))

        for word in onWords {
            #expect(Gemma4IdleWake.isOn(word), "\(word)")
        }
        for word in offWords {
            #expect(!Gemma4IdleWake.isOn(word), "\(word)")
        }
        #expect(!Gemma4IdleWake.isOn(nil))
        for word in onWords {
            let env = [Gemma4IdleWake.environmentKey: word]
            #expect(Gemma4IdleWake.applies(modelType: "gemma4_text", environment: env))
            #expect(Gemma4IdleWake.applies(modelType: "gemma4_unified", environment: env))
            #expect(Gemma4IdleWake.applies(modelType: "gemma4", environment: env))
            #expect(!Gemma4IdleWake.applies(modelType: "qwen4_moe_text", environment: env))
            #expect(!Gemma4IdleWake.applies(modelType: "gemma", environment: env))
            #expect(!Gemma4IdleWake.applies(modelType: nil, environment: env))
        }
        for word in offWords {
            #expect(
                !Gemma4IdleWake.applies(
                    modelType: "gemma4_text", environment: [Gemma4IdleWake.environmentKey: word]),
                "\(word)")
        }
        let extensions = [
            Gemma4IdleWake.longBackoffKey: "1",
            Gemma4IdleWake.coalesceKey: "1",
        ]
        #expect(!Gemma4IdleWake.applies(modelType: "gemma4_text", environment: extensions))
        #expect(!Gemma4IdleWake.longBackoff(modelType: "gemma4_text", environment: extensions))
        #expect(!Gemma4IdleWake.coalesce(modelType: "gemma4_text", environment: extensions))
        let mainOnly = [Gemma4IdleWake.environmentKey: "1"]
        #expect(!Gemma4IdleWake.longBackoff(modelType: "gemma4_text", environment: mainOnly))
        #expect(!Gemma4IdleWake.coalesce(modelType: "gemma4_text", environment: mainOnly))
        let full = extensions.merging(mainOnly) { _, new in new }
        #expect(Gemma4IdleWake.longBackoff(modelType: "gemma4_text", environment: full))
        #expect(Gemma4IdleWake.coalesce(modelType: "gemma4_text", environment: full))
        #expect(!Gemma4IdleWake.longBackoff(modelType: "qwen4_moe_text", environment: full))
        #expect(!Gemma4IdleWake.coalesce(modelType: "qwen4_moe_text", environment: full))
    }

    @Test func wrapperAndTextForwardCapabilitiesAndIdleWake() throws {
        let text = try gemma4Text()
        let wrapper = try gemma4Wrapper()
        let inner = wrapper.textModel

        let cases:
            [(
                parallel: Bool, idle: Bool, long: Bool, coalesce: Bool,
                expectedLong: Bool, expectedCoalesce: Bool
            )] = [
                (false, false, false, false, false, false),
                (true, false, true, true, false, false),
                (false, true, false, false, false, false),
                (false, true, true, false, true, false),
                (false, true, false, true, false, true),
                (true, true, true, true, true, true),
            ]
        for item in cases {
            withOverrides(
                parallelArgMax: item.parallel, idleWake: item.idle,
                longBackoff: item.long, coalesce: item.coalesce
            ) {
                var expected = CBv2ModelCapabilities.attentionOnly
                expected.parallelArgMaxSampling = item.parallel
                #expect(text.cbv2Capabilities == expected)
                #expect(inner.cbv2Capabilities == expected)
                #expect(wrapper.cbv2Capabilities == expected)
                #expect(wrapper.cbv2Capabilities == inner.cbv2Capabilities)
                let textAdapter = CBv2SteppableLanguageModelAdapter(text)
                let wrapperAdapter = CBv2SteppableLanguageModelAdapter(wrapper)
                #expect(textAdapter.cbv2Capabilities == expected)
                #expect(wrapperAdapter.cbv2Capabilities == expected)

                #expect(text.cbv2WakesIdleEngine == item.idle)
                #expect(inner.cbv2WakesIdleEngine == item.idle)
                #expect(wrapper.cbv2WakesIdleEngine == item.idle)
                #expect(textAdapter.cbv2WakesIdleEngine == item.idle)
                #expect(wrapperAdapter.cbv2WakesIdleEngine == item.idle)
                #expect(wrapper.cbv2WakesIdleEngine == inner.cbv2WakesIdleEngine)

                #expect(text.cbv2IdleWakeLongBackoff == item.expectedLong)
                #expect(inner.cbv2IdleWakeLongBackoff == item.expectedLong)
                #expect(wrapper.cbv2IdleWakeLongBackoff == item.expectedLong)
                #expect(textAdapter.cbv2IdleWakeLongBackoff == item.expectedLong)
                #expect(wrapperAdapter.cbv2IdleWakeLongBackoff == item.expectedLong)
                #expect(wrapper.cbv2IdleWakeLongBackoff == inner.cbv2IdleWakeLongBackoff)

                #expect(text.cbv2IdleWakeCoalesce == item.expectedCoalesce)
                #expect(inner.cbv2IdleWakeCoalesce == item.expectedCoalesce)
                #expect(wrapper.cbv2IdleWakeCoalesce == item.expectedCoalesce)
                #expect(textAdapter.cbv2IdleWakeCoalesce == item.expectedCoalesce)
                #expect(wrapperAdapter.cbv2IdleWakeCoalesce == item.expectedCoalesce)
                #expect(wrapper.cbv2IdleWakeCoalesce == inner.cbv2IdleWakeCoalesce)
            }
        }

        let shapes: [(shape: [Int], active: Bool)] = [
            ([1, 1], false), ([2, 1], true), ([8, 1], true), ([9, 1], false),
            ([4, 2], false), ([4], false), ([2, 1, 1], false),
        ]
        withOverrides(batchDecodeFrame: true) {
            for item in shapes {
                let textOutcome = exerciseFrame(text, shape: item.shape)
                let wrapperOutcome = exerciseFrame(wrapper, shape: item.shape)
                #expect(textOutcome.active == item.active, "text \(item.shape)")
                #expect(wrapperOutcome.active == item.active, "wrapper \(item.shape)")
                #expect(textOutcome.result == 7)
                #expect(wrapperOutcome.result == 7)
                #expect(!Gemma4BatchDecodeProjection.active)
            }
        }
        withOverrides(batchDecodeFrame: false) {
            let textOutcome = exerciseFrame(text, shape: [4, 1])
            let wrapperOutcome = exerciseFrame(wrapper, shape: [4, 1])
            #expect(!textOutcome.active)
            #expect(!wrapperOutcome.active)
            #expect(textOutcome.result == 7)
            #expect(wrapperOutcome.result == 7)
            #expect(!Gemma4BatchDecodeProjection.active)
        }

        struct FrameFailure: Error {}
        withOverrides(batchDecodeFrame: true) {
            do {
                let _: Int = try wrapper.cbv2BatchDecodeFrame(
                    tokens: MLXArray.zeros([4, 1], dtype: .int32)
                ) { () -> Int in
                    throw FrameFailure()
                }
                Issue.record("wrapper frame swallowed the body error")
            } catch is FrameFailure {
            } catch {
                Issue.record("wrapper frame threw unexpected error: \(error)")
            }
            #expect(!Gemma4BatchDecodeProjection.active)
            do {
                let _: Int = try text.cbv2BatchDecodeFrame(
                    tokens: MLXArray.zeros([4, 1], dtype: .int32)
                ) { () -> Int in
                    throw FrameFailure()
                }
                Issue.record("text frame swallowed the body error")
            } catch is FrameFailure {
            } catch {
                Issue.record("text frame threw unexpected error: \(error)")
            }
            #expect(!Gemma4BatchDecodeProjection.active)
        }
    }

    @Test func taskLocalOverridesResetToProcessDefaults() {
        let baseBatch = Gemma4BatchDecodeFrame.enabled
        let baseArgMax = Gemma4ParallelArgMax.enabled
        let baseRowWidths = Gemma4MTPRowWidths.enabled
        let baseHotpath = CBv2StepHotpath.enabled
        let baseColumnsAsRows = Gemma4MTPColumnsAsRows.enabled
        let baseScratchReuse = PagedKVScratchOptIn.enabled
        let baseIdle = Gemma4IdleWake.enabled
        let baseLong = Gemma4IdleWake.longBackoffEnabled
        let baseCoalesce = Gemma4IdleWake.coalesceEnabled
        let environment = ProcessInfo.processInfo.environment
        let envLong = Gemma4IdleWake.isOn(environment[Gemma4IdleWake.longBackoffKey])
        let envCoalesce = Gemma4IdleWake.isOn(environment[Gemma4IdleWake.coalesceKey])

        #expect(baseBatch == Gemma4BatchDecodeFrame.enabledInProcess)
        #expect(baseArgMax == Gemma4ParallelArgMax.enabledInProcess)
        #expect(baseRowWidths == Gemma4MTPRowWidths.enabledInProcess)
        #expect(baseHotpath == CBv2StepHotpath.enabledInProcess)
        #expect(baseColumnsAsRows == Gemma4MTPColumnsAsRows.enabledInProcess)
        #expect(baseScratchReuse == PagedKVScratchOptIn.enabledInProcess)
        #expect(baseIdle == Gemma4IdleWake.applies(modelType: "gemma4_text"))
        #expect(baseLong == (baseIdle && envLong))
        #expect(baseCoalesce == (baseIdle && envCoalesce))

        Gemma4BatchDecodeFrame.$overrideForTesting.withValue(true) {
            #expect(Gemma4BatchDecodeFrame.enabled)
            Gemma4BatchDecodeFrame.$overrideForTesting.withValue(false) {
                #expect(!Gemma4BatchDecodeFrame.enabled)
            }
            #expect(Gemma4BatchDecodeFrame.enabled)
            Gemma4BatchDecodeFrame.$overrideForTesting.withValue(nil) {
                #expect(Gemma4BatchDecodeFrame.enabled == baseBatch)
            }
            #expect(Gemma4BatchDecodeFrame.enabled)
        }
        #expect(Gemma4BatchDecodeFrame.enabled == baseBatch)

        Gemma4ParallelArgMax.$overrideForTesting.withValue(true) {
            #expect(Gemma4ParallelArgMax.enabled)
            Gemma4ParallelArgMax.$overrideForTesting.withValue(false) {
                #expect(!Gemma4ParallelArgMax.enabled)
            }
            #expect(Gemma4ParallelArgMax.enabled)
        }
        #expect(Gemma4ParallelArgMax.enabled == baseArgMax)

        Gemma4MTPRowWidths.$overrideForTesting.withValue(true) {
            #expect(Gemma4MTPRowWidths.enabled)
            Gemma4MTPRowWidths.$overrideForTesting.withValue(false) {
                #expect(!Gemma4MTPRowWidths.enabled)
            }
            #expect(Gemma4MTPRowWidths.enabled)
        }
        #expect(Gemma4MTPRowWidths.enabled == baseRowWidths)

        CBv2StepHotpath.$overrideForTesting.withValue(true) {
            #expect(CBv2StepHotpath.enabled)
            CBv2StepHotpath.$overrideForTesting.withValue(false) {
                #expect(!CBv2StepHotpath.enabled)
            }
            #expect(CBv2StepHotpath.enabled)
        }
        #expect(CBv2StepHotpath.enabled == baseHotpath)

        Gemma4MTPColumnsAsRows.$overrideForTesting.withValue(true) {
            #expect(Gemma4MTPColumnsAsRows.enabled)
            Gemma4MTPColumnsAsRows.$overrideForTesting.withValue(false) {
                #expect(!Gemma4MTPColumnsAsRows.enabled)
            }
            #expect(Gemma4MTPColumnsAsRows.enabled)
            Gemma4MTPColumnsAsRows.$overrideForTesting.withValue(nil) {
                #expect(Gemma4MTPColumnsAsRows.enabled == baseColumnsAsRows)
            }
            #expect(Gemma4MTPColumnsAsRows.enabled)
        }
        #expect(Gemma4MTPColumnsAsRows.enabled == baseColumnsAsRows)

        PagedKVScratchOptIn.$overrideForTesting.withValue(true) {
            #expect(PagedKVScratchOptIn.enabled)
            PagedKVScratchOptIn.$overrideForTesting.withValue(false) {
                #expect(!PagedKVScratchOptIn.enabled)
            }
            #expect(PagedKVScratchOptIn.enabled)
            PagedKVScratchOptIn.$overrideForTesting.withValue(nil) {
                #expect(PagedKVScratchOptIn.enabled == baseScratchReuse)
            }
            #expect(PagedKVScratchOptIn.enabled)
        }
        #expect(PagedKVScratchOptIn.enabled == baseScratchReuse)

        Gemma4IdleWake.$overrideForTesting.withValue(false) {
            Gemma4IdleWake.$longBackoffOverrideForTesting.withValue(true) {
                Gemma4IdleWake.$coalesceOverrideForTesting.withValue(true) {
                    #expect(!Gemma4IdleWake.enabled)
                    #expect(!Gemma4IdleWake.longBackoffEnabled)
                    #expect(!Gemma4IdleWake.coalesceEnabled)
                }
            }
        }
        #expect(Gemma4IdleWake.enabled == baseIdle)
        #expect(Gemma4IdleWake.longBackoffEnabled == baseLong)
        #expect(Gemma4IdleWake.coalesceEnabled == baseCoalesce)

        Gemma4IdleWake.$overrideForTesting.withValue(true) {
            #expect(Gemma4IdleWake.enabled)
            #expect(Gemma4IdleWake.longBackoffEnabled == envLong)
            #expect(Gemma4IdleWake.coalesceEnabled == envCoalesce)
            Gemma4IdleWake.$overrideForTesting.withValue(nil) {
                #expect(Gemma4IdleWake.enabled == baseIdle)
            }
            #expect(Gemma4IdleWake.enabled)
            Gemma4IdleWake.$longBackoffOverrideForTesting.withValue(true) {
                #expect(Gemma4IdleWake.longBackoffEnabled)
                Gemma4IdleWake.$longBackoffOverrideForTesting.withValue(nil) {
                    #expect(Gemma4IdleWake.longBackoffEnabled == envLong)
                }
                #expect(Gemma4IdleWake.longBackoffEnabled)
            }
            #expect(Gemma4IdleWake.longBackoffEnabled == envLong)
            Gemma4IdleWake.$coalesceOverrideForTesting.withValue(true) {
                #expect(Gemma4IdleWake.coalesceEnabled)
                Gemma4IdleWake.$coalesceOverrideForTesting.withValue(nil) {
                    #expect(Gemma4IdleWake.coalesceEnabled == envCoalesce)
                }
                #expect(Gemma4IdleWake.coalesceEnabled)
            }
            #expect(Gemma4IdleWake.coalesceEnabled == envCoalesce)
        }
        #expect(Gemma4IdleWake.enabled == baseIdle)
        #expect(Gemma4IdleWake.longBackoffEnabled == baseLong)
        #expect(Gemma4IdleWake.coalesceEnabled == baseCoalesce)

        withOverrides(
            batchDecodeFrame: true, parallelArgMax: true, idleWake: true,
            longBackoff: true, coalesce: true, mtpRowWidths: true, hotpath: true
        ) {
            #expect(Gemma4BatchDecodeFrame.enabled)
            #expect(Gemma4ParallelArgMax.enabled)
            #expect(Gemma4MTPRowWidths.enabled)
            #expect(CBv2StepHotpath.enabled)
            #expect(Gemma4IdleWake.enabled)
            #expect(Gemma4IdleWake.longBackoffEnabled)
            #expect(Gemma4IdleWake.coalesceEnabled)
        }
        #expect(Gemma4BatchDecodeFrame.enabled == baseBatch)
        #expect(Gemma4ParallelArgMax.enabled == baseArgMax)
        #expect(Gemma4MTPRowWidths.enabled == baseRowWidths)
        #expect(CBv2StepHotpath.enabled == baseHotpath)
        #expect(Gemma4IdleWake.enabled == baseIdle)
        #expect(Gemma4IdleWake.longBackoffEnabled == baseLong)
        #expect(Gemma4IdleWake.coalesceEnabled == baseCoalesce)
    }

    @Test func mtpDrafterInitializerRowWidthsPrecedence() throws {
        let target = try mtpTarget()
        let rowWidthCases: [(initializer: Bool?, override: Bool?)] = [
            (false, nil),
            (true, nil),
            (nil, nil),
            (nil, true),
            (false, true),
            (true, false),
        ]
        for item in rowWidthCases {
            let drafter = try mtpDrafter()
            try Gemma4MTPRowWidths.$overrideForTesting.withValue(item.override) {
                let expected = item.initializer ?? item.override ?? Gemma4MTPRowWidths.enabled
                let bound = try Gemma4CBv2MTPDrafter(
                    drafter: drafter, target: target,
                    commitsAcceptedPrefixPerRow: item.initializer)
                #expect(
                    bound.commitsAcceptedPrefixPerRow == expected,
                    "init=\(String(describing: item.initializer)) override=\(String(describing: item.override))"
                )
                #expect(bound.mtpTargetIdentity == ObjectIdentifier(target))
                #expect(bound.supportsTargetPrefixAcceptance)
                #expect(bound.supportsEarlyDraftSubmission)
            }
        }
        for override in [false, true] {
            let drafter = try mtpDrafter()
            try Gemma4MTPRowWidths.$overrideForTesting.withValue(override) {
                let bound = try Gemma4CBv2MTPDrafter(drafter: drafter, target: target)
                #expect(bound.commitsAcceptedPrefixPerRow == override)
                #expect(bound.mtpTargetIdentity == ObjectIdentifier(target))
            }
        }
    }

    @Test func stepHotpathCachedPoolMetadataMatchesParent() throws {
        let full = CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 2, queryHeads: 8)
        let slidingShort = CBv2LayerKind(
            attention: .slidingWindow(16), headDim: 64, kvHeads: 2, queryHeads: 8)
        let slidingLong = CBv2LayerKind(
            attention: .slidingWindow(256), headDim: 64, kvHeads: 2, queryHeads: 8)
        var shared = full
        shared.sharesKVWithLayer = 0
        let kinds = [full, slidingShort, slidingLong, shared]
        let quantized = PagedKVQuantizationConfig(
            keyBits: 8, valueBits: 4, groupSize: 64, rotationBlockSize: 64,
            recentTokenCount: 128)
        let configs: [(name: String, config: PagedKVPoolConfig, quantized: Bool)] = [
            (
                "native",
                PagedKVPoolConfig(
                    capacityBytes: 16 << 20, dtype: .float32, maxPrefillChunk: 64,
                    nominalMaxSequenceLength: 512),
                false
            ),
            (
                "mixed",
                PagedKVPoolConfig(
                    capacityBytes: 16 << 20, dtype: .float32, maxPrefillChunk: 64,
                    nominalMaxSequenceLength: 512, segmentSizeBytes: 4 << 20,
                    quantization: quantized),
                true
            ),
        ]
        for item in configs {
            let parentSorted: [PagedKVGroupKey] = try withHotpath(false) {
                let pool = try PagedKVPool(layerKinds: kinds, config: item.config)
                #expect(pool.orderedGroupKeys.isEmpty, "\(item.name)")
                #expect(pool.orderedGroups.isEmpty, "\(item.name)")
                #expect(!pool.poolHasQuantizedStorage, "\(item.name)")
                return pool.groups.keys.sorted { $0.sortKey < $1.sortKey }
            }
            let expectedQuantized = parentSorted.contains { $0.quantization != nil }
            #expect(expectedQuantized == item.quantized, "\(item.name)")
            for enabled in [false, true] {
                try withHotpath(enabled) {
                    let pool = try PagedKVPool(layerKinds: kinds, config: item.config)
                    #expect(pool.groupKeys == parentSorted, "\(item.name) enabled=\(enabled)")
                    if enabled {
                        #expect(pool.orderedGroupKeys == parentSorted, "\(item.name)")
                        #expect(pool.orderedGroups.map(\.key) == parentSorted, "\(item.name)")
                        #expect(pool.poolHasQuantizedStorage == expectedQuantized, "\(item.name)")
                    } else {
                        #expect(pool.orderedGroupKeys.isEmpty, "\(item.name)")
                        #expect(pool.orderedGroups.isEmpty, "\(item.name)")
                        #expect(!pool.poolHasQuantizedStorage, "\(item.name)")
                    }
                    let backend = try PagedKVBackend(layerKinds: kinds, config: item.config)
                    #expect(
                        backend.usesQuantizedStorage == expectedQuantized,
                        "\(item.name) enabled=\(enabled)")
                    let boundary = CBv2PagedWriteBoundary(pool: pool)
                    boundary.discardFailedGraphAfterSynchronization()
                }
            }
        }
    }

    @Test func stepHotpathScalarDimsCacheAndArgMaxFallback() throws {
        let cache = CBv2ScalarDimsCache()
        let first = cache.array(262_144)
        let again = cache.array(262_144)
        #expect(first === again)
        #expect(first.asArray(Int32.self) == [262_144])
        let other = cache.array(8)
        #expect(other.asArray(Int32.self) == [8])
        #expect(first !== other)
        for value in 0 ..< 40 {
            let expected = Int32(1_000 + value)
            #expect(cache.array(expected).asArray(Int32.self) == [expected])
        }
        #expect(cache.array(262_144).asArray(Int32.self) == [262_144])
        #expect(CBv2StepHotpath.scalarDims.array(9_001).asArray(Int32.self) == [9_001])

        let logits = MLXArray.zeros([2, 16], dtype: .float32)
        Device.withDefaultDevice(.cpu) {
            for enabled in [false, true] {
                withHotpath(enabled) {
                    if CBv2ParallelArgMax.pick(logits) != nil {
                        Issue.record("CPU argmax fallback did not return nil")
                    }
                }
            }
        }
    }

    @Test func batchDecodeFrameShapeGatingAndCPUTokenParity() throws {
        let model = try gemma4Text()
        let wrapper = try gemma4Wrapper()
        let shapeCases: [(shape: [Int], active: Bool)] = [
            ([1, 1], false), ([2, 1], true), ([3, 1], true), ([5, 1], true),
            ([8, 1], true), ([9, 1], false), ([4, 2], false), ([2, 2], false),
            ([1, 8], false), ([4], false), ([4, 1, 1], false), ([2, 1, 1], false),
        ]
        withOverrides(batchDecodeFrame: true) {
            for item in shapeCases {
                let textOutcome = exerciseFrame(model, shape: item.shape)
                let wrapperOutcome = exerciseFrame(wrapper, shape: item.shape)
                #expect(textOutcome.active == item.active, "text \(item.shape)")
                #expect(wrapperOutcome.active == item.active, "wrapper \(item.shape)")
                #expect(textOutcome.result == 7)
                #expect(wrapperOutcome.result == 7)
                #expect(!Gemma4BatchDecodeProjection.active)
            }
            for item in shapeCases {
                var active = false
                let result: Int = Gemma4BatchDecodeScope.withDecodeFrame(
                    tokens: MLXArray.zeros(item.shape, dtype: .int32), enabled: true
                ) {
                    active = Gemma4BatchDecodeProjection.active
                    return 3
                }
                #expect(result == 3)
                #expect(active == item.active, "scope \(item.shape)")
                #expect(!Gemma4BatchDecodeProjection.active)
            }
            let disabled = Gemma4BatchDecodeScope.withDecodeFrame(
                tokens: MLXArray.zeros([4, 1], dtype: .int32), enabled: false
            ) {
                Gemma4BatchDecodeProjection.active
            }
            #expect(!disabled)
            #expect(!Gemma4BatchDecodeProjection.active)
        }

        Device.withDefaultDevice(.cpu) {
            func tokens(rows: Int, width: Int = 1) -> MLXArray {
                let values = (0 ..< (rows * width)).map { Int32(($0 * 11 + 5) % 64) }
                return MLXArray(values).reshaped(rows, width)
            }
            for batch in [2, 8] {
                let input = tokens(rows: batch)
                let parentTokens = argMax(model(input, cache: nil), axis: -1)
                    .asArray(Int32.self)
                withOverrides(batchDecodeFrame: false) {
                    var active: Bool?
                    let logits = model.cbv2BatchDecodeFrame(tokens: input) {
                        active = Gemma4BatchDecodeProjection.active
                        return model(input, cache: nil)
                    }
                    #expect(active == false, "B=\(batch)")
                    #expect(
                        argMax(logits, axis: -1).asArray(Int32.self) == parentTokens,
                        "off B=\(batch)")
                    #expect(!Gemma4BatchDecodeProjection.active)
                }
                withOverrides(batchDecodeFrame: true) {
                    var active: Bool?
                    let logits = model.cbv2BatchDecodeFrame(tokens: input) {
                        active = Gemma4BatchDecodeProjection.active
                        return model(input, cache: nil)
                    }
                    #expect(active == true, "B=\(batch)")
                    #expect(
                        argMax(logits, axis: -1).asArray(Int32.self) == parentTokens,
                        "on B=\(batch)")
                    #expect(!Gemma4BatchDecodeProjection.active)
                }
            }
            let nine = tokens(rows: 9)
            let parentNine = argMax(model(nine, cache: nil), axis: -1).asArray(Int32.self)
            withOverrides(batchDecodeFrame: true) {
                var active: Bool?
                let logits = model.cbv2BatchDecodeFrame(tokens: nine) {
                    active = Gemma4BatchDecodeProjection.active
                    return model(nine, cache: nil)
                }
                #expect(active == false, "B=9")
                #expect(argMax(logits, axis: -1).asArray(Int32.self) == parentNine)
                #expect(!Gemma4BatchDecodeProjection.active)
            }
        }
    }
}
