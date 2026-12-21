// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {
    @Suite("Gemma 4 decode command buffers")
    struct Gemma4DecodeCommandBufferTests {
        private func gemma4() throws -> Gemma4TextModel {
            let json = """
                {
                    "model_type": "gemma4_text",
                    "hidden_size": 32,
                    "num_hidden_layers": 4,
                    "intermediate_size": 64,
                    "num_attention_heads": 2,
                    "head_dim": 8,
                    "global_head_dim": 16,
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
            let model = Gemma4TextModel(
                try JSONDecoder.json5().decode(Gemma4TextConfiguration.self, from: Data(json.utf8)))
            eval(model)
            return model
        }

        @Test func declaresDecodeLimitsOnlyThroughTheSteppableAdapter() throws {
            let adapter = CBv2SteppableLanguageModelAdapter(try gemma4())
            #expect(
                adapter.decodeCommandBufferLimits == Gemma4DecodeCommandBuffers.configuredLimits)
            // MTP rounds of decode and verification rows take the same limits.
            let requested = ProcessInfo.processInfo.environment[
                "DARKBLOOM_GEMMA4_MTP_COMMAND_BUFFERS"]
            #expect(
                adapter.speculativeCommandBufferLimits
                    == (Gemma4DecodeCommandBuffers.speculativeEnabled(requested)
                        ? Gemma4DecodeCommandBuffers.configuredLimits : nil))
            let requestedOperations = ProcessInfo.processInfo.environment[
                Gemma4DecodeCommandBuffers.operationsKey]
            if requestedOperations == nil {
                #expect(Gemma4DecodeCommandBuffers.limits.operations == 100)
                #expect(Gemma4DecodeCommandBuffers.configuredLimits?.operations == 100)
            }
            #expect(Gemma4DecodeCommandBuffers.limits.megabytes == 1 << 20)
        }

        @Test func processLimitsMatchSelectedTrial() {
            let raw = ProcessInfo.processInfo.environment[Gemma4DecodeCommandBuffers.operationsKey]
            let selected = Gemma4DecodeCommandBuffers.operations(raw)
            #expect(Gemma4DecodeCommandBuffers.configuredLimits?.operations == selected)
            #expect(Gemma4DecodeCommandBuffers.trialOperations == 400)
            #expect(Gemma4DecodeCommandBuffers.limits(for: 400).operations == 400)
        }

        @Test func operationsKnob() {
            #expect(Gemma4DecodeCommandBuffers.defaultOperations == 100)
            #expect(Gemma4DecodeCommandBuffers.operations(nil) == 100)
            for (raw, expected) in [("100", 100), ("400", 400), (" 1000 ", 1000), ("1", 1)] {
                #expect(Gemma4DecodeCommandBuffers.operations(raw) == expected, "\(raw)")
            }
            for raw in ["0", "-5"] {
                #expect(Gemma4DecodeCommandBuffers.operations(raw) == nil, "\(raw)")
            }
            for raw in ["", "abc", "4.5"] {
                #expect(Gemma4DecodeCommandBuffers.operations(raw) == 100, "\(raw)")
            }
        }

        /// Larger command buffers keep every logit bit, for decode rows and
        /// MTP verification rows alike.
        @Test func largerBuffersKeepExactBytes() throws {
            let model = try gemma4()
            for (rows, width) in [(1, 1), (4, 1), (1, 3), (3, 2), (2, 8)] {
                let tokens = MLXArray((0 ..< rows * width).map { Int32(($0 * 5) % 64) })
                    .reshaped(rows, width)
                let expected = model(tokens, cache: nil)
                eval(expected)
                for operations in [100, Gemma4DecodeCommandBuffers.trialOperations, 1000] {
                    let limits = GPU.CommandBufferLimits(operations: operations, megabytes: 1 << 20)
                    let actual = GPU.withCommandBufferLimits(limits) {
                        let logits = model(tokens, cache: nil)
                        eval(logits)
                        return logits
                    }
                    #expect(
                        expected.asData(access: .copy).data == actual.asData(access: .copy).data,
                        "\(rows)x\(width) at \(operations)")
                }
            }
        }

        @Test func mtpRoundLimitsSwitch() {
            #expect(Gemma4DecodeCommandBuffers.speculativeEnabled(nil))
            for on in ["1", "true", "YES", "on"] {
                #expect(Gemma4DecodeCommandBuffers.speculativeEnabled(on))
            }
            for off in ["0", "false", "off", ""] {
                #expect(!Gemma4DecodeCommandBuffers.speculativeEnabled(off))
            }
        }

        @Test func verificationRowLimitsKeepExactBytes() throws {
            #expect(EngineLoopV2.speculativeCommandBufferRowTokens == 8)
            let model = try gemma4()
            // MTP verification rows: a few rows of 2 to 8 tokens each.
            for (rows, width) in [(1, 2), (3, 2), (2, 8)] {
                let tokens = MLXArray((0 ..< rows * width).map { Int32(($0 * 7) % 64) })
                    .reshaped(rows, width)
                let expected = model(tokens, cache: nil)
                eval(expected)
                let actual = GPU.withCommandBufferLimits(Gemma4DecodeCommandBuffers.limits) {
                    let logits = model(tokens, cache: nil)
                    eval(logits)
                    return logits
                }
                #expect(expected.asData(access: .copy).data == actual.asData(access: .copy).data)
            }
        }

        @Test func decodeLimitsKeepExactBytes() throws {
            let model = try gemma4()
            let tokens = MLXArray((0 ..< 24).map { Int32($0 % 64) }).reshaped(1, -1)
            let expected = model(tokens, cache: nil)
            eval(expected)
            let actual = GPU.withCommandBufferLimits(Gemma4DecodeCommandBuffers.limits) {
                let logits = model(tokens, cache: nil)
                eval(logits)
                return logits
            }
            #expect(expected.asData(access: .copy).data == actual.asData(access: .copy).data)
        }
    }
}
