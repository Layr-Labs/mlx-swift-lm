// Copyright © 2026 Eigen Labs Inc.

import Foundation
import Testing

@testable import MLXLMServer

extension UnitTests {
    /// The `<think>` parser after a prompt's closed `<think></think>` seed: a
    /// `<think>` the answer writes is answer text, byte for byte. A thought
    /// before any answer text, or after a thought with text, is unchanged.
    @Suite
    struct ThinkTagInAnswerTests {
        /// Content and reasoning for `seed` and then `output`, `width` characters a chunk.
        static func split(
            seed: String, _ output: String, width: Int, format: ReasoningParserFormat = .qwen3
        ) -> (content: String, reasoning: String) {
            var parser = StreamingReasoningParser(format: format)
            var parts = seed.isEmpty ? [] : parser.parse(seed)
            let characters = Array(output)
            for start in stride(from: 0, to: characters.count, by: width) {
                let end = min(characters.count, start + width)
                parts += parser.parse(String(characters[start ..< end]))
            }
            parts += parser.finish()
            return (parts.map(\.content).joined(), parts.compactMap(\.reasoningContent).joined())
        }

        static let widths = [1, 2, 3, 7, 4096]

        @Test(arguments: [ReasoningParserFormat.qwen3, .deepseekR1])
        func answerTextKeepsItsTag(format: ReasoningParserFormat) {
            for output in [
                "Use the <think> tag.",
                "Use the <think> tag, then </think> and <think> again.",
                "</think>Stray close, then <think>.",
            ] {
                for width in Self.widths {
                    let result = Self.split(
                        seed: "<think></think>", output, width: width, format: format)
                    #expect(result.content == output, "\(output) width \(width)")
                    #expect(result.reasoning.isEmpty, "\(output) width \(width)")
                }
            }
        }

        @Test func aThoughtBeforeTheAnswerStillOpens() {
            for lead in ["", "\n\n", " \t\r\n"] {
                let output = lead + "<think>plan</think>Answer <think>more</think>."
                for width in Self.widths {
                    let result = Self.split(seed: "<think></think>", output, width: width)
                    let label = "\(lead.debugDescription) width \(width)"
                    #expect(result.reasoning == "planmore", "\(label)")
                    #expect(result.content == lead + "Answer .", "\(label)")
                }
            }
        }

        @Test func aThoughtWithTextStillReopens() {
            for width in Self.widths {
                let opened = Self.split(
                    seed: "<think>", "plan</think>Answer <think>more</think>.", width: width)
                #expect(opened.reasoning == "planmore", "width \(width)")
                #expect(opened.content == "Answer .", "width \(width)")
            }
        }

        @Test func withoutASeedTheParserIsUnchanged() {
            // Close-only reasoners: undecided text keeps its reading.
            let result = Self.split(seed: "", "Answer <think>x</think> y", width: 4096)
            #expect(result.content == "Answer  y")
            #expect(result.reasoning == "x")
            let closeOnly = Self.split(seed: "", "plan</think>Answer", width: 4096)
            #expect(closeOnly.reasoning == "plan")
            #expect(closeOnly.content == "Answer")
        }
    }
}
