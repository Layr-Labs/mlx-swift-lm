// Copyright © 2026 Eigen Labs Inc.

import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    /// The legacy tool-call path next to Unicode edges (QWEN4-TESTAUDIT audit
    /// S7): `ToolCallPolicy(returnsFailedCallsAsText: false)` (e.g.
    /// MLXFoundationModels' `AllowedToolOutputRouter`) routes text through
    /// `TextToolCallRecoveryScanner` and `ToolCallFrameScanner`, which found
    /// frame starts and closes by `Character`. A prepend mark before a frame
    /// leaked its wrapper into the answer; a combining mark after its close
    /// lost the text after it (on `.xmlFunction` and `.json` the call too); a
    /// `.gemma4` frame after a prepend mark was lost. With `ToolParserFixes`
    /// signals and closes are found literally and partial markers are held by
    /// scalar.
    @Suite
    struct LegacyRecoveryUnicodeEdgeTests {
        enum Format: String, CaseIterable, Sendable, CustomTestStringConvertible {
            case qwen35, xmlFunction, json, gemma4

            var testDescription: String { rawValue }

            var toolFormat: ToolCallFormat {
                switch self {
                case .qwen35: .qwen35
                case .xmlFunction: .xmlFunction
                case .json: .json
                case .gemma4: .gemma4
                }
            }

            func frame(a: String, b: String) -> String {
                switch self {
                case .qwen35, .xmlFunction:
                    "<tool_call>\n<function=f>\n<parameter=a>\n\(a)\n</parameter>\n<parameter=b>\n\(b)\n</parameter>\n"
                        + "</function>\n</tool_call>"
                case .json:
                    "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": \"\(a)\", \"b\": \"\(b)\"}}\n</tool_call>"
                case .gemma4:
                    "<|tool_call>call:f{a:<|\"|>\(a)<|\"|>,b:<|\"|>\(b)<|\"|>}<tool_call|>"
                }
            }

            var startTag: String { self == .gemma4 ? "<|tool_call>" : "<tool_call>" }
        }

        static let tools: [[String: any Sendable]] = [
            [
                "type": "function",
                "function": [
                    "name": "f",
                    "parameters": [
                        "type": "object",
                        "properties": [
                            "a": ["type": "string"] as [String: any Sendable],
                            "b": ["type": "string"] as [String: any Sendable],
                        ] as [String: any Sendable],
                    ] as [String: any Sendable],
                ] as [String: any Sendable],
            ]
        ]

        static func run(_ format: Format, _ chunks: [String]) -> (
            arguments: [[String: String]], text: String
        ) {
            let processor = ToolCallProcessor(
                format: format.toolFormat, tools: tools,
                toolCallPolicy: ToolCallPolicy(returnsFailedCallsAsText: false))
            var text = ""
            for chunk in chunks { text += processor.processChunk(chunk) ?? "" }
            text += processor.processEOS(returnBufferedText: true) ?? ""
            let arguments = processor.toolCalls.map { call in
                call.function.arguments.compactMapValues { value -> String? in
                    if case .string(let string) = value { return string }
                    return nil
                }
            }
            return (arguments, text)
        }

        static func problems(
            _ format: Format, a: String, b: String, before: String, after: String,
            _ rng: inout UnicodeEdgeFuzz.RNG
        ) -> [String] {
            let text = before + format.frame(a: a, b: b) + after
            var problems: [String] = []
            for anchor in [format.startTag, format == .gemma4 ? "<tool_call|>" : "</tool_call>"] {
                guard let marker = UnicodeEdgeFuzz.lastRange(of: anchor, in: text) else { continue }
                for chunking in UnicodeEdgeFuzz.chunkings(text, marker: marker, &rng) {
                    let result = run(format, chunking.chunks)
                    guard result.arguments != [["a": a, "b": b]] || result.text != before + after
                    else { continue }
                    problems.append(
                        "\(format) \(anchor) \(chunking.name): \(text.debugDescription) -> \(result.arguments) "
                            + "text \(result.text.debugDescription)")
                }
            }
            return problems
        }

        /// Marks around the frame and at value edges: one call and the text
        /// around it, at every chunking around the frame's start and close.
        /// Off, a mark before the frame leaks its wrapper (or loses the call).
        @Test(arguments: Format.allCases)
        func marksAroundTheFrameKeepTheCallAndText(format: Format) {
            let cases: [(a: String, b: String, before: String, after: String)] = [
                ("x", "w", "y\u{0600}", ""), ("x", "w", "", "\u{0301}z"),
                ("x", "w", "y\u{06DD}", "\u{200D}z"),
                ("x\u{0600}", "w", "", ""), ("\u{0301}x", "\u{FE0F}w", "", ""),
                ("x", "w", "y", " z"),
            ]
            var rng = UnicodeEdgeFuzz.RNG(seed: 0x0600_1E6A)
            for c in cases {
                let problems = Self.problems(
                    format, a: c.a, b: c.b, before: c.before, after: c.after, &rng)
                #expect(problems.isEmpty, "\(problems.count) problems, e.g. \(problems.prefix(2))")
            }
            ToolParserFixes.$override.withValue(false) {
                let text = "y\u{0600}" + format.frame(a: "x", b: "w")
                let result = Self.run(format, [text])
                #expect(
                    result.arguments != [["a": "x", "b": "w"]] || result.text != "y\u{0600}",
                    "\(format) off")
            }
        }

        /// Without edge scalars every chunking reads right: the harness is sound.
        @Test(arguments: Format.allCases)
        func plainFramesReadAtEveryChunking(format: Format) {
            #expect(Self.fuzzProblems(format, edges: false).isEmpty)
        }

        /// Seeded fuzz (`UnicodeEdgeFuzz`): marks before and after the frame
        /// and at its values' edges, at every chunking.
        @Test(arguments: Format.allCases)
        func edgesAroundTheFrameKeepTheCallAndText(format: Format) {
            let problems = Self.fuzzProblems(format, edges: true)
            #expect(problems.isEmpty, "\(problems.count) problems, e.g. \(problems.prefix(3))")
        }

        static func fuzzProblems(_ format: Format, edges: Bool) -> [String] {
            let seed = 0x5EED_1E6A &+ UInt64(Format.allCases.firstIndex(of: format)!)
            var rng = UnicodeEdgeFuzz.RNG(seed: edges ? seed : seed ^ 0xC0_17_0001)
            var problems: [String] = []
            for _ in 0 ..< max(1, UnicodeEdgeFuzz.cases / 4) {
                let outer = UnicodeEdgeFuzz.pair(&rng, edges: edges)
                let inner = UnicodeEdgeFuzz.pair(&rng, edges: edges)
                problems += Self.problems(
                    format, a: inner.answer, b: inner.thought, before: outer.thought,
                    after: outer.answer, &rng)
            }
            return problems
        }
    }
}
