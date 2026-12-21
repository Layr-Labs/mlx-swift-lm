// Copyright © 2026 Eigen Labs Inc.

import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    /// Tool-call formats next to Unicode edges (QWEN4-TESTAUDIT audit S2–S4,
    /// and parked item 1b: `.lfm2`, `.glm4`, `.minimaxM2`, `.atem`; `.kimiK2`
    /// and `.gptOSS` read JSON values and were already right).
    /// A `Character` joins a Prepend scalar (U+0600…) with the `<` after it
    /// and an Extend scalar (combining mark, ZWJ, VS16…) or SpacingMark with
    /// the `>` before it. Gemma's `<|"|>` value markers, the GLM-5 frame
    /// start and Flint's `<arg_value>` were found by `Character`, so a value
    /// ending in a prepend mark swallowed the next argument (Gemma), a value
    /// starting with a combining mark kept its markers (Gemma) or lost the call
    /// (Flint), and a frame after a prepend mark was missed (GLM-5). With
    /// `ToolParserFixes` they are read by Unicode scalar.
    @Suite
    struct ToolFormatUnicodeEdgeTests {
        enum Format: String, CaseIterable, Sendable, CustomTestStringConvertible {
            case gemma, gemma4, glm5, flint, lfm2, glm4, minimaxM2, atem, kimiK2, gptOSS

            var testDescription: String { rawValue }

            var toolFormat: ToolCallFormat {
                switch self {
                case .gemma: .gemma
                case .gemma4: .gemma4
                case .glm5: .glm5
                case .flint: .flint
                case .lfm2: .lfm2
                case .glm4: .glm4
                case .minimaxM2: .minimaxM2
                case .atem: .atem
                case .kimiK2: .kimiK2
                case .gptOSS: .gptOSS
                }
            }

            func frame(a: String, b: String) -> String {
                switch self {
                case .gemma, .gemma4:
                    "<|tool_call>call:f{a:<|\"|>\(a)<|\"|>,b:<|\"|>\(b)<|\"|>}<tool_call|>"
                case .glm5, .flint, .glm4:
                    "<tool_call>f<arg_key>a</arg_key><arg_value>\(a)</arg_value><arg_key>b</arg_key>"
                        + "<arg_value>\(b)</arg_value></tool_call>"
                case .lfm2: "<|tool_call_start|>[f(a=\"\(a)\", b=\"\(b)\")]<|tool_call_end|>"
                case .minimaxM2:
                    "<minimax:tool_call><invoke name=\"f\"><parameter name=\"a\">\(a)</parameter>"
                        + "<parameter name=\"b\">\(b)</parameter></invoke></minimax:tool_call>"
                case .atem:
                    "<atem:function_calls><atem:invoke name=\"f\"><atem:parameter name=\"a\">\(a)</atem:parameter>"
                        + "<atem:parameter name=\"b\">\(b)</atem:parameter></atem:invoke></atem:function_calls>"
                case .kimiK2:
                    "<|tool_calls_section_begin|>functions.f:0<|tool_call_argument_begin|>"
                        + "{\"a\": \"\(a)\", \"b\": \"\(b)\"}<|tool_calls_section_end|>"
                case .gptOSS:
                    "<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": \"\(a)\", \"b\": \"\(b)\"}}</tool_call>"
                }
            }

            /// The close of the last value, which a value's trailing mark touches.
            var valueClose: String {
                switch self {
                case .gemma, .gemma4: "<|\"|>"
                case .glm5, .flint, .glm4: "</arg_value>"
                case .lfm2: "\")]"
                case .minimaxM2: "</parameter>"
                case .atem: "</atem:parameter>"
                case .kimiK2: "\"}"
                case .gptOSS: "\"}}"
                }
            }

            /// GLM-5 keeps everything after its first frame for its calls, so
            /// text after a frame fails the batch by design (marks or not).
            var allowsTextAfter: Bool { self != .glm5 }

            /// The one case that reproduced on this format, as (a, b, before, after).
            var repro: (a: String, b: String, before: String, after: String) {
                switch self {
                case .gemma: ("x\u{0600}", "w", "", "")
                case .gemma4: ("\u{0301}x", "w", "", "")
                case .glm5, .kimiK2, .gptOSS: ("x", "w", "y\u{0600}", "")
                case .flint, .minimaxM2: ("\u{0301}x", "w", "", "")
                case .lfm2, .glm4, .atem: ("x\u{0600}", "w", "", "")
                }
            }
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

        /// The calls (name and decoded arguments), visible text and failed
        /// calls of `chunks`.
        static func run(_ format: Format, _ chunks: [String], streamed: Bool)
            -> (calls: [String], arguments: [[String: String]], text: String, failures: Int)
        {
            let processor = ToolCallProcessor(
                format: format.toolFormat, tools: tools,
                streaming: streamed ? ToolCallStreamingOptions(exposesName: { _ in true }) : nil)
            var calls: [ToolCall] = []
            var text = ""
            var failures = 0
            if streamed {
                var segments: [ToolCallStreamSegment] = []
                for chunk in chunks { segments += processor.processChunkSegments(chunk) }
                segments += processor.processEOSSegments()
                for segment in segments {
                    switch segment {
                    case .text(let piece): text += piece
                    case .callCompleted(let call, _), .call(let call): calls.append(call)
                    case .callFailed: failures += 1
                    default: break
                    }
                }
            } else {
                for chunk in chunks { text += processor.processChunk(chunk) ?? "" }
                text += processor.processEOS(returnBufferedText: true) ?? ""
                calls = processor.toolCalls
            }
            let arguments = calls.map { call in
                call.function.arguments.compactMapValues { value -> String? in
                    if case .string(let string) = value { return string }
                    return nil
                }
            }
            return (calls.map(\.function.name), arguments, text, failures)
        }

        /// What went wrong reading `before + frame(a, b) + after` at every
        /// chunking, complete and streamed (where the format streams); empty
        /// when every reading is the one call and the text around it.
        static func problems(
            _ format: Format, a: String, b: String, before: String, after: String,
            _ rng: inout UnicodeEdgeFuzz.RNG
        ) -> [String] {
            let text = before + format.frame(a: a, b: b) + after
            // Chunked around the last value's close, which its trailing mark touches.
            let marker = UnicodeEdgeFuzz.lastRange(of: format.valueClose, in: text) ?? 0 ..< 1
            var problems: [String] = []
            for chunking in UnicodeEdgeFuzz.chunkings(text, marker: marker, &rng) {
                for streamed in [false, true]
                where !streamed || ToolCallStreamingOptions.supports(format.toolFormat) {
                    let result = run(format, chunking.chunks, streamed: streamed)
                    guard
                        result.calls != ["f"] || result.arguments != [["a": a, "b": b]]
                            || result.text != before + after || result.failures != 0
                    else { continue }
                    problems.append(
                        "\(format) \(streamed ? "streamed" : "complete") \(chunking.name): \(text.debugDescription) -> "
                            + "\(result.calls) \(result.arguments) text \(result.text.debugDescription)"
                    )
                }
            }
            return problems
        }

        /// Marks at the edges of values and around the frame: the call and
        /// the text around it, at every chunking. Off, each format's repro
        /// reads wrong again.
        @Test(arguments: Format.allCases)
        func marksNextToMarkersKeepTheCall(format: Format) {
            var cases: [(a: String, b: String, before: String, after: String)] = [
                ("x\u{0600}", "w", "", ""), ("\u{0301}x", "w", "", ""),
                ("\u{200D}x", "\u{FE0F}w", "", ""),
                ("x\u{06DD}", "\u{1F3FB}w", "", ""), ("x", "w", "y\u{0600}", ""),
                ("x\u{110BD}", "w\u{0600}", "y", ""),
            ]
            if format.allowsTextAfter { cases.append(("x", "w", "", "\u{0301}z")) }
            var rng = UnicodeEdgeFuzz.RNG(seed: 0x0600_0301)
            withKnownIssue(
                "LFM2 loses calls when Unicode marks touch argument quotes; 0.11.1", isIntermittent: false
            ) {
                for c in cases {
                    let problems = Self.problems(
                        format, a: c.a, b: c.b, before: c.before, after: c.after, &rng)
                    #expect(problems.isEmpty, "\(problems.count) problems, e.g. \(problems.prefix(2))")
                }
            } when: { format == .lfm2 }
            let repro = format.repro
            ToolParserFixes.$override.withValue(false) {
                let text = repro.before + format.frame(a: repro.a, b: repro.b) + repro.after
                let result = Self.run(format, [text], streamed: false)
                #expect(
                    result.arguments != [["a": repro.a, "b": repro.b]]
                        || result.text != repro.before + repro.after,
                    "\(format) off: \(text.debugDescription)")
            }
        }

        /// Gemma's compatibility path (unconstrained output the strict reader
        /// refuses: here a bare value holding a comma) reads a marked value
        /// whose edge holds a mark, at every chunking (parked item 4). Off, the
        /// value kept its `<|"|>` markers. (`.gemma4`'s escape-marker dialect
        /// has no such path: it splits a bare value at its comma.)
        @Test(arguments: [Format.gemma])
        func gemmaCompatibilityPathReadsMarkedValues(format: Format) {
            var rng = UnicodeEdgeFuzz.RNG(seed: 0x0600_C0A7)
            for value in ["x\u{0600}", "\u{0301}x", "\u{FE0F}x\u{06DD}", "x"] {
                let text = "<|tool_call>call:f{b:Boston, MA,a:<|\"|>\(value)<|\"|>}<tool_call|>"
                let marker = UnicodeEdgeFuzz.lastRange(of: "<|\"|>", in: text) ?? 0 ..< 1
                for chunking in UnicodeEdgeFuzz.chunkings(text, marker: marker, &rng) {
                    let result = Self.run(format, chunking.chunks, streamed: false)
                    #expect(
                        result.calls == ["f"]
                            && result.arguments == [["a": value, "b": "Boston, MA"]]
                            && result.text.isEmpty,
                        "\(format) \(chunking.name): \(text.debugDescription) -> \(result.arguments) \(result.text.debugDescription)"
                    )
                }
            }
            ToolParserFixes.$override.withValue(false) {
                let text = "<|tool_call>call:f{b:Boston, MA,a:<|\"|>x\u{0600}<|\"|>}<tool_call|>"
                #expect(
                    Self.run(format, [text], streamed: false).arguments != [
                        ["a": "x\u{0600}", "b": "Boston, MA"]
                    ])
            }
        }

        /// Without edge scalars every reading is right: the harness is sound.
        @Test(arguments: Format.allCases)
        func plainValuesReadAtEveryChunking(format: Format) {
            #expect(Self.fuzzProblems(format, edges: false).isEmpty)
        }

        /// Seeded fuzz (`UnicodeEdgeFuzz`): values that end in a Prepend
        /// scalar or start with an Extend scalar or SpacingMark, with marks
        /// before and after the frame, at every chunking.
        @Test(arguments: Format.allCases)
        func edgesNextToMarkersKeepTheCall(format: Format) {
            let problems = Self.fuzzProblems(format, edges: true)
            withKnownIssue(
                "LFM2 quote scanning loses calls at Unicode grapheme boundaries; 0.11.1", isIntermittent: false
            ) {
                #expect(problems.isEmpty, "\(problems.count) problems, e.g. \(problems.prefix(3))")
            } when: { format == .lfm2 }
        }

        static func fuzzProblems(_ format: Format, edges: Bool) -> [String] {
            let seed = 0x5EED_0301 &+ UInt64(Format.allCases.firstIndex(of: format)!)
            var rng = UnicodeEdgeFuzz.RNG(seed: edges ? seed : seed ^ 0xC0_17_0001)
            var problems: [String] = []
            for _ in 0 ..< max(1, UnicodeEdgeFuzz.cases / 4) {
                // A value may end in a Prepend scalar (before its close) and
                // start with an Extend scalar (after its open).
                let first = UnicodeEdgeFuzz.pair(&rng, edges: edges)
                let second = UnicodeEdgeFuzz.pair(&rng, edges: edges)
                let a = first.answer + (second.thought.unicodeScalars.last.map { String($0) } ?? "")
                let b = second.answer + first.thought
                let before =
                    edges && rng.coin()
                    ? "y"
                        + UnicodeEdgeFuzz.text([
                            UnicodeEdgeFuzz.prependMarks[
                                rng.below(UnicodeEdgeFuzz.prependMarks.count)]
                        ])
                    : "y "
                let after =
                    !format.allowsTextAfter
                    ? ""
                    : edges && rng.coin()
                        ? UnicodeEdgeFuzz.text([
                            UnicodeEdgeFuzz.extendMarks[
                                rng.below(UnicodeEdgeFuzz.extendMarks.count)]
                        ])
                            + "z"
                        : " z"
                problems += Self.problems(format, a: a, b: b, before: before, after: after, &rng)
            }
            return problems
        }
    }
}
