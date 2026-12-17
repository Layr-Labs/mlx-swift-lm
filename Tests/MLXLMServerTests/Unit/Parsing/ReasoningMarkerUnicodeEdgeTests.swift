// Copyright © 2026 Eigen Labs Inc.

import Foundation
import Testing

@testable import MLXLMCommon
@testable import MLXLMServer

extension UnitTests {
    /// The reasoning parsers next to Unicode edges (QWEN4-TESTAUDIT audit S1).
    /// A `Character` joins a Prepend scalar (U+0600…) with a marker's `<` and
    /// an Extend scalar (combining mark, ZWJ, VS16…) or SpacingMark with its
    /// `>`. The `Character`-aware marker search missed `</think>`, Gemma 4's
    /// `<channel|>` and Harmony's `<|end|>` / `<|message|>` next to one, when
    /// the mark and the marker came in one chunk (a whole-text parse, a
    /// multi-token step): the answer stayed in the reasoning, and Harmony lost
    /// an answer starting with a combining mark. With `ToolParserFixes` the
    /// markers are found literally and partial markers are held by scalar.
    @Suite
    struct ReasoningMarkerUnicodeEdgeTests {
        enum Format: String, CaseIterable, Sendable, CustomTestStringConvertible {
            /// `<think>…</think>` (`.qwen3`; `.deepseekR1` shares the parser).
            case think
            case gemma4
            case harmony

            var testDescription: String { rawValue }

            var parser: ReasoningParserFormat {
                switch self {
                case .think: .qwen3
                case .gemma4: .gemma4
                case .harmony: .harmony
                }
            }

            /// Generated text holding a thought and then an answer.
            func message(thought: String, answer: String) -> String {
                switch self {
                case .think: "<think>" + thought + "</think>" + answer
                case .gemma4: "<|channel>thought\n" + thought + "<channel|>" + answer
                case .harmony:
                    "<|channel|>analysis<|message|>" + thought
                        + "<|end|><|start|>assistant<|channel|>final<|message|>"
                        + answer
                }
            }

            /// The markers the thought's end and the answer's start touch.
            var markers: [String] {
                switch self {
                case .think: ["</think>"]
                case .gemma4: ["<channel|>"]
                case .harmony: ["<|end|>", "<|message|>"]
                }
            }
        }

        static func streamed(_ format: Format, _ chunks: [String]) -> (
            reasoning: String, content: String
        ) {
            var parser = StreamingReasoningParser(format: format.parser)
            var pieces: [ParsedReasoning] = []
            for chunk in chunks { pieces += parser.parse(chunk) }
            pieces += parser.finish()
            return (pieces.compactMap(\.reasoningContent).joined(), pieces.map(\.content).joined())
        }

        static func complete(_ format: Format, _ text: String) -> (
            reasoning: String, content: String
        ) {
            let parsed = ReasoningParser(format: format.parser).parse(text)
            return (parsed.reasoningContent ?? "", parsed.content)
        }

        /// Every chunking of `text` around each of the format's markers.
        static func chunkings(_ format: Format, _ text: String, _ rng: inout UnicodeEdgeFuzz.RNG)
            -> [(name: String, chunks: [String])]
        {
            format.markers.flatMap { marker -> [(name: String, chunks: [String])] in
                guard let range = UnicodeEdgeFuzz.lastRange(of: marker, in: text) else { return [] }
                return UnicodeEdgeFuzz.chunkings(text, marker: range, &rng).map {
                    ("\(marker) \($0.name)", $0.chunks)
                }
            }
        }

        /// A prepend mark before the closing marker, a combining mark after
        /// the answer's marker, and both: the split is the one without them,
        /// streamed at every chunking and parsed whole. Off, the whole text
        /// keeps the answer in the reasoning (or loses it).
        @Test(arguments: Format.allCases)
        func marksNextToMarkersKeepTheSplit(format: Format) {
            let cases: [(thought: String, answer: String)] = [
                ("Weigh it.\u{0600}", "Answer."), ("Weigh it.", "\u{0301}Answer."),
                ("Weigh it.\u{06DD}", "\u{200D}Answer."), ("Weigh it.\u{110BD}", "\u{FE0F}Answer."),
            ]
            var rng = UnicodeEdgeFuzz.RNG(seed: 0x0600)
            for (thought, answer) in cases {
                let text = format.message(thought: thought, answer: answer)
                for chunking in Self.chunkings(format, text, &rng) {
                    let actual = Self.streamed(format, chunking.chunks)
                    #expect(
                        actual.reasoning == thought,
                        "\(format) \(chunking.name): \(text.debugDescription)")
                    #expect(
                        actual.content == answer,
                        "\(format) \(chunking.name): \(text.debugDescription)")
                }
                let whole = Self.complete(format, text)
                #expect(whole.reasoning == thought, "\(format) complete: \(text.debugDescription)")
                #expect(whole.content == answer, "\(format) complete: \(text.debugDescription)")
                ToolParserFixes.$override.withValue(false) {
                    #expect(
                        Self.streamed(format, [text]) != (thought, answer),
                        "\(format) off: \(text.debugDescription)")
                }
            }
        }

        /// Without edge scalars, every chunking and the whole-text parse split
        /// right: the harness is sound.
        @Test(arguments: Format.allCases)
        func plainTextSplitsAtEveryChunking(format: Format) {
            #expect(Self.fuzzFailures(format, edges: false).isEmpty)
        }

        /// Seeded fuzz (`UnicodeEdgeFuzz`): a thought ending in a Prepend
        /// scalar and/or an answer starting with an Extend scalar or
        /// SpacingMark, at every chunking around the markers they touch, and
        /// parsed whole.
        @Test(arguments: Format.allCases)
        func edgesNextToMarkersKeepTheSplit(format: Format) {
            let failures = Self.fuzzFailures(format, edges: true)
            #expect(failures.isEmpty, "\(failures.count) failures, e.g. \(failures.prefix(3))")
        }

        static func fuzzFailures(_ format: Format, edges: Bool) -> [String] {
            let seed = 0x5EED_0600 &+ UInt64(Format.allCases.firstIndex(of: format)!)
            var rng = UnicodeEdgeFuzz.RNG(seed: edges ? seed : seed ^ 0xC0_17_0001)
            var failures: [String] = []
            for index in 0 ..< UnicodeEdgeFuzz.cases {
                let pair = UnicodeEdgeFuzz.pair(&rng, edges: edges)
                let text = format.message(thought: pair.thought, answer: pair.answer)
                for chunking in Self.chunkings(format, text, &rng) {
                    let actual = Self.streamed(format, chunking.chunks)
                    guard actual.reasoning != pair.thought || actual.content != pair.answer else {
                        continue
                    }
                    failures.append(
                        "case \(index) \(chunking.name): \(text.debugDescription) -> reasoning "
                            + "\(actual.reasoning.debugDescription), content \(actual.content.debugDescription)"
                    )
                }
                let whole = Self.complete(format, text)
                if whole.reasoning != pair.thought || whole.content != pair.answer {
                    failures.append(
                        "case \(index) complete: \(text.debugDescription) -> reasoning "
                            + "\(whole.reasoning.debugDescription), content \(whole.content.debugDescription)"
                    )
                }
            }
            return failures
        }
    }
}
