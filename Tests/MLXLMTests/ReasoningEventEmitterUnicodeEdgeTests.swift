// Copyright © 2026 Eigen Labs Inc.

import Foundation
import Testing

@testable import MLXLMCommon

/// `ReasoningEventEmitter` next to Unicode edges (QWEN4-TESTAUDIT audit S6).
/// A `Character` joins a Prepend scalar (U+0600…) with a delimiter's `<` and an
/// Extend scalar (combining mark, ZWJ, VS16…) or SpacingMark with its `>`. The
/// emitter found its delimiters by `Character`, so `</think>` next to one was
/// missed whenever both came in one chunk and the answer was routed as
/// reasoning. With `ToolParserFixes` the delimiters are found literally and
/// partial ones are held by scalar.
@Suite
struct ReasoningEventEmitterUnicodeEdgeTests {
    private static let config = ReasoningConfig(
        startDelimiter: "<think>", endDelimiter: "</think>", promptStrategy: .alwaysOn)

    /// The reasoning and response text `chunks` route to.
    static func run(primedInside: Bool, _ chunks: [String]) -> (reasoning: String, response: String)
    {
        var emitter = ReasoningEventEmitter(config: config, primedInside: primedInside)
        var segments: [ReasoningEventEmitter.Segment] = []
        for chunk in chunks { segments += emitter.process(chunk) }
        segments += emitter.finalize()
        var reasoning = ""
        var response = ""
        for segment in segments {
            switch segment {
            case .reasoning(let text): reasoning += text
            case .response(let text): response += text
            }
        }
        return (reasoning, response)
    }

    /// Generated text for a thought and an answer: the closing delimiter only
    /// when the prompt opened the thought.
    static func message(primedInside: Bool, thought: String, answer: String) -> String {
        (primedInside ? "" : "<think>") + thought + "</think>" + answer
    }

    static func problems(
        primedInside: Bool, thought: String, answer: String, _ rng: inout UnicodeEdgeFuzz.RNG
    ) -> [String] {
        let text = message(primedInside: primedInside, thought: thought, answer: answer)
        guard let marker = UnicodeEdgeFuzz.lastRange(of: "</think>", in: text) else {
            return ["no marker"]
        }
        return UnicodeEdgeFuzz.chunkings(text, marker: marker, &rng).compactMap { chunking in
            let routed = run(primedInside: primedInside, chunking.chunks)
            guard routed.reasoning != thought || routed.response != answer else { return nil }
            return
                "\(chunking.name): \(text.debugDescription) -> reasoning \(routed.reasoning.debugDescription), "
                + "response \(routed.response.debugDescription)"
        }
    }

    /// A prepend mark before `</think>` and a combining mark, ZWJ or VS16
    /// after it: routed as without them at every chunking, primed or not.
    /// Off, the whole text routes the answer as reasoning again.
    @Test(arguments: [false, true])
    func marksNextToTheDelimiterKeepTheRouting(primedInside: Bool) {
        let cases: [(thought: String, answer: String)] = [
            ("Weigh it.\u{0600}", "Answer."), ("Weigh it.", "\u{0301}Answer."),
            ("Weigh it.\u{06DD}", "\u{200D}Answer."), ("Weigh it.\u{110BD}", "\u{FE0F}Answer."),
        ]
        var rng = UnicodeEdgeFuzz.RNG(seed: 0x0600_E417)
        for c in cases {
            let problems = Self.problems(
                primedInside: primedInside, thought: c.thought, answer: c.answer, &rng)
            #expect(problems.isEmpty, "\(problems.count) problems, e.g. \(problems.prefix(2))")
        }
        ToolParserFixes.$override.withValue(false) {
            let text = Self.message(
                primedInside: primedInside, thought: "Weigh it.\u{0600}", answer: "Answer.")
            #expect(
                Self.run(primedInside: primedInside, [text]).response != "Answer.",
                "off: \(text.debugDescription)")
        }
    }

    /// A prompt tail whose `<think>` follows a prepend mark still reads as
    /// ending inside the thought.
    @Test func promptTailNextToAMarkEndsInsideTheThought() {
        #expect(
            ReasoningEventEmitter.promptEndsInsideReasoning(
                renderedPromptTail: "x\u{0600}<think>\n", config: Self.config))
        ToolParserFixes.$override.withValue(false) {
            #expect(
                !ReasoningEventEmitter.promptEndsInsideReasoning(
                    renderedPromptTail: "x\u{0600}<think>\n", config: Self.config))
        }
    }

    /// Without edge scalars every chunking routes right: the harness is sound.
    @Test(arguments: [false, true])
    func plainTextRoutesAtEveryChunking(primedInside: Bool) {
        #expect(Self.fuzzProblems(primedInside: primedInside, edges: false).isEmpty)
    }

    /// Seeded fuzz (`UnicodeEdgeFuzz`): a thought ending in a Prepend scalar
    /// and/or an answer starting with an Extend scalar or SpacingMark, at
    /// every chunking around `</think>`.
    @Test(arguments: [false, true])
    func edgesNextToTheDelimiterKeepTheRouting(primedInside: Bool) {
        let problems = Self.fuzzProblems(primedInside: primedInside, edges: true)
        #expect(problems.isEmpty, "\(problems.count) problems, e.g. \(problems.prefix(3))")
    }

    static func fuzzProblems(primedInside: Bool, edges: Bool) -> [String] {
        let seed: UInt64 = 0x5EED_E417 &+ (primedInside ? 1 : 0)
        var rng = UnicodeEdgeFuzz.RNG(seed: edges ? seed : seed ^ 0xC0_17_0001)
        var problems: [String] = []
        for _ in 0 ..< UnicodeEdgeFuzz.cases {
            let pair = UnicodeEdgeFuzz.pair(&rng, edges: edges)
            problems += Self.problems(
                primedInside: primedInside, thought: pair.thought, answer: pair.answer, &rng)
        }
        return problems
    }
}
