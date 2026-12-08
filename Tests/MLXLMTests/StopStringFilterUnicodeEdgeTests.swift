// Copyright © 2026 Eigen Labs Inc.

import Foundation
import Testing

@testable import MLXLMCommon

/// `StopStringFilter` next to Unicode edges (QWEN4-TESTAUDIT audit S5). The
/// filter serves the non-CBv2 generate path (`TokenStreamDecoder`, the Harmony
/// and Onyx stream adapters) with the model's configured stop strings. It found
/// them with `Character`-aware `range(of:)` and held partial ones as
/// `Character` suffixes, so a stop string next to a Prepend scalar (U+0600…) or
/// an Extend scalar (combining mark, ZWJ, VS16…), or a `"\n"` stop inside
/// `"\r\n"`, never stopped. With `ToolParserFixes` stops are found literally and
/// held by scalar, as the CBv2 `StopHoldback` does.
@Suite
struct StopStringFilterUnicodeEdgeTests {
    /// The text `chunks` release before a stop, and whether one was seen.
    static func run(_ stops: Set<String>, _ chunks: [String]) -> (text: String, stopped: Bool) {
        var filter = StopStringFilter(stopStrings: stops)
        var text = ""
        var stopped = false
        for chunk in chunks {
            let result = filter.process(chunk)
            text += result.text ?? ""
            if result.stopped {
                stopped = true
                break
            }
        }
        if !stopped { text += filter.finish() ?? "" }
        return (text, stopped)
    }

    static func problems(
        stop: String, before: String, after: String, _ rng: inout UnicodeEdgeFuzz.RNG
    ) -> [String] {
        let text = before + stop + after
        guard let marker = UnicodeEdgeFuzz.lastRange(of: stop, in: text) else { return ["no stop"] }
        return UnicodeEdgeFuzz.chunkings(text, marker: marker, &rng).compactMap { chunking in
            let result = run([stop, "<other_stop>"], chunking.chunks)
            guard result.text != before || !result.stopped else { return nil }
            return
                "\(chunking.name): \(text.debugDescription) -> \(result.text.debugDescription) stopped \(result.stopped)"
        }
    }

    /// A prepend mark before a stop string and a combining mark, ZWJ or VS16
    /// after it: it stops at every chunking, releasing exactly the text before
    /// it. Off, the whole text runs past the stop.
    @Test(arguments: ["<|im_end|>", "<end_of_turn>", "</s>"])
    func marksNextToAStopStringStillStop(stop: String) {
        let cases: [(before: String, after: String)] = [
            ("Answer.\u{0600}", "tail"), ("Answer.", "\u{0301}tail"),
            ("Answer.\u{06DD}", "\u{200D}tail"),
            ("Answer.\u{110BD}", "\u{FE0F}tail"),
        ]
        var rng = UnicodeEdgeFuzz.RNG(seed: 0x0600_57AA)
        for c in cases {
            let problems = Self.problems(stop: stop, before: c.before, after: c.after, &rng)
            #expect(problems.isEmpty, "\(problems.count) problems, e.g. \(problems.prefix(2))")
        }
        ToolParserFixes.$override.withValue(false) {
            #expect(!Self.run([stop], ["Answer.\u{0600}" + stop + "tail"]).stopped, "off")
        }
    }

    /// A `"\n"` stop inside `"\r\n"` stops after the CR, as the CBv2 path and
    /// vLLM (code-point matching) do.
    @Test func aLineFeedStopInsideCRLFStops() {
        #expect(Self.run(["\n"], ["a\r\nb"]) == ("a\r", true))
        #expect(Self.run(["\n"], ["a\r", "\nb"]) == ("a\r", true))
        ToolParserFixes.$override.withValue(false) {
            #expect(Self.run(["\n"], ["a\r\nb"]).stopped == false)
        }
    }

    /// A partial stop after a prepend mark is held by scalar: the mark is
    /// released, the `<` is held, and the stop completes in the next chunk.
    @Test func aPartialStopAfterAMarkIsHeld() {
        #expect(Self.run(["<|im_end|>"], ["x\u{0600}<|im_", "end|>y"]) == ("x\u{0600}", true))
    }

    /// Without edge scalars every chunking stops right: the harness is sound.
    @Test func plainTextStopsAtEveryChunking() {
        #expect(Self.fuzzProblems(edges: false).isEmpty)
    }

    /// Seeded fuzz (`UnicodeEdgeFuzz`): text ending in a Prepend scalar before
    /// the stop and/or starting with an Extend scalar or SpacingMark after it.
    @Test func edgesNextToAStopStringStillStop() {
        let problems = Self.fuzzProblems(edges: true)
        #expect(problems.isEmpty, "\(problems.count) problems, e.g. \(problems.prefix(3))")
    }

    static func fuzzProblems(edges: Bool) -> [String] {
        var rng = UnicodeEdgeFuzz.RNG(seed: edges ? 0x5EED_57AA : 0x5EED_57AA ^ 0xC0_17_0001)
        let stops = ["<|im_end|>", "<end_of_turn>", "</s>", "<|eot_id|>"]
        var problems: [String] = []
        for _ in 0 ..< UnicodeEdgeFuzz.cases {
            let pair = UnicodeEdgeFuzz.pair(&rng, edges: edges)
            problems += Self.problems(
                stop: stops[rng.below(stops.count)], before: pair.thought, after: pair.answer, &rng)
        }
        return problems
    }
}
