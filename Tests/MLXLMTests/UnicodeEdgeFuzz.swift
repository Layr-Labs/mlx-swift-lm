// Copyright © 2026 Eigen Labs Inc.

import Foundation

/// Model-free generator for Unicode edges next to output markers
/// (`ToolFormatUnicodeEdgeTests`; MLXLMServerTests and the provider keep copies). A Swift `Character` merges a Prepend
/// scalar with the `<` that follows it, and an Extend scalar (combining marks,
/// ZWJ, ZWNJ, VS16, emoji modifiers) or a SpacingMark with the `>` before it,
/// so `range(of:)`, `hasPrefix`, `hasSuffix`, `contains` and `Character`
/// suffixes miss a marker next to one. The generator writes a thought that may
/// end in a Prepend scalar and an answer that may start with an Extend scalar
/// or SpacingMark, and chunks the text around the marker between them.
enum UnicodeEdgeFuzz {
    /// Grapheme_Cluster_Break=Prepend scalars (the ones a model can write).
    static let prependMarks: [Unicode.Scalar] = [
        0x0600, 0x0601, 0x0602, 0x0603, 0x0604, 0x0605, 0x06DD, 0x070F, 0x0890, 0x0891, 0x08E2,
        0x110BD,
        0x110CD,
    ].map { Unicode.Scalar($0)! }
    /// Extend scalars and SpacingMarks: they join the `>` before them.
    static let extendMarks: [Unicode.Scalar] = [
        0x0301, 0x0308, 0x0327, 0x20E3, 0x200C, 0x200D, 0xFE0F, 0x1F3FB, 0x0903, 0x093F, 0x0E33,
    ].map { Unicode.Scalar($0)! }
    /// Words around the edges: ASCII, Latin, CJK, Arabic, an emoji with a
    /// modifier inside a word. None starts with a mark or ends in a Prepend
    /// scalar, and none holds `<` or `>`.
    static let words = [
        "alpha", "Beta", "café", "日本語", "مرحبا", "x=1", "Ω", "👍🏽ok", "naïve", "e\u{0301}t\u{00E9}",
    ]

    /// Cases per fuzz test: `DARKBLOOM_UNICODE_FUZZ_ITERATIONS` (default 200).
    static var cases: Int {
        max(
            1,
            Int(ProcessInfo.processInfo.environment["DARKBLOOM_UNICODE_FUZZ_ITERATIONS"] ?? "")
                ?? 200)
    }

    /// SplitMix64.
    struct RNG {
        var state: UInt64
        init(seed: UInt64) { state = seed }
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        mutating func below(_ bound: Int) -> Int { Int(next() % UInt64(max(1, bound))) }
        mutating func coin() -> Bool { next() & 1 == 1 }
    }

    static func text(_ scalars: some Sequence<Unicode.Scalar>) -> String {
        var view = String.UnicodeScalarView()
        view.append(contentsOf: scalars)
        return String(view)
    }

    static func word(_ rng: inout RNG) -> String {
        (0 ... rng.below(3)).map { _ in words[rng.below(words.count)] }.joined(separator: " ")
    }

    /// A thought and an answer. With `edges`, the thought may end in a
    /// Prepend scalar and the answer may start with an Extend scalar or
    /// SpacingMark (each, or both, or neither).
    static func pair(_ rng: inout RNG, edges: Bool) -> (thought: String, answer: String) {
        var thought = word(&rng)
        var answer = word(&rng)
        guard edges else { return (thought, answer) }
        switch rng.below(4) {
        case 0: break
        case 1: thought.unicodeScalars.append(prependMarks[rng.below(prependMarks.count)])
        case 2: answer = text([extendMarks[rng.below(extendMarks.count)]]) + answer
        default:
            thought.unicodeScalars.append(prependMarks[rng.below(prependMarks.count)])
            answer = text([extendMarks[rng.below(extendMarks.count)]]) + answer
        }
        return (thought, answer)
    }

    /// The scalar offsets of the last `marker` in `text`.
    static func lastRange(of marker: String, in text: String) -> Range<Int>? {
        let scalars = Array(text.unicodeScalars)
        let pattern = Array(marker.unicodeScalars)
        guard !pattern.isEmpty, scalars.count >= pattern.count else { return nil }
        return stride(from: scalars.count - pattern.count, through: 0, by: -1)
            .first { Array(scalars[$0 ..< $0 + pattern.count]) == pattern }
            .map { $0 ..< $0 + pattern.count }
    }

    /// Chunkings of `text` around `marker` (scalar offsets): the whole text;
    /// the marker alone; the marker with one neighbouring scalar on each side
    /// in one chunk, as a multi-token step delivers it; random widths of 1 to
    /// 7 scalars; one scalar each.
    static func chunkings(_ text: String, marker: Range<Int>, _ rng: inout RNG) -> [(
        name: String, chunks: [String]
    )] {
        let scalars = Array(text.unicodeScalars)
        let n = scalars.count
        func piece(_ range: Range<Int>) -> String { Self.text(scalars[range]) }
        func pieces(_ cuts: [Int]) -> [String] {
            let points = ([0] + cuts.filter { $0 > 0 && $0 < n } + [n])
            return zip(points, points.dropFirst()).compactMap { $0 < $1 ? piece($0 ..< $1) : nil }
        }
        var random: [Int] = []
        var at = 0
        while at < n {
            at += 1 + rng.below(7)
            random.append(at)
        }
        return [
            ("whole", [text]),
            ("marker alone", pieces([marker.lowerBound, marker.upperBound])),
            ("marker with neighbours", pieces([marker.lowerBound - 1, marker.upperBound + 1])),
            ("random widths", pieces(random)),
            ("one scalar each", scalars.map { Self.text([$0]) }),
        ]
    }
}
