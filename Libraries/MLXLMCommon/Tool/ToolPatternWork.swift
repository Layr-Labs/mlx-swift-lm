// Copyright © 2026 Eigen Labs Inc.

import Foundation

/// The work one value's reading may spend testing schema `pattern`s.
///
/// `NSRegularExpression` backtracks, and a request's schema supplies the
/// pattern, so a single test could run for time exponential in the text.
/// ICU reports progress every 10,000 backtracking steps and at each start an
/// unanchored pattern tries. Each test costs one unit and each progress report
/// one more, and a test the budget cannot finish is undecided.
struct ToolPatternWork {
    static let unitsPerValue = 8
    static let maximumPatternScalars = 1_024
    /// A text read as a JSON literal is the literal and the white space around it.
    static let maximumTextBytes = 1_024

    private(set) var remaining: Int

    init(units: Int = unitsPerValue) {
        remaining = units
    }

    /// Whether `text` contains a match of `pattern`; nil when the pattern does
    /// not compile or refers back to a group, either is past its bound, the
    /// budget runs out first, or the task is cancelled.
    mutating func test(_ pattern: String, _ text: String) -> Bool? {
        guard remaining > 0 else { return nil }
        remaining -= 1
        guard !Task.isCancelled, pattern.unicodeScalars.count <= Self.maximumPatternScalars,
            text.utf8.count <= Self.maximumTextBytes, !Self.refersBack(pattern),
            let regex = try? NSRegularExpression(pattern: pattern)
        else { return nil }
        var units = remaining
        var matched = false
        var exhausted = false
        regex.enumerateMatches(
            in: text, options: [.reportProgress], range: NSRange(text.startIndex..., in: text)
        ) { result, flags, stop in
            if result != nil {
                matched = true
                stop.pointee = true
            } else if flags.contains(.progress) {
                units -= 1
                if units < 0 || Task.isCancelled {
                    exhausted = true
                    stop.pointee = true
                }
            }
        }
        remaining = max(units, 0)
        return exhausted ? nil : matched
    }

    /// A backreference (`\1`, `\k<name>`) compares text between progress
    /// reports, so its work is not counted.
    private static func refersBack(_ pattern: String) -> Bool {
        var scalars = pattern.unicodeScalars.makeIterator()
        while let scalar = scalars.next() {
            guard scalar == "\\", let escaped = scalars.next() else { continue }
            if ("1" ... "9").contains(escaped) || escaped == "k" { return true }
        }
        return false
    }
}
