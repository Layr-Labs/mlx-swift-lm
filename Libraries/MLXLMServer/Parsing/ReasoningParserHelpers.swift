// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLXLMCommon

// Marker handling for model output. A `Character` joins a Prepend scalar
// (U+0600…) with a marker's `<` after it, and an Extend scalar (combining mark,
// ZWJ, VS16…) or SpacingMark with a marker's `>` before it, so a
// `Character`-aware search misses the marker and the answer stays in the
// thought (or is lost). With `ToolParserFixes` markers are found literally (by
// code unit), and prefixes and held-back suffixes are taken by Unicode scalar.
// A match may then start or end inside a `Character`: callers slice with its
// bounds and never step by `Character` from them. Off, the earlier
// `Character`-aware handling.

/// The first `marker` in `text` within `range` (see above).
func markerRange(
    of marker: String,
    in text: String,
    range: Range<String.Index>? = nil
) -> Range<String.Index>? {
    let range = range ?? text.startIndex ..< text.endIndex
    guard ToolParserFixes.isEnabled else { return text.range(of: marker, range: range) }
    return text.range(of: marker, options: .literal, range: range)
}

/// Whether `text` starts with `marker`.
func startsWithMarker(_ text: String, _ marker: String) -> Bool {
    guard ToolParserFixes.isEnabled else { return text.hasPrefix(marker) }
    return text.unicodeScalars.starts(with: marker.unicodeScalars)
}

/// Whether `text` is a prefix of `marker`, so it may still become it.
func isPrefix(_ text: String, ofMarker marker: String) -> Bool {
    guard ToolParserFixes.isEnabled else { return marker.hasPrefix(text) }
    return marker.unicodeScalars.starts(with: text.unicodeScalars)
}

/// `text` after its leading `marker` (`startsWithMarker`).
func droppingMarker(_ marker: String, from text: String) -> String {
    guard ToolParserFixes.isEnabled else { return String(text.dropFirst(marker.count)) }
    let scalars = text.unicodeScalars
    let end =
        scalars.index(
            scalars.startIndex, offsetBy: marker.unicodeScalars.count, limitedBy: scalars.endIndex)
        ?? scalars.endIndex
    return String(text[end...])
}

/// `text` without any occurrence of `marker`.
func removingMarker(_ marker: String, from text: String) -> String {
    guard ToolParserFixes.isEnabled else { return text.replacingOccurrences(of: marker, with: "") }
    return text.replacingOccurrences(of: marker, with: "", options: .literal)
}

func firstRange(
    ofAny markers: [String],
    in text: String,
    range: Range<String.Index>
) -> Range<String.Index>? {
    var first: Range<String.Index>?
    for marker in markers {
        guard let candidate = markerRange(of: marker, in: text, range: range) else { continue }
        if first == nil || candidate.lowerBound < first!.lowerBound {
            first = candidate
        }
    }
    return first
}

func consumeSafePrefix(
    from buffer: inout String,
    preservingPotentialPrefixOf marker: String,
    final: Bool
) -> String {
    if final {
        let output = buffer
        buffer.removeAll(keepingCapacity: true)
        return output
    }

    let suffixLength = potentialMarkerPrefixSuffixLength(in: buffer, marker: marker)
    guard suffixLength > 0 else {
        let output = buffer
        buffer.removeAll(keepingCapacity: true)
        return output
    }

    let suffixStart = heldSuffixStart(in: buffer, length: suffixLength)
    let output = String(buffer[..<suffixStart])
    buffer = String(buffer[suffixStart...])
    return output
}

func consumeSafePrefix(
    from buffer: inout String,
    preservingPotentialPrefixOfAny markers: [String],
    final: Bool
) -> String {
    if final {
        let output = buffer
        buffer.removeAll(keepingCapacity: true)
        return output
    }

    let suffixLength =
        markers
        .map { potentialMarkerPrefixSuffixLength(in: buffer, marker: $0) }
        .max() ?? 0
    guard suffixLength > 0 else {
        let output = buffer
        buffer.removeAll(keepingCapacity: true)
        return output
    }

    let suffixStart = heldSuffixStart(in: buffer, length: suffixLength)
    let output = String(buffer[..<suffixStart])
    buffer = String(buffer[suffixStart...])
    return output
}

/// Where a held suffix of `length` (`potentialMarkerPrefixSuffixLength`'s
/// unit: Unicode scalars with `ToolParserFixes`, else `Character`s) starts.
private func heldSuffixStart(in buffer: String, length: Int) -> String.Index {
    guard ToolParserFixes.isEnabled else { return buffer.index(buffer.endIndex, offsetBy: -length) }
    return buffer.unicodeScalars.index(buffer.unicodeScalars.endIndex, offsetBy: -length)
}

func potentialMarkerPrefixSuffixLength(in text: String, marker: String) -> Int {
    // Use marker.count (not marker.count - 1) so that a COMPLETE marker
    // at the end of the buffer is also held back. This is critical for
    // drainContent in the Gemma4 streaming parser where trailing markers
    // (<turn|>, <eos>) must not leak through non-final chunks.
    if ToolParserFixes.isEnabled {
        // In scalars: a mark that joins the marker's `<` into one
        // `Character` is released before it, and the `<` is held.
        let marker = Array(marker.unicodeScalars)
        let scalars = text.unicodeScalars
        var tail: [Unicode.Scalar] = []
        var index = scalars.endIndex
        while tail.count < marker.count, index > scalars.startIndex {
            index = scalars.index(before: index)
            tail.append(scalars[index])
        }
        tail.reverse()
        for length in stride(from: tail.count, through: 1, by: -1)
        where marker.starts(with: tail.suffix(length)) {
            return length
        }
        return 0
    }
    let maxLength = min(text.count, marker.count)
    guard maxLength > 0 else { return 0 }

    for length in stride(from: maxLength, through: 1, by: -1) {
        let suffix = text.suffix(length)
        if marker.hasPrefix(suffix) {
            return length
        }
    }
    return 0
}

func appendContent(_ content: String, to output: inout [ParsedReasoning]) {
    guard !content.isEmpty else { return }
    output.append(.init(content: content, reasoningContent: nil))
}

func appendReasoning(_ reasoning: String, to output: inout [ParsedReasoning]) {
    guard !reasoning.isEmpty else { return }
    output.append(.init(content: "", reasoningContent: reasoning))
}

extension String {
    var trimmedForReasoning: String {
        trimmingCharacters(in: .whitespacesAndNewlines)
    }

    var removingHarmonyRoleMarkers: String {
        removingMarker("<|start|>assistant", from: self)
    }
}
