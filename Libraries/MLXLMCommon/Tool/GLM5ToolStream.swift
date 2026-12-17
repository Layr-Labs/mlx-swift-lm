// Copyright © 2026 Eigen Labs.

import Foundation

/// GLM's JSON arguments may contain its XML delimiters as quoted data. Keep the
/// response's complete tool suffix until EOS instead of guessing frame endings.
/// This also prevents a later malformed call from committing an earlier call.
final class GLM5ToolStream {
    private static let opening = "<tool_call>"
    private static let maximumBytes = GLM5ToolCallParser.maximumBytes

    private let tools: [[String: any Sendable]]?
    private var buffer = ""
    private var collecting = false
    private var rejected = false
    private(set) var failures = 0

    init(tools: [[String: any Sendable]]?) {
        self.tools = tools
    }

    func processChunk(_ chunk: String) -> String? {
        if rejected { return chunk.isEmpty ? nil : chunk }
        // Check before appending: the retained tool suffix is bounded even when
        // one model delivery is much larger than the accepted frame budget.
        if collecting && chunk.utf8.count > Self.maximumBytes - buffer.utf8.count {
            return reject(releasing: buffer + chunk)
        }
        buffer += chunk
        if collecting { return nil }

        // With `ToolParserFixes` the opening is found literally and a partial
        // one is held by Unicode scalar: a Prepend scalar (U+0600…) joins its
        // `<` into one `Character`, which hid the frame and leaked its markup.
        let byScalar = ToolParserFixes.isEnabled
        if let start = byScalar
            ? buffer.range(of: Self.opening, options: .literal) : buffer.range(of: Self.opening)
        {
            let visible = String(buffer[..<start.lowerBound])
            buffer = String(buffer[start.lowerBound...])
            collecting = true
            if buffer.utf8.count > Self.maximumBytes {
                return reject(releasing: visible + buffer)
            }
            return visible.isEmpty ? nil : visible
        }

        // Only an unfinished opening marker needs buffering before a call.
        // Use character boundaries; generated String chunks cannot split UTF-8.
        if byScalar {
            let opening = Array(Self.opening.unicodeScalars)
            let scalars = buffer.unicodeScalars
            var tail: [Unicode.Scalar] = []
            var index = scalars.endIndex
            while tail.count < opening.count - 1, index > scalars.startIndex {
                index = scalars.index(before: index)
                tail.insert(scalars[index], at: 0)
            }
            let keep =
                (1 ..< opening.count).reversed().first { length in
                    length <= tail.count && opening.starts(with: tail.suffix(length))
                } ?? 0
            let split = scalars.index(scalars.endIndex, offsetBy: -keep)
            let visible = String(buffer[..<split])
            buffer = String(buffer[split...])
            return visible.isEmpty ? nil : visible
        }
        let keep =
            (1 ..< Self.opening.count).reversed().first {
                buffer.hasSuffix(String(Self.opening.prefix($0)))
            } ?? 0
        let split = buffer.index(buffer.endIndex, offsetBy: -keep)
        let visible = String(buffer[..<split])
        buffer = String(buffer[split...])
        return visible.isEmpty ? nil : visible
    }

    /// Stops collecting for the rest of the response and releases the retained
    /// text as ordinary output.
    private func reject(releasing visible: String) -> String {
        rejected = true
        failures += 1
        buffer = ""
        return visible
    }

    func finish() -> (calls: [ToolCall], text: String?) {
        defer {
            buffer = ""
            collecting = false
            rejected = false
        }
        guard !buffer.isEmpty else { return ([], nil) }
        guard collecting else { return ([], buffer) }
        let calls = GLM5ToolCallParser().parseEOS(buffer, tools: tools)
        guard !calls.isEmpty else {
            failures += 1
            return ([], buffer)
        }
        return (calls, nil)
    }
}
